# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import sys
from unittest import mock

import tensorrt as trt
import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import aten_ops_converters, impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext

E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _nvfp4(groups, n, k):
    weight = torch.randint(0, 256, (groups, n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(groups, n, k // 16) * 4 + 0.25).to(torch.float8_e4m3fn)
    scale_2 = torch.rand(groups) * 0.01 + 0.001
    return weight, scale, scale_2


def _mxfp8(groups, n, k):
    weight = (torch.randn(groups, n, k) * 2).to(torch.float8_e4m3fn)
    scale = torch.randint(118, 124, (groups, n, k // 32), dtype=torch.uint8)
    return weight, scale


def _nvfp4_reference(weight, scale, scale_2):
    """One value at a time, straight from the format's definition."""
    groups, n, half_k = weight.shape
    out = torch.empty(groups, n, half_k * 2)
    for i in range(half_k * 2):
        byte = weight[..., i // 2].long()
        code = byte & 0xF if i % 2 == 0 else byte >> 4
        value = torch.tensor(E2M1)[code]
        out[..., i] = value * scale[..., i // 16].float() * scale_2[:, None]
    return out


class Experts(torch.nn.Module):
    """Packed expert weights dequantized before each grouped matmul, around an activation.

    With layers=1 it is a single grouped matmul from K to N.
    """

    def __init__(
        self, fmt, groups, k, n, dtype=torch.bfloat16, layers=2, scale_2_dtype=None
    ):
        super().__init__()
        self.fmt, self.dtype, self.layers = fmt, dtype, layers
        for name, (rows, cols) in (("up", (n, k)), ("down", (k, n)))[:layers]:
            tensors = (
                _nvfp4(groups, rows, cols)
                if fmt == "nvfp4"
                else _mxfp8(groups, rows, cols)
            )
            if scale_2_dtype is not None:
                tensors = (*tensors[:2], tensors[2].to(scale_2_dtype))
            for i, tensor in enumerate(tensors):
                self.register_buffer(f"{name}_{i}", tensor)

    def packed(self, name):
        return [
            getattr(self, f"{name}_{i}") for i in range(3 if self.fmt == "nvfp4" else 2)
        ]

    def weight(self, name, dtype=None):
        dequantize = (
            torch.ops.tensorrt.dequantize_nvfp4_experts
            if self.fmt == "nvfp4"
            else torch.ops.tensorrt.dequantize_mxfp8_experts
        )
        return dequantize(*self.packed(name), dtype or self.dtype)

    def forward(self, x, offs):
        h = torch._grouped_mm(x, self.weight("up").transpose(-2, -1), offs=offs)
        if self.layers == 1:
            return h
        return torch._grouped_mm(
            torch.relu(h), self.weight("down").transpose(-2, -1), offs=offs
        )

    def reference(self, x, offs):
        """forward on exact weights, as the kernel computes, rounding activations as forward does.

        forward also rounds the dequantized weights to its dtype; the kernel does not.
        """
        starts = [0] + offs.tolist()[:-1]

        def grouped_mm(a, w):
            out = torch.zeros(a.shape[0], w.shape[1], device=a.device)
            for group, (start, end) in enumerate(zip(starts, offs.tolist())):
                out[start:end] = a[start:end].float() @ w[group].T
            return out.to(self.dtype)

        h = grouped_mm(x, self.weight("up", torch.float32))
        if self.layers == 1:
            return h
        return grouped_mm(torch.relu(h), self.weight("down", torch.float32))


class BatchedExperts(Experts):
    """The same experts, each row batched with its own selected weight (no grouping by expert).

    The row's expert comes from an argmax inside the engine, which makes int32 indices there.
    """

    def forward(self, x, scores):
        index = scores.argmax(-1)
        h = torch.bmm(self.weight("up")[index], x.unsqueeze(-1)).squeeze(-1)
        return torch.bmm(
            self.weight("down")[index], torch.relu(h).unsqueeze(-1)
        ).squeeze(-1)


class IndexedExperts(Experts):
    """One batched matmul whose expert indices are an engine input, so int64."""

    def forward(self, x, index):
        return torch.bmm(self.weight("up")[index], x.unsqueeze(-1)).squeeze(-1)


def _offsets(counts):
    return torch.cumsum(torch.tensor(counts), 0).to(torch.int32).cuda()


def _kernel_spy():
    return mock.patch.object(
        impl.moe, "quantized_grouped_mm", wraps=impl.moe.quantized_grouped_mm
    )


def _quantized_op_shape(mat1_shape, offs_shape, weights):
    """The output shape of one grouped_mm_nvfp4 op the converter converts, for these inputs."""
    network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    out = impl.moe.quantized_grouped_mm(
        ConversionContext(network),
        torch.ops.tensorrt.grouped_mm_nvfp4.default,
        SourceIR.ATEN,
        "grouped_mm_nvfp4",
        network.add_input("mat1", trt.bfloat16, mat1_shape),
        weights,
        network.add_input("offs", trt.int32, offs_shape),
        nvfp4=True,
        indexed=False,
    )
    # Read while the network is alive, since its tensors are freed with it.
    return tuple(out.shape)


def _in_pytorch(compiled):
    return [
        node.target
        for name, sub in compiled.named_children()
        if name.startswith("_run_on_gpu")
        for node in sub.graph.nodes
        if node.op == "call_function"
    ]


def _graph_targets(compiled):
    """Every op in the compiled program's graphs, those left to PyTorch included."""
    return [
        node.target
        for module in compiled.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
    ]


def _fused(compiled):
    ops = torch.ops.tensorrt
    fused = {ops.grouped_mm_nvfp4.default, ops.grouped_mm_mxfp8.default}
    return [target for target in _graph_targets(compiled) if target in fused]


def _assert_close(out, expected):
    # Both sides take the same inputs and exact weights and round each matmul's float32
    # sum to the 16-bit dtype once, so they differ by the summation order and a rounding
    # step of the output and of the hidden activation, about 2**-8 of the largest value.
    torch.testing.assert_close(
        out, expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item()
    )


class TestDequantizeExperts(TestCase):
    def test_nvfp4_matches_the_format(self):
        tensors = _nvfp4(3, 4, 64)
        out = torch.ops.tensorrt.dequantize_nvfp4_experts(*tensors, torch.float32)
        torch.testing.assert_close(out, _nvfp4_reference(*tensors), rtol=0, atol=0)

    def test_nvfp4_ignores_the_default_dtype(self):
        from torch_tensorrt.dynamo.conversion import experts_custom_op

        weight, scale, scale_2 = _nvfp4(2, 4, 64)
        scale_2 = scale_2 * 1.0001
        experts_custom_op._byte_values.cache_clear()
        self.addCleanup(experts_custom_op._byte_values.cache_clear)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            out = torch.ops.tensorrt.dequantize_nvfp4_experts(
                weight, scale, scale_2, torch.float32
            )
        finally:
            torch.set_default_dtype(default)
        torch.testing.assert_close(
            out, _nvfp4_reference(weight, scale, scale_2), rtol=0, atol=0
        )

    def test_mxfp8_matches_the_format(self):
        weight, scale = _mxfp8(3, 4, 64)
        out = torch.ops.tensorrt.dequantize_mxfp8_experts(weight, scale, torch.float32)
        expected = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(
            32, -1
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_rejects_mismatched_scales(self):
        weight, scale, scale_2 = _nvfp4(2, 4, 64)
        with self.assertRaisesRegex(ValueError, "NVFP4 scales"):
            torch.ops.tensorrt.dequantize_nvfp4_experts(
                weight, scale[..., :-1], scale_2, torch.bfloat16
            )
        with self.assertRaisesRegex(ValueError, "per-group scale"):
            torch.ops.tensorrt.dequantize_nvfp4_experts(
                weight, scale, scale_2.view(torch.int32), torch.bfloat16
            )


class TestQuantizedGroupedMMKernel(TestCase):
    def setUp(self):
        reason = aten_ops_converters._grouped_mm_kernel_unavailable()
        if reason is not None:
            self.skipTest(reason)

    def _compile(self, model, inputs, **settings):
        exported = torch.export.export(model, tuple(inputs))
        return torch_tensorrt.dynamo.compile(
            exported,
            inputs=inputs,
            min_block_size=1,
            **settings,
        )

    @parameterized.expand(
        [
            ("nvfp4_decode", "nvfp4", [1, 0, 1, 1, 0, 1, 1, 1], 128, 256, {}),
            ("nvfp4_several_rows", "nvfp4", [3, 0, 2, 5], 192, 64, {}),
            ("nvfp4_rows_past_last_offset", "nvfp4", [1, 2, 0, 1], 64, 128, {}),
            ("nvfp4_float16", "nvfp4", [2, 1, 0, 3], 128, 64, {"dtype": torch.float16}),
            (
                "nvfp4_bfloat16_per_group_scale",
                "nvfp4",
                [2, 1, 0, 3],
                64,
                128,
                {"scale_2_dtype": torch.bfloat16},
            ),
            ("nvfp4_n_not_multiple_of_8", "nvfp4", [2, 3, 1], 64, 100, {"layers": 1}),
            ("mxfp8_decode", "mxfp8", [1, 1, 0, 1, 1, 1, 0, 1], 256, 128, {}),
            ("mxfp8_several_rows", "mxfp8", [4, 1, 0, 2], 128, 384, {}),
            ("mxfp8_float16", "mxfp8", [1, 3, 2], 128, 128, {"dtype": torch.float16}),
        ]
    )
    def test_kernel_matches_pytorch(self, _, fmt, counts, k, n, options):
        torch.manual_seed(0)
        model = Experts(fmt, len(counts), k, n, **options).cuda().eval()
        rows = sum(counts) + (2 if "past" in _ else 0)
        x = torch.randn(rows, k, dtype=model.dtype, device="cuda")
        offs = _offsets(counts)
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(model, [x, offs], grouped_mm_kernel=True)
            # A new output buffer is often zero already, so leave NaN in the memory the
            # next output gets.
            compiled(x, offs).fill_(float("nan"))
            out = compiled(x, offs)
        self.assertEqual(spy.call_count, model.layers)
        self.assertEqual(_in_pytorch(compiled), [])
        # aten._grouped_mm leaves rows past the last offset undefined; the kernel zeroes them.
        grouped = sum(counts)
        self.assertTrue(bool((out[grouped:] == 0).all()))
        _assert_close(out[:grouped], model.reference(x[:grouped], offs))

    def test_dynamic_row_count(self):
        torch.manual_seed(0)
        k, n = 128, 64
        model = Experts("nvfp4", 4, k, n).cuda().eval()
        offs = _offsets([3, 0, 4, 1])
        x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
        rows = torch.export.Dim("rows", min=1, max=64)
        exported = torch.export.export(
            model, (x, offs), dynamic_shapes=({0: rows}, None)
        )
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = torch_tensorrt.dynamo.compile(
                exported,
                arg_inputs=[
                    torch_tensorrt.Input(
                        min_shape=(1, k),
                        opt_shape=(8, k),
                        max_shape=(64, k),
                        dtype=torch.bfloat16,
                    ),
                    offs,
                ],
                min_block_size=1,
                grouped_mm_kernel=True,
            )
            self.assertEqual(spy.call_count, 2)
            self.assertEqual(_in_pytorch(compiled), [])
            for counts, extra in (([1, 0, 0, 2], 0), ([10, 5, 0, 20], 3)):
                offs = _offsets(counts)
                x = torch.randn(sum(counts) + extra, k, dtype=torch.bfloat16).cuda()
                out = compiled(x, offs)
                _assert_close(
                    out[: sum(counts)], model.reference(x[: sum(counts)], offs)
                )
                self.assertTrue(bool((out[sum(counts) :] == 0).all()))

    @parameterized.expand([("nvfp4", "nvfp4", 128, 256), ("mxfp8", "mxfp8", 256, 128)])
    def test_gather_form_matches_pytorch(self, _, fmt, k, n):
        torch.manual_seed(0)
        groups = 8
        model = BatchedExperts(fmt, groups, k, n).cuda().eval()
        index = torch.tensor([5, 1, 7, 1, 0, 3, 3, 6], device="cuda")
        scores = torch.nn.functional.one_hot(index, groups).to(torch.bfloat16)
        x = torch.randn(index.shape[0], k, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(model, [x, scores], grouped_mm_kernel=True)
            out = compiled(x, scores)
            expected = model(x, scores)
        self.assertEqual(spy.call_count, 2)
        self.assertTrue(all(call.kwargs["indexed"] for call in spy.call_args_list))
        self.assertEqual(_in_pytorch(compiled), [])
        torch.testing.assert_close(
            out, expected, rtol=2e-2, atol=2e-2 * expected.abs().max().item()
        )

    def test_gather_form_takes_int64_and_negative_indices(self):
        torch.manual_seed(0)
        groups, k, n = 4, 64, 64
        model = IndexedExperts("nvfp4", groups, k, n, layers=1).cuda().eval()
        # -1 names the last expert, as weight[index] does in PyTorch.
        index = torch.tensor([0, -1, 2, -4, 3, 1], device="cuda")
        x = torch.randn(index.shape[0], k, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(model, [x, index], grouped_mm_kernel=True)
            out = compiled(x, index)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(_in_pytorch(compiled), [])
        weight = model.weight("up", torch.float32)[index]
        expected = (weight @ x.float().unsqueeze(-1)).squeeze(-1).to(torch.bfloat16)
        _assert_close(out, expected)

    def test_e4m3_nan_codes_stay_nan(self):
        torch.manual_seed(0)
        model = Experts("mxfp8", 2, 128, 64, layers=1).cuda().eval()
        # 0x7F and 0xFF are the E4M3 NaN codes.
        model.up_0[1, 5, 7] = torch.tensor(0x7F, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        model.up_0[0, 9, 3] = torch.tensor(0xFF, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        offs = _offsets([3, 2])
        x = torch.randn(5, 128, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(model, [x, offs], grouped_mm_kernel=True)
            out = compiled(x, offs)
        # GPUs from sm_89 to sm_99 decode with their FP8 conversion; the others decode
        # with integer operations, the path this checks.
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(_in_pytorch(compiled), [])
        expected = model.reference(x, offs)
        self.assertEqual(
            out.isnan().nonzero().tolist(), expected.isnan().nonzero().tolist()
        )
        self.assertTrue(bool(expected.isnan().any()))

    def test_e8m0_code_0_is_the_smallest_scale(self):
        model = Experts("mxfp8", 2, 128, 8, layers=1).cuda().eval()
        model.up_0.zero_()
        # E4M3 2 times 2**-127 is 2**-126, the smallest normal bfloat16.
        model.up_0[0, 3, 0] = 2.0
        model.up_1[0, 3, 0] = 0
        offs = _offsets([1, 1])
        x = torch.zeros(2, 128, dtype=torch.bfloat16, device="cuda")
        x[0, 0] = 2.0**126
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(model, [x, offs], grouped_mm_kernel=True)
            out = compiled(x, offs)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(out[0, 3].item(), 1.0)
        self.assertEqual(model.reference(x, offs)[0, 3].item(), 1.0)

    def test_declined_pair_stays_unfused(self):
        # K=160 is a multiple of 32, which MXFP8 needs, but not of 128, which the kernel needs.
        torch.manual_seed(0)
        model = Experts("mxfp8", 4, 160, 64, layers=1).cuda().eval()
        offs = _offsets([2, 0, 3, 1])
        x = torch.randn(6, 160, dtype=torch.bfloat16, device="cuda")
        with (
            torch.no_grad(),
            _kernel_spy() as spy,
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            compiled = self._compile(
                model, [x, offs], grouped_mm_kernel=True, grouped_mm_dense_max_macs=None
            )
            out = compiled(x, offs)
        spy.assert_not_called()
        self.assertEqual(_fused(compiled), [])
        self.assertNotIn(torch.ops.aten._grouped_mm.default, _graph_targets(compiled))
        self.assertEqual(_in_pytorch(compiled), [])
        self.assertTrue(
            any("K=160 is not a multiple of 128" in line for line in logs.output)
        )
        _assert_close(out, model.reference(x, offs))

    def test_build_failure_leaves_the_pair_unfused_and_is_retried(self):
        from torch_tensorrt.dynamo.conversion.impl import _quantized_grouped_mm_kernel

        model = Experts("nvfp4", 4, 64, 64, layers=1).cuda().eval()
        offs = _offsets([1, 2, 0, 1])
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        _quantized_grouped_mm_kernel._compile_for.cache_clear()
        self.addCleanup(_quantized_grouped_mm_kernel._compile_for.cache_clear)
        with (
            torch.no_grad(),
            mock.patch.object(
                _quantized_grouped_mm_kernel,
                "_signature",
                side_effect=RuntimeError("no kernel"),
            ) as build,
            _kernel_spy() as spy,
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            for _ in range(2):
                compiled = self._compile(
                    model,
                    [x, offs],
                    grouped_mm_kernel=True,
                    grouped_mm_dense_max_macs=None,
                )
        spy.assert_not_called()
        # Each compile tries the kernel again, in case the failure was temporary.
        self.assertEqual(build.call_count, 2)
        self.assertTrue(any("no kernel" in line for line in logs.output))
        self.assertEqual(_fused(compiled), [])
        self.assertNotIn(torch.ops.aten._grouped_mm.default, _graph_targets(compiled))
        self.assertEqual(_in_pytorch(compiled), [])
        with torch.no_grad():
            _assert_close(compiled(x, offs), model.reference(x, offs))

    @parameterized.expand(
        [
            ("grouped_mm", "torch.ops.aten._grouped_mm.default"),
            ("fused_op", "torch.ops.tensorrt.grouped_mm_nvfp4.default"),
            ("dequantize", "torch.ops.tensorrt.dequantize_nvfp4_experts.default"),
        ]
    )
    def test_torch_executed_ops_keep_the_pair_in_pytorch(self, _, excluded):
        model = Experts("nvfp4", 4, 64, 64, layers=1).cuda().eval()
        offs = _offsets([1, 2, 0, 1])
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(
                model,
                [x, offs],
                grouped_mm_kernel=True,
                torch_executed_ops={excluded},
            )
        spy.assert_not_called()
        self.assertEqual(_fused(compiled), [])
        if excluded == "torch.ops.aten._grouped_mm.default":
            self.assertIn(torch.ops.aten._grouped_mm.default, _graph_targets(compiled))
        else:
            # Left unfused, the pair takes the 16-bit path in the engine.
            self.assertNotIn(
                torch.ops.aten._grouped_mm.default, _graph_targets(compiled)
            )

    def test_torch_executed_ops_keep_the_index_in_pytorch(self):
        model = IndexedExperts("nvfp4", 4, 64, 64, layers=1).cuda().eval()
        index = torch.tensor([0, 3, 2, 1], device="cuda")
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(
                model,
                [x, index],
                grouped_mm_kernel=True,
                torch_executed_ops={"torch.ops.aten.index.Tensor"},
            )
            out = compiled(x, index)
            expected = model(x, index)
        spy.assert_not_called()
        self.assertIn(torch.ops.aten.index.Tensor, _in_pytorch(compiled))
        _assert_close(out, expected)

    @parameterized.expand(
        [
            ("short_offs", (3, 64), (1,), r"offs must have shape \(2,\).* \(1,\)"),
            (
                "wrong_k",
                (3, 128),
                (2,),
                r"mat1 must have shape \(rows, 64\).* \(3, 128\)",
            ),
        ]
    )
    def test_shapes_other_than_the_kernel_was_built_for_are_refused(
        self, _, mat1, offs, error
    ):
        with self.assertRaisesRegex(ValueError, error):
            _quantized_op_shape(mat1, offs, _nvfp4(2, 16, 64))

    def test_shapes_the_kernel_was_built_for_convert(self):
        weight, scale, scale_2 = _nvfp4(2, 1, 64)
        # With N=1, .contiguous() keeps this layout, whose stride 1 at N cannot be
        # viewed as int32.
        weight = weight.reshape(2, 32, 1).transpose(1, 2)
        self.assertEqual(
            _quantized_op_shape((-1, 64), (2,), (weight, scale, scale_2)), (-1, 1)
        )

    def test_without_the_setting_the_weights_are_dequantized_at_build_time(self):
        torch.manual_seed(0)
        model = Experts("nvfp4", 4, 64, 64).cuda().eval()
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        offs = _offsets([1, 1, 1, 1])
        with torch.no_grad(), _kernel_spy() as spy:
            compiled = self._compile(
                model,
                [x, offs],
                grouped_mm_kernel=False,
                grouped_mm_dense_max_macs=None,
            )
            out = compiled(x, offs)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(_in_pytorch(compiled), [])
        self.assertNotIn(torch.ops.aten._grouped_mm.default, _graph_targets(compiled))
        _assert_close(out, model.reference(x, offs))

    def test_failed_plugin_registration_can_be_retried(self):
        # A fresh process, since registering the plugins is once per process.
        script = """
import tensorrt.plugin as trtp
from unittest import mock
from torch_tensorrt.dynamo.conversion.impl import _quantized_grouped_mm_kernel as kernel

calls = []
real = trtp.aot_impl
def flaky(name):
    calls.append(name)
    if len(calls) == 2:
        raise RuntimeError("registration failed")
    return real(name)

with mock.patch.object(trtp, "aot_impl", flaky):
    try:
        kernel.plugin(True, False)
    except RuntimeError:
        pass
    else:
        raise SystemExit("the failure was not raised")
for nvfp4 in (True, False):
    for indexed in (True, False):
        kernel.plugin(nvfp4, indexed)
print("ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        # TensorRT may print warnings first, so only the last line is the script's.
        self.assertEqual(result.stdout.splitlines()[-1:], ["ok"], result.stderr)


if __name__ == "__main__":
    run_tests()
