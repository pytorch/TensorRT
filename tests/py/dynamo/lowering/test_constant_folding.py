# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import threading
import types
import unittest
from unittest import mock

import torch
import torch_tensorrt
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions import (
    CONSTANT_FOLD_EXCLUSION_META_KEY,
)
from torch_tensorrt.dynamo.lowering.passes import (
    complex_decomposition_adapter,
    constant_folding,
)
from torch_tensorrt.dynamo.lowering.passes.constant_folding import constant_fold

from ..quantization_utils import quantization_available

# PyTorch before 2.9, as on JetPack, has only the older allow_tf32 flags.
_HAS_FP32_PRECISION = hasattr(torch.backends.cuda.matmul, "fp32_precision")
if _HAS_FP32_PRECISION:
    from torch.testing._internal.common_utils import recover_orig_fp32_precision
else:

    def recover_orig_fp32_precision(fn):
        return fn


class _Permute(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1, 512, 513))

    def forward(self, x):
        return x + self.weight.permute(0, 2, 1)


class _Squeeze(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1, 512, 513))

    def forward(self, x):
        return x + self.weight.squeeze()


class _AsStrided(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(512, 513))

    def forward(self, x):
        return x + torch.as_strided(self.weight, size=(512, 513), stride=(513, 1))


class _Select(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(512, 513))

    def forward(self, x):
        return x + self.weight[0]


@torch.library.custom_op("constant_folding_test::quantize", mutates_args=())
def _quantize(x: torch.Tensor) -> torch.Tensor:
    raise AssertionError("constant folding ran the quantize op")


@_quantize.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


class TestConstantFolding(TestCase):
    def _export_and_fold(self, model, example_input):
        exported_program = torch.export.export(model, (example_input,))
        return constant_fold(exported_program.module(), CompilationSettings())

    def _assert_installed(self, gm, op):
        self.assertNotIn(op, [node.target for node in gm.graph.nodes])
        self.assertTrue(
            any(name.startswith("_frozen_param") for name, _ in gm.named_parameters())
        )

    def test_folded_constants_are_deepcopy_safe_parameters(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return x + self.weight.sin()

        example_input = (torch.randn(4, 4),)

        for offload_module_to_cpu in (False, True):
            with self.subTest(offload_module_to_cpu=offload_module_to_cpu):
                exported_program = torch.export.export(Model(), example_input)
                gm = exported_program.module()
                gm = constant_fold(
                    gm,
                    CompilationSettings(offload_module_to_cpu=offload_module_to_cpu),
                )

                frozen_parameters = [
                    parameter
                    for name, parameter in gm.named_parameters()
                    if name.startswith("_frozen_param")
                ]
                self.assertEqual(len(frozen_parameters), 1)

                frozen_parameter = frozen_parameters[0]
                self.assertIsInstance(frozen_parameter, torch.nn.Parameter)
                self.assertFalse(frozen_parameter.requires_grad)
                self.assertIsNone(frozen_parameter.grad_fn)

                copy.deepcopy(gm)

    def test_repeats_of_an_op_on_a_constant_fold_once(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                x = x + self.weight.sin()
                for _ in range(3):
                    x = x @ self.weight.sin().t()
                # Returned, so it must stay a tensor of its own.
                return x, self.weight.sin()

        model = Model()
        example_input = torch.randn(4, 4)
        for offload_module_to_cpu in (False, True):
            with self.subTest(offload_module_to_cpu=offload_module_to_cpu):
                gm = constant_fold(
                    torch.export.export(model, (example_input,)).module(),
                    CompilationSettings(offload_module_to_cpu=offload_module_to_cpu),
                )
                frozen = [
                    name
                    for name, _ in gm.named_parameters()
                    if name.startswith("_frozen_param")
                ]
                # The sine, its transpose, and the returned sine.
                self.assertEqual(len(frozen), 3)
                torch.testing.assert_close(gm(example_input), model(example_input))

    @unittest.skipIf(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
        "TF32 needs an Ampere or newer GPU",
    )
    @unittest.skipUnless(_HAS_FP32_PRECISION, "needs the fp32_precision flags")
    @recover_orig_fp32_precision
    def test_float32_folds_follow_disable_tf32(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("position", torch.randn(1, 64, 32, 32))
                self.proj = torch.nn.Conv2d(64, 96, 1)
                self.register_buffer("table", torch.randn(32, 64))
                self.register_buffer("mix", torch.randn(64, 32))

            def forward(self, x):
                return x + self.proj(self.position) + self.table @ self.mix

        torch.manual_seed(0)
        model = Model().cuda().eval()
        example_input = torch.randn(1, 96, 32, 32, device="cuda")
        expected_conv = torch.nn.functional.conv2d(
            model.position.double(),
            model.proj.weight.double(),
            model.proj.bias.double(),
        )
        expected_matmul = model.table.double() @ model.mix.double()
        conv, matmul = torch.backends.cudnn.conv, torch.backends.cuda.matmul
        for disable_tf32 in (True, False):
            with self.subTest(disable_tf32=disable_tf32):
                conv.fp32_precision = matmul.fp32_precision = "tf32"
                with mock.patch.object(
                    constant_folding,
                    "_ieee_float32",
                    wraps=constant_folding._ieee_float32,
                ) as ieee_float32:
                    gm = constant_fold(
                        torch.export.export(model, (example_input,)).module(),
                        CompilationSettings(disable_tf32=disable_tf32),
                    )
                # With TF32 allowed, folding keeps the caller's settings.
                self.assertEqual(ieee_float32.called, disable_tf32)
                self.assertEqual(
                    (conv.fp32_precision, matmul.fp32_precision), ("tf32", "tf32")
                )
                if not disable_tf32:
                    continue
                folded = {
                    tuple(p.shape): p
                    for n, p in gm.named_parameters()
                    if n.startswith("_frozen_param")
                }
                for expected in (expected_conv, expected_matmul):
                    error = (folded[tuple(expected.shape)].double() - expected).abs()
                    self.assertLess(error.max().item(), 1e-5)

    def test_float32_folding_works_without_fp32_precision(self):
        # As before PyTorch 2.9: no fp32_precision flags, and matmul.allow_tf32 reads True for
        # both "high" and "medium" and sets "high".
        state = {"matmul": "medium"}

        class LegacyMatmul:
            @property
            def allow_tf32(self):
                return state["matmul"] != "highest"

            @allow_tf32.setter
            def allow_tf32(self, value):
                state["matmul"] = "high" if value else "highest"

        cudnn = types.SimpleNamespace(allow_tf32=True)
        with (
            mock.patch.object(torch.backends, "cudnn", cudnn),
            mock.patch.object(torch.backends.cuda, "matmul", LegacyMatmul()),
            mock.patch.object(
                torch, "get_float32_matmul_precision", lambda: state["matmul"]
            ),
            mock.patch.object(
                torch, "set_float32_matmul_precision", lambda p: state.update(matmul=p)
            ),
        ):
            with constant_folding._ieee_float32():
                self.assertEqual(
                    (cudnn.allow_tf32, state["matmul"]), (False, "highest")
                )
        self.assertEqual((cudnn.allow_tf32, state["matmul"]), (True, "medium"))

    @unittest.skipUnless(
        hasattr(torch.backends, "_get_fp32_precision_state"),
        "needs PyTorch that can read the stored fp32 precision settings",
    )
    @recover_orig_fp32_precision
    def test_float32_fold_keeps_inheriting_settings(self):
        # Conv must start out inheriting, or pinning its resolved value goes unnoticed.
        torch.backends._set_fp32_precision_state(
            {"cuda.conv": "default", "cuda.matmul": "none"}
        )
        before = torch.backends._get_fp32_precision_state()
        with constant_folding._ieee_float32():
            pass
        self.assertEqual(torch.backends._get_fp32_precision_state(), before)

    @unittest.skipUnless(_HAS_FP32_PRECISION, "needs the fp32_precision flags")
    @recover_orig_fp32_precision
    def test_overlapping_float32_folds_wait_for_each_other(self):
        conv, matmul = torch.backends.cudnn.conv, torch.backends.cuda.matmul
        inside, release = threading.Event(), threading.Event()

        def first():
            with constant_folding._ieee_float32():
                inside.set()
                release.wait(10)

        def second():
            with constant_folding._ieee_float32():
                pass

        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        conv.fp32_precision = matmul.fp32_precision = "tf32"
        try:
            threads[0].start()
            inside.wait(10)
            threads[1].start()
            threads[1].join(0.5)
            # The second fold must not start while the first one holds the flags.
            self.assertTrue(threads[1].is_alive())
            release.set()
            for t in threads:
                t.join(10)
            self.assertEqual(
                (conv.fp32_precision, matmul.fp32_precision), ("tf32", "tf32")
            )
        finally:
            release.set()

    def test_only_converter_safe_aliased_ops_skip_install(self):
        permute_gm = self._export_and_fold(_Permute(), torch.randn(1, 513, 512))
        self.assertIn(
            torch.ops.aten.permute.default,
            [node.target for node in permute_gm.graph.nodes],
        )
        self.assertFalse(
            any(
                name.startswith("_frozen_param")
                for name, _ in permute_gm.named_parameters()
            )
        )

        for model, example_input, op in (
            (
                _Squeeze(),
                torch.randn(512, 513),
                torch.ops.aten.squeeze.default,
            ),
            (
                _AsStrided(),
                torch.randn(512, 513),
                torch.ops.aten.as_strided.default,
            ),
            (
                _Select(),
                torch.randn(513),
                torch.ops.aten.select.int,
            ),
        ):
            with self.subTest(op=op):
                self._assert_installed(
                    self._export_and_fold(model, example_input),
                    op,
                )

    @unittest.skipIf(
        not quantization_available("torchao"),
        "torchao not installed or quantization tests disabled",
    )
    def test_aliased_permute_into_dequantize_is_installed(self):
        try:
            import torchao  # noqa: F401

            dequantize_affine = torch.ops.torchao.dequantize_affine.default
        except (ImportError, AttributeError):
            self.skipTest("torchao required")

        class Fp8WeightOnly(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(1025, 1024).to(torch.float8_e4m3fn),
                    requires_grad=False,
                )
                self.scale = torch.nn.Parameter(
                    torch.ones(1, 1025), requires_grad=False
                )

            def forward(self, x):
                weight = dequantize_affine(
                    self.weight.permute(1, 0),
                    [1024, 1],
                    self.scale,
                    None,
                    torch.float8_e4m3fn,
                    output_dtype=torch.float32,
                )
                return x @ weight

        gm = self._export_and_fold(Fp8WeightOnly(), torch.randn(2, 1024))
        targets = [node.target for node in gm.graph.nodes]
        self.assertNotIn(torch.ops.aten.permute.default, targets)
        self.assertIn(dequantize_affine, targets)

    def test_quantization_ops_on_constants_are_not_run(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return x @ (_quantize(self.weight * 2) + 1)

        gm = torch.export.export(Model(), (torch.randn(4, 4),)).module()
        quantize = torch.ops.constant_folding_test.quantize.default
        folder = constant_folding._TorchTensorRTConstantFolder(
            gm, skip_constructors=False
        )
        folder.quantization_ops.add(quantize)
        folder.run()

        folded = [node.target for node in folder.node_replacements]
        self.assertIn(torch.ops.aten.mul.Tensor, folded)
        self.assertNotIn(quantize, folded)
        self.assertNotIn(torch.ops.aten.add.Tensor, folded)

    @unittest.skipIf(
        not quantization_available("torchao"),
        "torchao not installed or quantization tests disabled",
    )
    def test_torchao_dequantize_of_a_constant_is_not_run(self):
        try:
            import torchao  # noqa: F401

            dequantize_affine = torch.ops.torchao.dequantize_affine.default
        except (ImportError, AttributeError):
            self.skipTest("torchao required")

        class Fp8WeightOnly(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(32, 64).to(torch.float8_e4m3fn), requires_grad=False
                )
                self.scale = torch.nn.Parameter(torch.ones(32, 1), requires_grad=False)

            def forward(self, x):
                weight = dequantize_affine(
                    self.weight,
                    [1, 64],
                    self.scale,
                    None,
                    torch.float8_e4m3fn,
                    output_dtype=torch.float32,
                )
                return x @ weight

        gm = torch.export.export(Fp8WeightOnly(), (torch.randn(2, 32),)).module()
        folder = constant_folding._TorchTensorRTConstantFolder(
            gm, skip_constructors=False
        )
        with mock.patch.object(
            torch.fx.Interpreter,
            "run_node",
            autospec=True,
            side_effect=torch.fx.Interpreter.run_node,
        ) as computed:
            folder.run()

        self.assertIn(dequantize_affine, [node.target for node in gm.graph.nodes])
        self.assertNotIn(
            dequantize_affine, [call.args[1].target for call in computed.call_args_list]
        )

    def test_nodes_marked_by_an_exclusion_rule_are_not_folded_past(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                values, _ = torch.max(self.weight * 2, dim=0)
                return x + values

        # A node that returns several tensors, and a read of a module attribute.
        for marked, folded in (
            (torch.ops.aten.max.dim, [torch.ops.aten.mul.Tensor]),
            ("get_attr", []),
        ):
            with self.subTest(marked=str(marked)):
                gm = torch.export.export(Model(), (torch.randn(4),)).module()
                for node in gm.graph.nodes:
                    if marked in (node.target, node.op):
                        node.meta[CONSTANT_FOLD_EXCLUSION_META_KEY] = {"test_rule"}
                folder = constant_folding._TorchTensorRTConstantFolder(
                    gm, skip_constructors=False
                )
                folder.run()
                self.assertEqual([n.target for n in folder.node_replacements], folded)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_aliased_view_models_compile_end_to_end(self):
        for model, example_input in (
            (_Permute(), torch.randn(1, 513, 512)),
            (_Squeeze(), torch.randn(512, 513)),
            (_AsStrided(), torch.randn(512, 513)),
            (_Select(), torch.randn(513)),
        ):
            model = model.eval().cuda()
            example_input = example_input.cuda()

            with self.subTest(model=type(model).__name__):
                with torch.no_grad():
                    expected = model(example_input)
                    exported_program = torch.export.export(model, (example_input,))
                    compiled_model = torch_tensorrt.dynamo.compile(
                        exported_program,
                        inputs=[example_input],
                        min_block_size=1,
                        require_full_compilation=True,
                        offload_module_to_cpu=True,
                    )
                    actual = compiled_model(example_input)

                torch.testing.assert_close(actual, expected)

    @unittest.skipIf(
        not torch.cuda.is_available()
        or not complex_decomposition_adapter.has_complex_decomposition(),
        "needs CUDA and the upstream complex decomposition",
    )
    def test_offloaded_constants_reach_the_complex_decomposition(self):
        # offload_module_to_cpu leaves folded constants on the CPU; the complex
        # decomposition retraces the graph and folds it again, and must neither
        # fall back over them nor mix them with the device tensors it adds.
        class Rotary(torch.nn.Module):
            def __init__(self):
                super().__init__()
                angles = torch.outer(torch.arange(16.0), torch.ones(4))
                self.register_buffer(
                    "freqs", torch.polar(torch.ones_like(angles), angles)
                )
                # Read only by constant folding, so the retraced module drops it.
                self.scale = torch.nn.Parameter(torch.ones(4))
                self.register_buffer("causal", torch.ones(8, 8).tril())

            def forward(self, x):
                freqs = self.freqs[: x.shape[0]] * self.scale.mean()
                z = torch.view_as_complex(x.reshape(x.shape[0], 4, 2))
                y = torch.view_as_real(z * freqs).flatten(1)
                q = y[None, None]
                # The retrace expands the attention, turning the folded mask into
                # a bias with scalars it creates on the device.
                attended = torch.nn.functional.scaled_dot_product_attention(
                    q, q, q, attn_mask=self.causal > 0
                )
                return y, attended

        model = Rotary().eval().cuda()
        example_input = torch.randn(8, 8, device="cuda")
        with (
            torch.no_grad(),
            mock.patch.object(
                complex_decomposition_adapter,
                "complex_graph_detection",
                side_effect=AssertionError("fell back to the legacy complex pass"),
            ),
        ):
            expected = model(example_input)
            exported_program = torch.export.export(model, (example_input,))
            compiled_model = torch_tensorrt.dynamo.compile(
                exported_program,
                inputs=[example_input],
                min_block_size=1,
                offload_module_to_cpu=True,
            )
            actual = compiled_model(example_input)

        torch.testing.assert_close(actual[0], expected[0])
        # TensorRT may run the attention's matrix multiplies in TF32.
        torch.testing.assert_close(actual[1], expected[1], rtol=0.02, atol=0.02)
        self.assertEqual(model.scale.device.type, "cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_offloaded_constant_moves_to_its_device_only_for_an_op_that_fails(
        self,
    ):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("c", torch.randn(4096))
                self.register_buffer("d", torch.randn(4096))

            def forward(self, x):
                # Fails with c on the CPU next to a scalar on the device.
                shifted = self.c + torch.zeros((), device=x.device)
                # Takes a source on another device and keeps the device of c.
                copied = torch.ops.aten.copy.default(self.c, self.d)
                return x * self.c.sin() + shifted + copied.sin()

        example_input = torch.randn(4096, device="cuda")
        gm = torch.export.export(Model().cuda(), (example_input,)).module()
        # What an earlier fold leaves with offload_module_to_cpu: the value on the
        # CPU, its metadata on the device.
        c = gm.c.cpu()
        gm.c = c
        d = gm.d.cpu()
        gm = constant_fold(gm, CompilationSettings(offload_module_to_cpu=True))

        folded = [
            getattr(gm, n.target).cpu() for n in gm.graph.nodes if n.op == "get_attr"
        ]
        self.assertTrue(any(torch.equal(t, c) for t in folded))
        # sin rounds differently on the GPU, so these show both still ran on the CPU.
        self.assertTrue(any(torch.equal(t, c.sin()) for t in folded))
        self.assertTrue(any(torch.equal(t, d.sin()) for t in folded))

    @unittest.skipIf(
        not torch.cuda.is_available()
        or not complex_decomposition_adapter.has_complex_decomposition(),
        "needs CUDA and the upstream complex decomposition",
    )
    def test_complex_fallback_does_not_hold_device_copies_of_offloaded_constants(
        self,
    ):
        from torch._functorch._aot_autograd import complex_decomposition

        class Rotary(torch.nn.Module):
            def __init__(self):
                super().__init__()
                angles = torch.outer(torch.arange(256.0), torch.ones(512))
                self.register_buffer(
                    "freqs", torch.polar(torch.ones_like(angles), angles)
                )
                self.scale = torch.nn.Parameter(torch.ones(512))

            def forward(self, x):
                z = torch.view_as_complex(x.reshape(256, 512, 2))
                return torch.view_as_real(z * (self.freqs * self.scale.mean()))

        settings = CompilationSettings(offload_module_to_cpu=True)
        example_input = torch.randn(256, 1024, device="cuda")
        exported_program = torch.export.export(Rotary().cuda(), (example_input,))
        # Folds freqs * scale into a 1 MiB constant kept on the CPU.
        gm = constant_fold(exported_program.module(), settings)

        def failing_retrace(gm, flat_args, decompositions):
            # Like a real retrace, its frame holds the constants it was handed.
            constants = [
                getattr(gm, n.target) for n in gm.graph.nodes if n.op == "get_attr"
            ]
            raise NotImplementedError(f"unsupported op, {len(constants)} constants")

        allocated = {}

        def legacy_pass(gm, settings):
            allocated["fallback"] = torch.cuda.memory_allocated()
            return gm

        with (
            mock.patch.object(
                complex_decomposition, "decompose_complex_in_graph", failing_retrace
            ),
            mock.patch.object(
                complex_decomposition_adapter, "complex_graph_detection", legacy_pass
            ),
        ):
            allocated["before"] = torch.cuda.memory_allocated()
            complex_decomposition_adapter.complex_decomposition_adapter(gm, settings)

        self.assertEqual(allocated["fallback"], allocated["before"])


if __name__ == "__main__":
    run_tests()
