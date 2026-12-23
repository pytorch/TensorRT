import contextlib
import importlib.util
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt.dynamo._engine_cache import BaseEngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import aten_ops_converters, impl
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS,
    validator_state,
    with_new_validator_state,
)
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    grouped_mm_kernel_validator,
    grouped_mm_validator,
)
from torch_tensorrt.kernels import _common, _triton

from ..testing_utilities import (
    convertible_gemm_dtype,
    grouped_mm_kernel_requirements_missing,
)
from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestHistcConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((32,), 8, 0.0, 7.0),
            ((16, 4), 4, -1.0, 2.0),
            ((64,), 16, 0.0, 15.0),
        ]
    )
    def test_histc(self, shape, bins, lo, hi):
        class Histc(nn.Module):
            def forward(self, x):
                return torch.ops.aten.histc.default(x, bins, lo, hi)

        inputs = [torch.rand(*shape) * (hi - lo + 2) + lo - 1]
        self.run_test(Histc(), inputs, use_dynamo_tracer=True)

    def test_histc_integer_ids(self):
        class Histc(nn.Module):
            def forward(self, x):
                return torch.ops.aten.histc.default(x, 8, 0, 7)

        inputs = [torch.randint(0, 8, (64,), dtype=torch.int32)]
        self.run_test(Histc(), inputs, use_dynamo_tracer=True)


_KERNEL_ON = CompilationSettings(grouped_mm_kernel=True)


def _decline_cause(name):
    if name == "old_triton":
        return patch.object(
            _triton, "_triton_import", side_effect=ImportError("Triton 3.4")
        )
    if name == "triton_driver":
        return patch.object(
            _triton._triton_import().runtime.driver.active,
            "get_current_target",
            side_effect=RuntimeError("no launcher"),
        )
    if name == "sm75":
        return patch.object(torch.cuda, "get_device_capability", return_value=(7, 5))
    if name == "no_ptx_limit":
        return patch.object(_triton, "_driver_max_ptx_version", return_value=None)
    if name == "ptx_not_loaded":
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        # Only kernels that built are cached, so drop them to load the PTX again.
        _grouped_mm_kernel._compile_for.cache_clear()
        return patch.object(_common, "load_ptx", return_value=(223, 0))
    if name == "thor_triton_3_6":
        stack = contextlib.ExitStack()
        stack.enter_context(
            patch.object(torch.cuda, "get_device_capability", return_value=(11, 0))
        )
        stack.enter_context(
            patch.object(_triton._triton_import(), "__version__", "3.6.0")
        )
        return stack
    return contextlib.nullcontext()


def _kernel_spy():
    return patch.object(impl.moe, "grouped_mm_kernel", wraps=impl.moe.grouped_mm_kernel)


class _OffsFromNonzero(nn.Module):
    def forward(self, x, w, a, b):
        offs = torch.cat([a.nonzero(), b.nonzero()]).flatten()
        return torch.ops.aten._grouped_mm.default(x, w, offs.to(torch.int32))


def _grouped_mm_in_pytorch(compiled):
    return [
        node
        for module in compiled.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.target == torch.ops.aten._grouped_mm.default
    ]


class TestGroupedMMConverter(DispatchTestCase):
    # Each case checks which converter took the op.
    @parameterized.expand(
        [
            ("dense", False, 16, 32, 24, (3, 5, 0, 8), torch.bfloat16),
            (
                "dense_8_groups",
                False,
                32,
                64,
                48,
                (3, 5, 0, 4, 6, 0, 5, 9),
                torch.bfloat16,
            ),
            (
                "kernel_fp16_partial_tiles",
                True,
                300,
                40,
                136,
                (0, 129, 1, 0, 170),
                torch.float16,
            ),
        ]
    )
    def test_grouped_mm(self, _, kernel, rows, k, n, counts, dtype):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")
        if kernel:
            self._require_kernel()

        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        experts = len(counts)
        offs = torch.cumsum(torch.tensor(counts), 0).to(torch.int32)
        self.assertEqual(offs[-1].item(), rows, "Offsets must cover every output row.")
        x = torch.randn(rows, k, dtype=dtype)
        w = torch.randn(experts, k, n, dtype=dtype)
        # Float16 outputs near 6 are 0.004 apart, so a sum in another order can round
        # one step away from PyTorch.
        tolerance = {"rtol": 1e-2, "atol": 1e-2} if dtype == torch.float16 else {}
        with _kernel_spy() as spy:
            self.run_test(
                GroupedMM(),
                [x, w, offs],
                use_dynamo_tracer=True,
                grouped_mm_kernel=kernel,
                **tolerance,
            )
        self.assertEqual(spy.called, kernel)

    def test_grouped_mm_kwargs_offs(self):
        skip_if_trt_rtx_turing(self, "bfloat16")

        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs=offs)

        rows, k, n, experts = 16, 32, 24, 4
        counts = torch.tensor([3, 5, 0, 8])
        offs = torch.cumsum(counts, 0).to(torch.int32)
        self.assertEqual(offs[-1].item(), rows, "Offsets must cover every output row.")
        x = torch.randn(rows, k, dtype=torch.bfloat16)
        w = torch.randn(experts, k, n, dtype=torch.bfloat16)
        self.run_test(
            GroupedMM(),
            [x, w, offs],
            use_dynamo_tracer=True,
        )

    @parameterized.expand(
        [
            ("kwarg", (8, 8, 8, 8), True),
            ("positional", (3, 5, 0, 8), False),
        ]
    )
    def test_grouped_mm_constant_offs(self, _, counts, offs_as_kwarg):
        # Fixed group sizes held in a buffer reach the converter as a constant
        # torch.Tensor, not an ITensor.
        skip_if_trt_rtx_turing(self, "bfloat16")

        class FixedGroups(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(len(counts), 32, 24))
                self.register_buffer(
                    "offs", torch.cumsum(torch.tensor(counts), 0).to(torch.int32)
                )

            def forward(self, x):
                if offs_as_kwarg:
                    return torch.ops.aten._grouped_mm.default(x, self.w, offs=self.offs)
                return torch.ops.aten._grouped_mm.default(x, self.w, self.offs)

        x = torch.randn(sum(counts), 32, dtype=torch.bfloat16)
        self.run_test(
            FixedGroups().to(torch.bfloat16),
            [x],
            use_dynamo_tracer=True,
        )

    @parameterized.expand(
        [
            ("float32_turing", torch.float32, True, False),
            ("float16_turing", torch.float16, True, True),
            ("float32_not_turing", torch.float32, False, True),
        ]
    )
    def test_grouped_mm_validator_declines_fp32_on_turing(
        self, _, dtype, turing, expected
    ):
        # The dense lowering is a GEMM, and TensorRT-RTX has no FP32 GEMM on Turing
        # (SM 7.5), so an FP32 op runs in PyTorch when Turing is a target, also when
        # the compile must run fully in TensorRT.
        node = self._grouped_mm_node(
            dtype=dtype, groups=4, rows=64, k=32, n=32, kernel=False
        )
        full = CompilationSettings(require_full_compilation=True)
        with patch.object(
            aten_ops_converters, "trt_rtx_targets_turing", return_value=turing
        ):
            self.assertEqual(grouped_mm_validator(node), expected)
            self.assertEqual(grouped_mm_validator(node, full), expected)

    @parameterized.expand(
        [
            ("at_limit", 16384, 1024, 1024, 16, True),
            ("above_limit", 16385, 1024, 1024, 16, False),
            ("one_group", 32768, 4096, 4096, 1, True),
        ]
    )
    def test_grouped_mm_validator_dense_cost(self, _, rows, k, n, experts, expected):
        node = self._grouped_mm_node(groups=experts, rows=rows, k=k, n=n, kernel=False)
        limit = CompilationSettings(grouped_mm_dense_max_macs=2**38)
        self.assertEqual(grouped_mm_validator(node, limit), expected)
        full = CompilationSettings(
            require_full_compilation=True, grouped_mm_dense_max_macs=2**38
        )
        self.assertTrue(grouped_mm_validator(node, full))
        # The limit is opt-in: a default compile converts the op as before.
        self.assertTrue(grouped_mm_validator(node))

    def test_grouped_mm_validator_declines_dynamic_rows(self):
        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        args = (
            torch.empty(64, 32, device="meta", dtype=torch.bfloat16),
            torch.empty(4, 32, 24, device="meta", dtype=torch.bfloat16),
            torch.empty(4, device="meta", dtype=torch.int32),
        )
        rows = torch.export.Dim("rows", min=2, max=4096)
        ep = torch.export.export(
            GroupedMM(), args, dynamic_shapes=({0: rows}, None, None)
        )
        node = next(
            nd
            for nd in ep.graph.nodes
            if nd.target == torch.ops.aten._grouped_mm.default
        )
        # The dense lowering would pin the row count, even where the settings would
        # otherwise keep the op in TensorRT.
        settings = CompilationSettings(
            assume_dynamic_shape_support=True, require_full_compilation=True
        )
        # The registry asks more than once per node, and the op leaves the engine, so
        # one warning per node says why.
        with self.assertLogs(
            "torch_tensorrt.dynamo.conversion.aten_ops_converters", level="WARNING"
        ) as logs:
            self.assertFalse(grouped_mm_validator(node, settings))
            self.assertFalse(grouped_mm_validator(node, settings))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("needs static shapes", logs.output[0])

    def test_grouped_mm_takes_a_constant_symbolic_row_count(self):
        # A row count the program fixes is a SymInt with a constant value, so the dense
        # lowering takes the op with default settings.
        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                torch._check(x.shape[0] == 64)
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        args = (
            torch.empty(64, 32, device="meta", dtype=torch.bfloat16),
            torch.empty(4, 32, 24, device="meta", dtype=torch.bfloat16),
            torch.empty(4, device="meta", dtype=torch.int32),
        )
        ep = torch.export.export(
            GroupedMM(), args, dynamic_shapes=({0: torch.export.Dim.AUTO}, None, None)
        )
        node = next(
            nd
            for nd in ep.graph.nodes
            if nd.target == torch.ops.aten._grouped_mm.default
        )
        self.assertIsInstance(node.args[0].meta["val"].shape[0], torch.SymInt)
        with patch.object(
            DYNAMO_CONVERTERS, "compilation_settings", CompilationSettings()
        ):
            converter = DYNAMO_CONVERTERS[node][0]
        self.assertIs(converter, aten_ops_converters.aten_ops_grouped_mm)

    @parameterized.expand(
        [
            ("masked_dense", "masked", False),
            ("masked_kernel", "masked", True),
            ("masked_returned_kernel", "masked_returned", True),
            ("masked_k_dense", "masked_k", False),
            ("masked_k_kernel", "masked_k", True),
            ("masked_x_kernel", "masked_x", True),
            ("runtime_kernel", "runtime", True),
            ("sliced_kernel", "sliced", True),
        ]
    )
    def test_grouped_mm_size_from_another_op(self, _, how, kernel):
        # TensorRT sees -1 for a size of the weights or of x picked by a mask, and for
        # the length of offs built at run time or sliced to half an input. In
        # masked_returned, the engine also returns the tensor that the kernel reads.
        skip_if_trt_rtx_turing(self, "bfloat16")
        if how.startswith("masked") and torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx:
            self.skipTest("TensorRT-RTX runs w[mask] in PyTorch, so it sees the size")
        if kernel:
            self._require_kernel()

        class Sliced(nn.Module):
            def forward(self, x, w, y):
                return torch.ops.aten._grouped_mm.default(x, w, y[: y.shape[0] // 2])

        class Masked(nn.Module):
            def forward(self, x, w, offs, mask):
                return torch.ops.aten._grouped_mm.default(x, w[mask], offs)

        class MaskedReturned(nn.Module):
            def forward(self, x, w, offs, mask):
                w = w[mask]
                return torch.ops.aten._grouped_mm.default(x, w, offs), w

        class MaskedK(nn.Module):
            def forward(self, x, w, offs, mask):
                return torch.ops.aten._grouped_mm.default(x, w[:, mask], offs)

        class MaskedX(nn.Module):
            def forward(self, x, w, offs, mask):
                return torch.ops.aten._grouped_mm.default(x[:, mask], w, offs)

        x = torch.randn(8, 16, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(6, 16, 24, dtype=torch.bfloat16, device="cuda")
        y = torch.tensor([2, 4, 6, 8, 0, 0, 0, 0], dtype=torch.int32, device="cuda")
        a = torch.tensor([0, 0, 1, 0, 1], device="cuda")
        b = torch.tensor([0, 0, 0, 0, 0, 0, 1, 0, 1], device="cuda")
        mask = torch.tensor([True, False, True, True, False, True], device="cuda")
        more_b = torch.tensor([0, 0, 0, 0, 0, 1, 1, 0, 1], device="cuda")
        more_mask = torch.tensor([True, True, True, True, False, True], device="cuda")
        wide, k = w[:4].repeat(1, 2, 1), torch.arange(32, device="cuda")
        wide_x = x.repeat(1, 2)
        # Each forbidden input gives a smaller, then a larger, size than the one the
        # engine was built for.
        model, args, forbidden, dynamic_shapes = {
            "runtime": (
                _OffsFromNonzero(),
                (x, w[:4], a, b),
                [(x, w[:4], a, torch.zeros_like(b)), (x, w[:4], a, more_b)],
                None,
            ),
            "sliced": (
                Sliced(),
                (x, w[:4], y),
                [(x, w[:4], y[:6]), (x, w[:4], torch.cat([y, y[:2]]))],
                (None, None, {0: torch.export.Dim.AUTO}),
            ),
            "masked": (
                Masked(),
                (x, w, y[:4], mask),
                [(x, w, y[:4], ~mask), (x, w, y[:4], more_mask)],
                None,
            ),
            "masked_returned": (
                MaskedReturned(),
                (x, w, y[:4], mask),
                [(x, w, y[:4], ~mask), (x, w, y[:4], more_mask)],
                None,
            ),
            "masked_k": (
                MaskedK(),
                (x, wide, y[:4], k < 16),
                [(x, wide, y[:4], k < 8), (x, wide, y[:4], k < 24)],
                None,
            ),
            "masked_x": (
                MaskedX(),
                (wide_x, w[:4], y[:4], k < 16),
                [(wide_x, w[:4], y[:4], k < 8), (wide_x, w[:4], y[:4], k < 24)],
                None,
            ),
        }[how]
        ep = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)
        with _kernel_spy() as spy:
            compiled = torch_tensorrt.dynamo.compile(
                ep,
                arg_inputs=list(args),
                min_block_size=1,
                pass_through_build_failures=True,
                grouped_mm_kernel=kernel,
            )
        self.assertEqual(spy.called, kernel)
        self.assertEqual(_grouped_mm_in_pytorch(compiled), [])
        torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-2, atol=1e-2)
        for inputs in forbidden:
            with self.assertRaises(RuntimeError):
                compiled(*inputs)

    def _compile_with_nonzero_in_pytorch(self, **settings):
        # The nonzero outputs are then engine inputs. Their opt shapes give offs another
        # length than the 4 groups.
        skip_if_trt_rtx_turing(self, "bfloat16")
        args = (
            torch.randn(8, 16, dtype=torch.bfloat16, device="cuda"),
            torch.randn(4, 16, 24, dtype=torch.bfloat16, device="cuda"),
            torch.tensor([0, 1], device="cuda"),
            torch.tensor([0, 0, 0, 1, 0, 1, 0, 0, 1], device="cuda"),
        )
        model = _OffsFromNonzero()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, args),
            arg_inputs=list(args),
            min_block_size=1,
            pass_through_build_failures=True,
            torch_executed_ops={torch.ops.aten.nonzero.default},
            **settings,
        )
        return compiled, model, args

    def test_grouped_mm_dense_takes_offs_of_any_length(self):
        # Unlike the kernel, the dense lowering does not check the length of offs.
        from torch_tensorrt.dynamo import partitioning

        lengths = []
        real = partitioning.construct_submodule_inputs

        def recorded(*args, **kwargs):
            inputs = real(*args, **kwargs)
            dynamic = torch_tensorrt.Input._ShapeMode.DYNAMIC
            lengths.append(
                sum(i.shape["opt_shape"][0] for i in inputs if i.shape_mode == dynamic)
            )
            return inputs

        with patch.object(partitioning, "construct_submodule_inputs", recorded):
            compiled, model, args = self._compile_with_nonzero_in_pytorch()
        self.assertTrue(any(lengths))
        self.assertNotIn(4, lengths)
        self.assertEqual(_grouped_mm_in_pytorch(compiled), [])
        torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-2, atol=1e-2)

    def test_grouped_mm_kernel_fails_on_offs_of_another_length(self):
        # The kernel lowering checks the length of offs, so this engine does not build.
        self._require_kernel()
        with self.assertRaisesRegex(RuntimeError, "_grouped_mm_offs"):
            self._compile_with_nonzero_in_pytorch(grouped_mm_kernel=True)

    @parameterized.expand(
        [
            ("true", True),
            ("zero", 0),
            ("negative", -1),
            ("float", 2.5),
        ]
    )
    def test_grouped_mm_dense_max_macs_rejects_non_positive_integers(self, _, value):
        with self.assertRaises(ValueError):
            CompilationSettings(grouped_mm_dense_max_macs=value)

    @parameterized.expand(
        [
            ("bfloat16", torch.bfloat16, None, True),
            ("float32", torch.float32, None, False),
            ("bias", torch.bfloat16, ("bias", None), False),
            ("out_dtype_same", torch.bfloat16, ("out_dtype", torch.bfloat16), True),
            ("out_dtype_float32", torch.bfloat16, ("out_dtype", torch.float32), False),
            ("mat2_float16", torch.bfloat16, (1, torch.float16), False),
            ("offs_int64", torch.bfloat16, (2, torch.int64), False),
        ]
    )
    def test_grouped_mm_kernel_validator(self, _, dtype, change, expected):
        node = self._grouped_mm_node(dtype=dtype, kernel=expected)
        # PyTorch's export rejects most of these, so the node is changed after export.
        if change is not None:
            where, value = change
            if isinstance(where, int):
                arg = node.args[where]
                arg.meta["val"] = arg.meta["val"].to(value)
            else:
                node.kwargs = {**node.kwargs, where: value or node.args[2]}
        self.assertEqual(grouped_mm_kernel_validator(node, _KERNEL_ON), expected)
        # The kernel is opt-in.
        self.assertFalse(grouped_mm_kernel_validator(node, CompilationSettings()))
        self.assertFalse(grouped_mm_kernel_validator(node))

    @parameterized.expand([("dynamo_compile",), ("torch_compile",)])
    def test_grouped_mm_dense_ignores_overflow_in_other_groups(self, entry):
        # The dense lowering computes every row with every group's weights. Group 2
        # has no rows, and its products overflow float16 to inf, which times 0 is nan.
        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        x = torch.rand(8, 16, dtype=torch.float16, device="cuda") + 0.5
        w = torch.rand(4, 16, 24, dtype=torch.float16, device="cuda")
        w[2] = 1e4
        offs = torch.tensor([2, 4, 4, 8], dtype=torch.int32, device="cuda")
        model, args = GroupedMM(), (x, w, offs)
        settings = {"min_block_size": 1, "pass_through_build_failures": True}
        with patch.object(impl.moe, "grouped_mm", wraps=impl.moe.grouped_mm) as dense:
            if entry == "torch_compile":
                # The converters run in fake tensor mode here, where a constant made
                # with torch has no data.
                compiled = torch.compile(model, backend="tensorrt", options=settings)
            else:
                compiled = torch_tensorrt.dynamo.compile(
                    torch.export.export(model, args), arg_inputs=list(args), **settings
                )
            out = compiled(*args)
        torch._dynamo.reset()
        dense.assert_called_once()
        torch.testing.assert_close(out, model(*args), rtol=1e-2, atol=1e-2)

    def _require_kernel(self):
        reason = grouped_mm_kernel_requirements_missing()
        if reason is not None:
            self.skipTest(f"the grouped GEMM kernel is unavailable: {reason}")

    def _grouped_mm_node(
        self,
        dynamic_shapes=None,
        groups=8,
        dtype=torch.bfloat16,
        rows=512,
        k=256,
        n=128,
        kernel=True,
    ):
        # The validator checks the op before the machine, so only a case the kernel
        # takes needs the kernel's requirements.
        if kernel:
            self._require_kernel()

        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        # Only the shapes matter, so meta tensors keep large cases cheap.
        args = (
            torch.empty(rows, k, device="meta", dtype=dtype),
            torch.empty(groups, k, n, device="meta", dtype=dtype),
            torch.empty(groups, device="meta", dtype=torch.int32),
        )
        ep = torch.export.export(GroupedMM(), args, dynamic_shapes=dynamic_shapes)
        return next(
            nd
            for nd in ep.graph.nodes
            if nd.target == torch.ops.aten._grouped_mm.default
        )

    def test_grouped_mm_kernel_validator_zero_width(self):
        # N=0 would give the kernel an empty launch grid. PyTorch's export rejects
        # such a weight, so the node is changed after export.
        node = self._grouped_mm_node(kernel=False)
        mat2 = node.args[1]
        mat2.meta["val"] = mat2.meta["val"][..., :0]
        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            on = CompilationSettings(grouped_mm_kernel=True)
            self.assertFalse(grouped_mm_kernel_validator(node, on))
        self.assertIn("does not take an op where N is 0", logs.output[0])

    @parameterized.expand([("k", {0: 1, 1: 1}), ("n", {1: 2})])
    def test_grouped_mm_kernel_validator_unaligned_rows(self, _, dims):
        # A K or N that is not a multiple of 8 starts rows off 16-byte alignment, which
        # PyTorch's export rejects, so the node is changed after export.
        node = self._grouped_mm_node(kernel=False)
        for arg, dim in dims.items():
            val = node.args[arg].meta["val"]
            node.args[arg].meta["val"] = val.narrow(dim, 0, val.shape[dim] - 4)
        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            on = CompilationSettings(grouped_mm_kernel=True)
            self.assertFalse(grouped_mm_kernel_validator(node, on))
        self.assertIn("K or N is not a multiple of 8", logs.output[0])

    @parameterized.expand([("k",), ("n",), ("groups",)])
    def test_grouped_mm_kernel_validator_dynamic_dims(self, dim):
        # K, N and the group count are compiled into the kernel.
        k, n = (8 * torch.export.Dim(f"{d}8", min=1, max=64) for d in "kn")
        groups = torch.export.Dim("groups", min=2, max=64)
        dynamic_shapes = {
            "k": ({1: k}, {1: k}, None),
            "n": (None, {2: n}, None),
            "groups": (None, {0: groups}, {0: groups}),
        }[dim]
        node = self._grouped_mm_node(dynamic_shapes=dynamic_shapes, kernel=False)
        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            on = CompilationSettings(grouped_mm_kernel=True)
            self.assertFalse(grouped_mm_kernel_validator(node, on))
        self.assertIn("a dimension other than the row count is dynamic", logs.output[0])

    def test_grouped_mm_kernel_validator_warns_once_per_condition(self):
        # Ops that fail the same condition share one warning in a compile.
        first = self._grouped_mm_node(kernel=False)
        second = self._grouped_mm_node(kernel=False)
        second.name = f"{first.name}_1"
        for node in (first, second):
            node.args[0].meta["val"] = node.args[0].meta["val"].float()

        @with_new_validator_state
        def compile_once():
            on = CompilationSettings(grouped_mm_kernel=True)
            self.assertFalse(grouped_mm_kernel_validator(first, on))
            self.assertFalse(grouped_mm_kernel_validator(second, on))

        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            compile_once()
        self.assertEqual(len(logs.records), 1)
        self.assertIn("torch.float32", logs.output[0])

    def test_dynamic_rows_warning_suggests_the_kernel(self):
        rows = torch.export.Dim("rows", min=2, max=4096)
        node = self._grouped_mm_node(dynamic_shapes=({0: rows}, None, None))
        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            self.assertFalse(grouped_mm_validator(node, CompilationSettings()))
        self.assertIn("needs static shapes", logs.output[0])
        self.assertIn("grouped_mm_kernel=True", logs.output[0])

    def test_dynamic_rows_warning_survives_a_broken_triton(self):
        # The hint only words the warning, so a Triton that fails to import must not
        # fail a compile that leaves the op to PyTorch.
        rows = torch.export.Dim("rows", min=2, max=4096)
        node = self._grouped_mm_node(dynamic_shapes=({0: rows}, None, None))
        with (
            patch.object(_triton, "_triton_import", side_effect=RuntimeError("broken")),
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            self.assertFalse(grouped_mm_validator(node, CompilationSettings()))
        self.assertIn("needs static shapes", logs.output[0])
        self.assertNotIn("grouped_mm_kernel=True", logs.output[0])

    def test_grouped_mm_kernel_validator_takes_a_constant_symbolic_k(self):
        # Under Dim.AUTO a K the program fixes stays a SymInt with a constant value,
        # which the kernel compiles in like a static K.
        self._require_kernel()

        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                torch._check(x.shape[1] == 64)
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        args = (
            torch.empty(32, 64, device="meta", dtype=torch.bfloat16),
            torch.empty(4, 64, 48, device="meta", dtype=torch.bfloat16),
            torch.empty(4, device="meta", dtype=torch.int32),
        )
        rows = torch.export.Dim("rows", min=2, max=4096)
        auto = torch.export.Dim.AUTO
        ep = torch.export.export(
            GroupedMM(), args, dynamic_shapes=({0: rows, 1: auto}, {1: auto}, None)
        )
        node = next(
            nd
            for nd in ep.graph.nodes
            if nd.target == torch.ops.aten._grouped_mm.default
        )
        self.assertIsInstance(node.args[0].meta["val"].shape[1], torch.SymInt)
        self.assertTrue(grouped_mm_kernel_validator(node, _KERNEL_ON))

    def test_grouped_mm_kernel_validator_one_group(self):
        # The kernel also takes one group with a static row count, so a tuning trial,
        # whose copy of the graph has the example row count, picks the same converter.
        node = self._grouped_mm_node(groups=1)
        self.assertTrue(grouped_mm_kernel_validator(node, _KERNEL_ON))
        rows = torch.export.Dim("rows", min=2)
        node = self._grouped_mm_node(groups=1, dynamic_shapes=({0: rows}, None, None))
        self.assertTrue(grouped_mm_kernel_validator(node, _KERNEL_ON))

    @parameterized.expand(
        [
            ("old_triton", {}, "Triton 3.4"),
            ("triton_driver", {}, "no launcher"),
            ("sm75", {}, "8.0"),
            ("thor_triton_3_6", {}, "Triton 3.7"),
            ("no_ptx_limit", {}, "highest PTX version"),
            ("ptx_not_loaded", {}, "could not load its PTX"),
            (
                "hardware_compatible",
                {"hardware_compatible": True},
                "hardware_compatible",
            ),
            ("windows", {"enable_cross_compile_for_windows": True}, "Windows"),
        ]
    )
    def test_grouped_mm_kernel_validator_says_why_it_declines(
        self, cause, settings, reason
    ):
        # The op declines with one warning that names the cause, however often the
        # registry asks in one compile, and each compile warns again, even with the
        # same settings object, as refit uses.
        node = self._grouped_mm_node()
        on = CompilationSettings(grouped_mm_kernel=True, **settings)

        @with_new_validator_state
        def compile_once():
            self.assertFalse(grouped_mm_kernel_validator(node, on))
            self.assertFalse(grouped_mm_kernel_validator(node, on))

        with (
            _decline_cause(cause),
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            compile_once()
            compile_once()
        self.assertEqual(len(logs.records), 2)
        self.assertIn(reason, logs.output[0])

    def test_engine_cache_key_logs_nothing(self):
        # The key records whether the kernel takes each op; the warnings belong to the
        # compile.
        node = self._grouped_mm_node(kernel=False)
        on = CompilationSettings(grouped_mm_kernel=True, hardware_compatible=True)
        with self.assertNoLogs(aten_ops_converters.__name__, level="WARNING"):
            BaseEngineCache.get_hash(torch.fx.GraphModule({}, node.graph), [], on)

    def test_validator_state_outside_an_entry_point_is_kept_per_graph(self):
        # A direct registry lookup, as the converter test harness makes, still keeps
        # what validators learn, so a kernel that fails to build is not compiled again
        # on every lookup.
        node = self._grouped_mm_node(kernel=False)
        other = self._grouped_mm_node(kernel=False)
        state = validator_state(node, "probe", dict)
        self.assertIs(validator_state(node, "probe", dict), state)
        self.assertIsNot(validator_state(other, "probe", dict), state)

    @parameterized.expand(
        [
            ("fast_partition",),
            ("global_partition",),
            ("hierarchical_adjacency_partition",),
        ]
    )
    def test_partitioning_has_its_own_validator_state(self, partition):
        # Partitioning runs the validators, so it warns again after an earlier lookup
        # on the same graph, as a compile does.
        from torch_tensorrt.dynamo import partitioning

        # The kernel does not take FP32 matrices, so each run of the validator warns.
        node = self._grouped_mm_node(dtype=torch.float32, kernel=False)
        gm = torch.fx.GraphModule({}, node.graph)
        with (
            patch.object(DYNAMO_CONVERTERS, "compilation_settings", _KERNEL_ON),
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            self.assertFalse(grouped_mm_kernel_validator(node, _KERNEL_ON))
            getattr(partitioning, partition)(gm, min_block_size=1)
        warnings = [line for line in logs.output if "torch.float32" in line]
        self.assertEqual(len(warnings), 2, logs.output)

    @parameterized.expand([("convert_module",), ("interpret_module_to_result",)])
    def test_conversion_has_its_own_validator_state(self, entry):
        # A direct conversion runs the validators, so it warns again on each call, as a
        # compile does, and would try a kernel that did not build again.
        from torch_tensorrt import Input
        from torch_tensorrt.dynamo import conversion

        # TensorRT-RTX has no FP32 GEMM on Turing. Thus, use FP16 tensors with int64
        # offsets, so that the conversion still warns.
        node = self._grouped_mm_node(
            dtype=torch.float16, groups=4, rows=64, k=32, n=32, kernel=False
        )
        offs = node.args[2]
        offs.meta["val"] = offs.meta["val"].to(torch.int64)
        gm = torch.fx.GraphModule({}, node.graph)
        inputs = [
            Input(shape=(64, 32), dtype=torch.float16),
            Input(shape=(4, 32, 32), dtype=torch.float16),
            Input(shape=(4,), dtype=torch.int64),
        ]
        with self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs:
            for _ in range(2):
                getattr(conversion, entry)(gm, inputs, _KERNEL_ON)
        warnings = [line for line in logs.output if "torch.int64" in line]
        self.assertEqual(len(warnings), 2, logs.output)

    @parameterized.expand([("compile",), ("torch_compile",)])
    def test_lowering_and_conversion_share_one_validator_state(self, entry):
        # A lowering pass and the converters remember the same things in one compile.
        from torch_tensorrt.dynamo import _compiler
        from torch_tensorrt.dynamo.backend import backends

        seen = []

        def probe(fn):
            def wrapped(*args, **kwargs):
                node = next(iter(args[0].graph.nodes))
                seen.append(validator_state(node, "probe", dict))
                return fn(*args, **kwargs)

            return wrapped

        dtype = convertible_gemm_dtype()
        model = nn.Linear(8, 8).eval().to("cuda", dtype)
        inputs = (torch.randn(2, 8, device="cuda", dtype=dtype),)
        lowering = _compiler if entry == "compile" else backends
        with (
            patch.object(lowering, "post_lowering", probe(lowering.post_lowering)),
            patch.object(_compiler, "convert_module", probe(_compiler.convert_module)),
        ):
            if entry == "compile":
                torch_tensorrt.dynamo.compile(
                    torch.export.export(model, inputs), inputs, min_block_size=1
                )
            else:
                options = {"min_block_size": 1}
                torch.compile(model, backend="tensorrt", options=options)(*inputs)
        torch._dynamo.reset()
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(all(state is seen[0] for state in seen))

    @parameterized.expand(
        [
            ("unset", torch.bfloat16, {}, True),
            ("set", torch.bfloat16, {"grouped_mm_kernel": True}, False),
            (
                "hardware_compatible",
                torch.bfloat16,
                {"hardware_compatible": True},
                False,
            ),
            ("float32", torch.float32, {}, False),
            ("old_triton", torch.bfloat16, {}, False),
            ("no_cuda_python", torch.bfloat16, {}, False),
            ("cuda_namespace_only", torch.bfloat16, {}, False),
            ("no_gpu", torch.bfloat16, {}, False),
        ]
    )
    def test_dense_warning_suggests_the_kernel_only_where_it_helps(
        self, name, dtype, settings, hint
    ):
        # Above this grouped_mm_dense_max_macs, so the dense converter declines and warns.
        node = self._grouped_mm_node(
            dtype=dtype, groups=64, rows=8192, k=2048, n=2048, kernel=hint
        )
        real_find_spec = importlib.util.find_spec
        missing = {
            "no_cuda_python": patch.object(
                importlib.util,
                "find_spec",
                side_effect=lambda module: (
                    None if module.startswith("cuda") else real_find_spec(module)
                ),
            ),
            # Other packages, such as cuda-tile, also install the cuda namespace.
            "cuda_namespace_only": patch.object(
                importlib.util,
                "find_spec",
                side_effect=lambda module: (
                    None
                    if module in ("cuda.bindings", "cuda.cuda")
                    else real_find_spec(module)
                ),
            ),
            # Without a GPU the dense validator must not raise.
            "no_gpu": patch.object(torch.cuda, "is_available", return_value=False),
        }.get(name, _decline_cause(name))
        # The hint must not start Triton's driver or compile the kernel for users who did
        # not opt in.
        with (
            missing,
            patch.object(
                aten_ops_converters,
                "_grouped_mm_kernel_unavailable",
                side_effect=AssertionError("the hint started Triton"),
            ),
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            self.assertFalse(
                grouped_mm_validator(
                    node,
                    CompilationSettings(grouped_mm_dense_max_macs=2**38, **settings),
                )
            )
        self.assertEqual("grouped_mm_kernel=True" in logs.output[-1], hint)


class TestGroupedMMValidator(unittest.TestCase):
    def test_grouped_mm_validator_keeps_dynamic_rows(self):
        # Checking a dynamic-rows grouped_mm must not specialize the rows
        # (e.g. the token count of a decode graph's MoE layer)
        from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
            grouped_mm_validator,
        )

        class GroupedMM(nn.Module):
            def forward(self, x, w, offs):
                return torch.ops.aten._grouped_mm.default(x, w, offs)

        x = torch.randn(16, 32, dtype=torch.bfloat16)
        w = torch.randn(4, 32, 24, dtype=torch.bfloat16)
        offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
        rows = torch.export.Dim("rows", min=2, max=64)
        ep = torch.export.export(
            GroupedMM(), (x, w, offs), dynamic_shapes=({0: rows}, None, None)
        )
        node = next(
            n for n in ep.graph.nodes if n.target == torch.ops.aten._grouped_mm.default
        )
        grouped_mm_validator(node)

        sym = node.args[0].meta["val"].shape[0].node
        value_range = sym.shape_env.var_to_range[sym.expr]
        self.assertLess(value_range.lower, value_range.upper)


if __name__ == "__main__":
    run_tests()
