# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch._higher_order_ops.scan import scan
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt import Input
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import aten_ops_converters, impl
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    sort_stable_validator,
    sort_validator,
)

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestSortConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((3, 2, 4), 0, True),
            ((2, 3, 4, 5), 1, True),
            ((2, 3, 4, 5), 2, False),
            ((6, 7, 5, 4, 5), 4, False),
            ((1, 5, 2, 1), -1, True),
            ((1, 2, 5, 3), -2, False),
            ((6, 2, 1, 3), -4, True),
            # ITopKLayer requires rank >= 2; converter broadcasts rank-1
            ((64,), 0, False),
            ((64,), 0, True),
            ((16,), -1, True),
        ]
    )
    def test_sort(self, input_shape, dim, descending):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.default(x, dim, descending)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sort(),
            inputs,
            enable_passes=True,
            use_dynamo_tracer=True,
        )

    def test_sort_bool(self):
        # TensorRT's TopK rejects bool, so the sort runs in int32. Equal values can come
        # in any order, so only the sorted values are compared. Adding a bool to them
        # gives 1 for True + True, and 2 if they stayed int32.
        class Sort(nn.Module):
            def forward(self, x):
                values = torch.ops.aten.sort.default(x, -1, True)[0]
                return torch.ops.aten._to_copy.default(values + x, dtype=torch.float32)

        inputs = [torch.tensor([[True, False, True], [False, False, True]])]
        self.run_test(Sort(), inputs, enable_passes=True, use_dynamo_tracer=True)


class TestSortConverterDynamic(DispatchTestCase):
    @parameterized.expand(
        [
            (
                "3d_dynamic_descending",
                (2, 1, 4),
                (3, 2, 4),
                (3, 3, 4),
                2,
                True,
            ),
            (
                "4d_dynamic_ascending",
                (2, 2, 1, 4),
                (2, 2, 2, 4),
                (3, 3, 2, 4),
                3,
                False,
            ),
            (
                "4d_dynamic_descending_neg_dim",
                (1, 3, 1, 1),
                (2, 3, 2, 2),
                (3, 3, 2, 4),
                -3,
                True,
            ),
        ]
    )
    def test_sort_dynamic(self, _, min_shape, opt_shape, max_shape, dim, descending):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.default(x, dim, descending)

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=torch.float,
            ),
        ]
        self.run_test_with_dynamic_shape(
            Sort(),
            input_specs,
            output_dtypes=[torch.float, torch.int64],
            use_dynamo_tracer=True,
        )


@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestSortValidatorDefaultDim(TestCase):
    """Regression test for https://github.com/pytorch/TensorRT/issues/3777.

    sort_validator is only consulted by the partitioner, which
    DispatchTestCase bypasses (it interprets the traced graph directly), so
    the cases above don't exercise it. torch.sort(x) with no explicit dim
    omits dim from the FX node's args entirely (relying on the schema
    default of -1), so this goes through the full compile() pipeline, where
    sort_validator used to crash with `IndexError: tuple index out of
    range` from indexing node.args[1] unconditionally.
    """

    def test_sort_default_dim_compiles(self):
        class Sort(nn.Module):
            def forward(self, x):
                values, _ = torch.sort(x)
                return values

        mod = Sort().eval().cuda()
        inputs = [torch.randn(4, 8).cuda()]
        trt_mod = torch_tensorrt.compile(
            mod, ir="dynamo", inputs=inputs, min_block_size=1
        )
        acc_count = sum(
            1 for name, _ in trt_mod.named_children() if "_run_on_acc" in name
        )
        self.assertEqual(acc_count, 1)
        torch.testing.assert_close(trt_mod(*inputs), mod(*inputs))

    def test_sort_scalar_input_falls_back(self):
        """A 0-D (scalar) input has no dim to normalize: get_positive_dim
        computes dim % rank, and rank=0 for a scalar raises ZeroDivisionError.
        sort_validator must reject scalar inputs before reaching that call so
        the node falls back to PyTorch instead of crashing the partitioner."""

        class Sort(nn.Module):
            def forward(self, x):
                values, _ = torch.sort(x)
                return values

        mod = Sort().eval().cuda()
        inputs = [torch.tensor(5.0).cuda()]
        trt_mod = torch_tensorrt.compile(
            mod, ir="dynamo", inputs=inputs, min_block_size=1
        )
        acc_count = sum(
            1 for name, _ in trt_mod.named_children() if "_run_on_acc" in name
        )
        self.assertEqual(acc_count, 0)
        torch.testing.assert_close(trt_mod(*inputs), mod(*inputs))


class TestSortValidator(unittest.TestCase):
    def _sort_node(self, fn):
        class Mod(nn.Module):
            def forward(self, x):
                return fn(x)

        gm = torch.export.export(Mod(), (torch.randn(4, 8),)).module()
        return next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.sort.default
        )

    def test_defaulted_dim_does_not_raise(self):
        # export drops dim=-1, so args is (x,) only; indexing args[1] used to IndexError
        node = self._sort_node(lambda x: torch.sort(x))
        self.assertEqual(len(node.args), 1)
        self.assertTrue(sort_validator(node))

    def test_explicit_dim_still_works(self):
        node = self._sort_node(lambda x: torch.sort(x, 0))
        self.assertGreaterEqual(len(node.args), 2)
        self.assertTrue(sort_validator(node))


needs_trt_10_8 = unittest.skipIf(
    not is_tensorrt_version_supported("10.8.0"), "The converter needs TensorRT 10.8"
)


@needs_trt_10_8
class TestSortStableValidator(unittest.TestCase):
    def _accepts(self, x, before=lambda x: x, **settings):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.sort(before(x), dim=0, stable=True)

        ep = torch.export.export(Sort(), (x,))
        sort = next(n for n in ep.graph.nodes if n.target is torch.ops.aten.sort.stable)
        return sort_stable_validator(sort, CompilationSettings(**settings))

    @parameterized.expand(
        [
            ("longest_rows", True, torch.zeros(3840, 273, dtype=torch.int32)),
            ("too_long", False, torch.arange(3841)),
            ("most_rows", True, torch.zeros(9, 1024, dtype=torch.int32)),
            ("too_many_rows", False, torch.zeros(9, 1025, dtype=torch.int32)),
            ("too_many_elements", False, torch.zeros(3840, 512, dtype=torch.int32)),
            ("first_of_four_dims", True, torch.zeros(3, 2, 2, 2, dtype=torch.int32)),
            (
                "first_of_five_dims",
                False,
                torch.zeros(3, 2, 2, 2, 2, dtype=torch.int32),
            ),
            ("scalar", False, torch.tensor(9)),
            ("float", False, torch.rand(9)),
            # Export makes a symbol for the 18 elements, but all sizes of the program are fixed.
            ("view", True, torch.arange(18)[:9]),
            ("getitem", False, torch.arange(9), {operator.getitem}),
            ("getitem_by_name", False, torch.arange(9), {"_operator.getitem"}),
        ]
    )
    def test_limits(self, _, converts, x, torch_executed_ops=()):
        accepts = self._accepts(x, torch_executed_ops=torch_executed_ops)
        self.assertEqual(accepts, converts)

    @parameterized.expand(
        [
            (
                "cond",
                lambda x: torch.cond(
                    x.sum() > 0, lambda x: x + 1, lambda x: x * 2, (x,)
                ),
            ),
            (
                "scan",
                lambda x: scan(lambda total, y: (total + y, total * y), x.sum(), x)[1],
            ),
            (
                "while_loop",
                lambda x: torch.while_loop(
                    lambda i, x: i < 3, lambda i, x: (i + 1, x + i), (x.sum(), x)
                )[1],
            ),
            (
                "embedding_bag",
                lambda x: torch._embedding_bag(torch.rand(9, 2), x, x[:3])[0].int(),
            ),
            ("item", lambda x: x + x.max().item()),
        ]
    )
    def test_program_stays_in_pytorch(self, _, before):
        self.assertFalse(self._accepts(torch.arange(18)[:9], before))

    def test_full_compile_skips_the_speed_limits(self):
        for length, converts in ((3840, True), (3841, False)):
            x = torch.zeros(length, 1025, dtype=torch.int32)
            self.assertEqual(self._accepts(x, require_full_compilation=True), converts)

    @parameterized.expand(
        [
            ("tensorrt", "is_tensorrt_version_supported", True),
            # cumsum_validator refuses refit on TensorRT-RTX before 1.7 too.
            ("tensorrt_rtx_refit", "is_tensorrt_rtx_version_supported", False),
        ]
    )
    def test_old_version_stays_in_pytorch(self, _, version_check, immutable_weights):
        for new in (True, False):
            with mock.patch.object(
                aten_ops_converters, version_check, return_value=new
            ):
                accepts = self._accepts(
                    torch.arange(9), immutable_weights=immutable_weights
                )
            self.assertEqual(accepts, new)


@needs_trt_10_8
class TestSortStableConverter(DispatchTestCase):
    """Every row here has many equal elements, which must stay in input order."""

    def _check(self, shape, dim, descending, dtype):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.stable(
                    x, stable=True, dim=dim, descending=descending
                )

        values = [False, True]
        if dtype != torch.bool:
            # float32 cannot hold the two largest values.
            limits = torch.iinfo(dtype)
            values = [limits.min, -1, 0, limits.max - 1, limits.max]
        x = torch.tensor(values, dtype=dtype)[torch.randint(len(values), shape)]
        self.run_test(
            Sort(),
            [x],
            rtol=0,
            atol=0,
            enable_passes=True,
            use_dynamo_tracer=True,
        )

    cases = [
        ("row", (100,), -1, True, torch.int64),
        # The longest rows that TopK sorts, and as many of them as the converter takes.
        ("longest_rows", (273, 3840), 1, False, torch.int32),
        ("four_dims", (50, 3, 2, 2), 0, True, torch.int32),
        ("mask", (2, 60), -1, False, torch.bool),
    ]

    @parameterized.expand(cases)
    def test_sort_stable(self, _, *case):
        self._check(*case)

    @parameterized.expand(cases)
    def test_topk_returns_equal_elements_last_to_first(self, _, *case):
        # TensorRT does not say in which order TopK returns equal elements.
        topk = impl.topk.topk

        def last_to_first(ctx, target, source_ir, name, x, k, dim, *args):
            x = impl.slice.flip(ctx, target, source_ir, f"{name}_flip", x, [dim])
            values, indices = topk(ctx, target, source_ir, name, x, k, dim, *args)
            return values, impl.elementwise.sub(
                ctx, target, source_ir, f"{name}_unflip", k - 1, indices
            )

        with mock.patch.object(impl.topk, "topk", last_to_first):
            self._check(*case)


@needs_trt_10_8
@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestSortStableCompile(TestCase):
    def _compile(self, fn, inputs):
        class Mod(nn.Module):
            def forward(self, x):
                return fn(x)

        trt_mod = torch_tensorrt.compile(
            Mod(), ir="dynamo", inputs=inputs, min_block_size=1
        )
        in_pytorch = {
            node.target
            for sub in trt_mod.modules()
            if isinstance(sub, torch.fx.GraphModule)
            for node in sub.graph.nodes
            if node.op == "call_function" and node.target is not operator.getitem
        }
        return trt_mod, in_pytorch

    @parameterized.expand(
        [
            ("sorted_rows", lambda x, rows: rows.argsort(dim=0, stable=True)),
            (
                "sort_of_fixed_size",
                lambda x, rows: rows + x.sum((0, 1)).argsort(stable=True)[0],
            ),
        ]
    )
    def test_dynamic_program_stays_in_pytorch(self, _, fn):
        # Only export knows that a row has 16 elements, and the split needs it. It gets it
        # because the sort runs in PyTorch and a new engine starts behind it.
        def halves(x):
            rows = x.view(x.shape[0] * x.shape[1], -1)
            return torch.sub(*fn(x, rows).split(8, dim=1))

        x = Input(
            min_shape=(1, 1, 16),
            opt_shape=(2, 3, 16),
            max_shape=(4, 8, 16),
            dtype=torch.int32,
        )
        trt_mod, in_pytorch = self._compile(halves, [x])
        self.assertIn(torch.ops.aten.sort.stable, in_pytorch)
        for batch, length in ((2, 3), (4, 8)):
            x = torch.randint(
                -4, 4, (batch, length, 16), dtype=torch.int32, device="cuda"
            )
            torch.testing.assert_close(trt_mod(x), halves(x), rtol=0, atol=0)

    def test_sort_in_torch_cond_stays_in_pytorch(self):
        # TensorRT cannot build this torch.cond, so it must not go into an engine.
        def fn(x):
            return torch.cond(
                x.sum() > 0,
                lambda x: x.sort(stable=True)[0].to(torch.int8),
                lambda x: x.to(torch.int8) * 2,
                (x,),
            )

        x = torch.randint(-4, 4, (2, 60), dtype=torch.int32, device="cuda")
        trt_mod, in_pytorch = self._compile(fn, [x])
        self.assertIn(torch.ops.aten.sort.stable, in_pytorch)
        torch.testing.assert_close(trt_mod(x), fn(x), rtol=0, atol=0)

    def test_torch_compile_converts(self):
        def fn(x):
            return x.argsort(stable=True)

        x = torch.randint(-4, 4, (2, 60), dtype=torch.int32, device="cuda")
        options = {"min_block_size": 1, "pass_through_build_failures": True}
        compiled = torch.compile(fn, backend="torch_tensorrt", options=options)
        with mock.patch.object(
            impl.topk, "stable_sort", wraps=impl.topk.stable_sort
        ) as converter:
            torch.testing.assert_close(compiled(x), fn(x), rtol=0, atol=0)
        converter.assert_called_once()

    @parameterized.expand(
        [
            ("order", lambda x, _, order: x.gather(1, order[..., None].expand_as(x))),
            ("values", lambda x, values, _: x[0][values]),
        ]
    )
    def test_equal_sorts_before_attentions(self, _, make_query):
        skip_if_trt_rtx_turing(self, "bfloat16")

        # The order moves the valid tokens to the front, as in the text connector of LTX-2.
        # TensorRT can crash if it merges the 2 sorts.
        def fn(x):
            def attend(dim, context):
                valid = (x[..., 0] > 0).int()
                result = valid.sort(dim=dim, descending=True, stable=True)
                query = make_query(x, *result)[:, None]
                return nn.functional.scaled_dot_product_attention(
                    query, context, context
                )

            return attend(1, x[:, None, :30]) + attend(-1, x[:, None, 30:])

        x = torch.randn(2, 60, 16, dtype=torch.bfloat16, device="cuda")
        trt_mod, in_pytorch = self._compile(fn, [x])
        self.assertEqual(in_pytorch, set())
        torch.testing.assert_close(trt_mod(x), fn(x), rtol=2e-2, atol=2e-2)

    def test_outputs_keep_int64(self):
        # TopK gives int32 indices, and these products need int64.
        def fn(x):
            values, order = torch.sort(torch.topk(x, 2)[1].reshape(-1), stable=True)
            return values * 2**30, order * 2**30

        # No equal scores in a row, so this topk picks what it picks in PyTorch.
        x = torch.rand(64, 8, device="cuda").argsort(-1).float()
        trt_mod, in_pytorch = self._compile(fn, [x])
        self.assertEqual(in_pytorch, set())
        torch.testing.assert_close(trt_mod(x), fn(x), rtol=0, atol=0)


if __name__ == "__main__":
    run_tests()
