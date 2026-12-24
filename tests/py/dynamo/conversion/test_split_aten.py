# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo.conversion import UnsupportedOperatorException
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    has_static_shapes_in_args,
)

from ..testing_utilities import convertible_gemm_dtype
from .harness import DispatchTestCase


# FIXME: check about implicit and explicit batch
class TestSplitConverterNoDim(DispatchTestCase):
    @parameterized.expand(
        [
            ("split_size_or_sections_no_dim", 2),
        ]
    )
    def test_split(self, _, split_size_or_tensor):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split.Tensor(input, split_size_or_tensor)
                return out

        input = [torch.randn(10).reshape(5, 2)]
        self.run_test(
            TestModule(),
            input,
        )

    @parameterized.expand(
        [
            ("split_size_or_sections_list_no_dim_list", [1, 4]),
        ]
    )
    def test_split_list(self, _, split_size_or_tensor):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split_with_sizes.default(
                    input, split_size_or_tensor
                )
                return out

        input = [torch.randn(10).reshape(5, 2)]
        self.run_test(
            TestModule(),
            input,
        )

    @parameterized.expand(
        [
            ("split_size_or_sections_dims", 2, 1),
        ]
    )
    def test_split(self, _, split_size_or_tensor, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split.Tensor(input, split_size_or_tensor, dim)
                return out

        input = [torch.randn(10).reshape(5, 2)]
        self.run_test(
            TestModule(),
            input,
        )

    @parameterized.expand(
        [
            ("split_size_or_sections_list_dims", [1, 1], 1),
        ]
    )
    def test_split_dim_list(self, _, split_size_or_tensor, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split_with_sizes.default(
                    input, split_size_or_tensor, dim
                )
                return out

        input = [torch.randn(10).reshape(5, 2)]
        self.run_test(
            TestModule(),
            input,
        )

    @parameterized.expand(
        [
            ("split_size_or_sections_list_dims_not_full_list", [1, 1], 1),
        ]
    )
    def test_split_dim_list(self, _, split_size_or_tensor, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split_with_sizes.default(
                    input, split_size_or_tensor, dim
                )
                return out

        input = [torch.randn(15).reshape(5, 3)]
        with self.assertRaises(RuntimeError):
            self.run_test(
                TestModule(),
                input,
            )

    @parameterized.expand(
        [
            ("select_split_size_or_sections_dim_dynamic_shape", 2, 1),
            ("select_split_size_or_sections_non_divisible_dim_dynamic_shape", 3, 1),
        ]
    )
    def test_split_dynamic(self, _, split_size_or_tensor, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split.Tensor(input, split_size_or_tensor, dim)
                return out

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=[1, 10, 1],
                opt_shape=[1, 10, 10],
                max_shape=[1, 10, 10],
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule(),
            input_specs,
        )

    @parameterized.expand(
        [
            ("select_split_size_or_sections_dim_dynamic_shape_on_first_axis", 2, 1),
        ]
    )
    def test_split_dynamic_first_axis_dynamic(self, _, split_size_or_tensor, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.split.Tensor(input, split_size_or_tensor, dim)
                return out

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=[1, 10, 10],
                opt_shape=[3, 10, 10],
                max_shape=[5, 10, 10],
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule(),
            input_specs,
        )

    @parameterized.expand(
        [
            ("select_chunk_dim", 6, 0),
        ]
    )
    def test_split_dynamic(self, _, chunk, dim):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                out = torch.ops.aten.chunk(input, chunk, dim)
                return out

        input = [torch.randn(11)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(
                TestModule(),
                input,
            )

    def test_dynamic_split_sections_decline_conversion(self):
        columns = 8

        class RuntimeSections(torch.nn.Module):
            def forward(self, x, k):
                first_size = k.item()
                torch._check(first_size >= 1)
                torch._check(first_size <= columns - 1)
                return torch.split(x, [first_size, columns - first_size], dim=1)

        class LiteralSections(torch.nn.Module):
            def forward(self, x, k):
                return torch.split(x, [3, columns - 3], dim=1)

        def get_split_node(model, args):
            exported = torch.export.export(model, args)
            return next(
                node
                for node in exported.graph.nodes
                if node.target == torch.ops.aten.split_with_sizes.default
            )

        args = (torch.rand(4, columns), torch.tensor([3]))
        validator = has_static_shapes_in_args([1])

        self.assertFalse(validator(get_split_node(RuntimeSections(), args), None))
        self.assertTrue(validator(get_split_node(LiteralSections(), args), None))

    @parameterized.expand([("rows", 0), ("columns", -1)])
    def test_split_size_fixed_by_export(self, _, dim):
        # The check makes export fix the size at 2. The engine input still allows 1 to 2.
        # TensorRT drops the unused half with its bounds check, so only the reshape
        # refuses 1.
        class Model(torch.nn.Module):
            def forward(self, x):
                torch._check(x.shape[dim] == 2)
                return torch.cat([x, -x], dim).chunk(2, dim)[0]

        def sample(size, other):
            return torch.randn((size, other) if dim == 0 else (other, size)).cuda()

        model = Model().eval().cuda()
        x = sample(2, 8)
        auto = torch.export.Dim.AUTO
        exported = torch.export.export(
            model, (x,), dynamic_shapes=({0: auto, 1: auto},), strict=False
        )
        trt_mod = torch_tensorrt.dynamo.compile(
            exported, arg_inputs=(x,), min_block_size=1, require_full_compilation=True
        )
        for other in (8, 5):
            x = sample(2, other)
            torch.testing.assert_close(trt_mod(x), model(x))
        # 1x16 has as many elements as 2x8. An engine input that does not allow 1 would
        # say "refused shape" instead.
        for other in (8, 16):
            with self.assertRaisesRegex(
                RuntimeError, "rejected the input shapes|infer_shapes error"
            ):
                trt_mod(sample(1, other))

    @unittest.skipIf(
        torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx,
        "nonzero is not supported for tensorrt_rtx",
    )
    def test_split_of_selected_rows(self):
        class Model(torch.nn.Module):
            def forward(self, table, mask):
                return torch.split(table[mask], [1, 3])

        model = Model().eval().cuda()
        table = torch.randn(8, 4).cuda()
        row = torch.arange(8).cuda()
        example = (table, row < 4)
        trt_mod = torch_tensorrt.dynamo.compile(
            torch.export.export(model, example, strict=False),
            arg_inputs=example,
            min_block_size=1,
            require_full_compilation=True,
        )
        torch.testing.assert_close(trt_mod(*example), model(*example))
        options = {"min_block_size": 1, "pass_through_build_failures": True}
        compiled = torch.compile(model, backend="torch_tensorrt", options=options)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            torch.testing.assert_close(compiled(*example), model(*example))
        # Both parts fit into 5 rows, so only the reshape refuses them.
        with self.assertRaisesRegex(RuntimeError, "failed to run engine"):
            trt_mod(table, row < 5)

    def test_split_constant_parameter_input(self):
        class ConstantSplitModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(1, 6), requires_grad=False)

            def forward(self, x):
                scale, shift = torch.ops.aten.split.Tensor(self.weight, 3, -1)
                return x * scale + shift

        self.run_test(
            ConstantSplitModule(),
            [torch.randn(2, 3)],
        )

    def test_split_with_sizes_folded_constant_input(self):
        class FoldedModulationModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 6)
                self.register_buffer("cond", torch.randn(1, 4))

            def forward(self, x):
                mod = self.proj(self.cond)
                scale, shift = torch.ops.aten.split_with_sizes.default(mod, [3, 3], -1)
                return x * scale + shift

        dtype = convertible_gemm_dtype()
        self.run_test(
            FoldedModulationModule().to(dtype),
            [torch.randn(2, 3, dtype=dtype)],
            use_dynamo_tracer=True,
        )


if __name__ == "__main__":
    run_tests()
