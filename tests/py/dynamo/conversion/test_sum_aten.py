# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase


class TestSumConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((1, 2),),
            ((3, 2, 4),),
            ((2, 3, 4, 5),),
            ((6, 7, 5, 4, 5),),
        ]
    )
    def test_sum_dim_int_default(self, input_shape):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.default(x)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True),
            ((2, 3, 4, 5), 3, True),
            ((2, 3, 4, 5), None, False),
            ((6, 7, 5, 4, 5), 4, False),
            ((1, 5, 2, 1), -3, False),
            ((1, 5, 2, 3), -2, True),
            ((), 0, True),
        ]
    )
    def test_sum_dim_int(self, input_shape, dim, keep_dims):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True),
            ((3, 2, 4), [1], True),
            ((2, 1, 4, 5), None, True),
            ((2, 3, 4, 5), [0, 1, 2, 3], False),
            ((6, 7, 5, 4, 5), [1, 3, 4], False),
            ((6, 7, 5, 4, 5), [-5, -4, -2], False),
        ]
    )
    def test_sum_dim_tuple(self, input_shape, dim, keep_dims):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True, torch.int32, 0, 5),
            ((2, 3, 4, 5), None, True, torch.int32, -10, 10),
            ((2, 3, 4, 5), 2, False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), 4, False, torch.int32, -5, 5),
        ]
    )
    def test_sum_dim_int_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True, torch.int32, 0, 5),
            ((3, 2, 4), [1], True, torch.int32, 0, 5),
            ((2, 1, 4, 5), [0, 3], True, torch.int32, -10, 10),
            ((2, 3, 4, 5), None, False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), [1, 3, 4], False, torch.int32, -5, 5),
            ((6, 7, 5, 4, 5), [1, 3, 4], False, torch.bool, 0, 2),
            ((4, 7, 1, 5), None, True, torch.bool, 0, 2),
        ]
    )
    def test_sum_dim_tuple_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ("all", None, False),
            ("dim", 1, False),
        ]
    )
    def test_sum_int32_accumulates_in_int64(self, _, dim, keep_dims):
        # PyTorch sums integers in int64. This total is past 2**31, and its partial sums
        # are past 2**24, where float32 rounds.
        class Sum(nn.Module):
            def forward(self, x):
                if dim is None:
                    return torch.ops.aten.sum.default(x)
                return torch.ops.aten.sum.dim_IntList(x, [dim], keep_dims)

        inputs = [torch.full((2, 4), 2**30 + 1, dtype=torch.int32)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    def test_sum_bool_accumulates_in_int64(self):
        # The count is int64 in the engine too, so its square does not wrap.
        class Sum(nn.Module):
            def forward(self, x):
                count = torch.ops.aten.sum.default(x)
                return count * count

        inputs = [torch.ones(70000, dtype=torch.bool)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    @parameterized.expand(
        [
            ("int32", torch.int32, torch.int32, 2**24 + 1, 4),
            ("float", torch.float32, torch.float16, 1000.0, 4096),
        ]
    )
    def test_sum_dtype(self, _, dtype, input_dtype, value, size):
        # The division shows that the total is in dtype before the next op reads it.
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.default(x, dtype=dtype) // 2

        inputs = [torch.full((2, size // 2), value, dtype=input_dtype)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    @parameterized.expand(
        [
            # float16 would overflow past 65504.
            (
                "sum_float64_of_half",
                torch.sum,
                torch.float16,
                torch.float64,
                [1e3] * 70,
            ),
            # An int64 product would wrap 2**64 to 0.
            (
                "prod_float64_of_int64",
                torch.prod,
                torch.int64,
                torch.float64,
                [2**32, 2**32],
            ),
            # float32 would round 4097**3.
            (
                "prod_float64_of_int32",
                torch.prod,
                torch.int32,
                torch.float64,
                [4097] * 3,
            ),
            # An int64 sum would wrap 2**64 to 0.
            (
                "sum_float64_of_int64_wraps",
                torch.sum,
                torch.int64,
                torch.float64,
                [2**62] * 4,
            ),
            # An int64 product would wrap 2**80 to 0.
            (
                "prod_float64_of_int32_wraps",
                torch.prod,
                torch.int32,
                torch.float64,
                [2**20] * 4,
            ),
            # float32 rounds each value first, to 2**62 + 2**39 here.
            (
                "sum_float64_of_int64",
                torch.sum,
                torch.int64,
                torch.float64,
                [2**62 + 2**38 + 1, -1],
            ),
        ]
    )
    def test_reduce_read_by_next_op_stays_in_tensorrt(
        self, _, reduce, input_dtype, dtype, values
    ):
        # No engine takes such a result as an input, so the reduction runs in a dtype the
        # engine holds and stays in the engine of the op that reads it.
        class Reduce(nn.Module):
            def forward(self, x):
                return reduce(x, -1, dtype=dtype).float() * 2

        model = Reduce().eval().cuda()
        x = torch.tensor([values, values[::-1]], dtype=input_dtype, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1
        )
        names = [name for name, _ in compiled.named_children()]
        self.assertFalse(any("_run_on_gpu" in name for name in names))
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)

    @parameterized.expand(
        [
            (
                "avg_pool_of_int64",
                torch.tensor([[[[[1, 0], [2, 0]], [[1, 1], [2, 0]]]]]),
                lambda s: torch.nn.functional.avg_pool2d(s, 2).float(),
            ),
            (
                "int32_total_past_2_31",
                torch.full((1, 3), 2**30 + 64, dtype=torch.int32),
                lambda s: s.float(),
            ),
        ]
    )
    def test_sum_float64_read_by_next_op(self, _, x, consume):
        # An integer total is a float, so the pooling averages it. 2**30 + 64 rounds to
        # 2**30 in float32 and the total is past the int32 range, so only a total
        # reduced in int64 is exact.
        class Sum(nn.Module):
            def forward(self, x):
                return consume(x.sum(-1, dtype=torch.float64))

        model = Sum().eval().cuda()
        x = x.cuda()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1
        )
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)


class TestPrimsSumConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("int8", torch.int8, [5.0, 7.0]),
            ("bool", torch.bool, [2.0, 2.0]),
        ]
    )
    def test_sum_output_dtype(self, _, output_dtype, expected):
        # The engine casts the sum to output_dtype, so 260 wraps to 4. Eager prims.sum
        # cannot run with an output_dtype, so the expected values are fixed.
        class Sum(nn.Module):
            def forward(self, x):
                total = torch.ops.prims.sum.default(x, [1], output_dtype=output_dtype)
                return total.float() + 1

        x = torch.tensor([[100, 100, 60], [1, 2, 3]], dtype=torch.int32, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Sum(), (x,)), arg_inputs=[x], min_block_size=1
        )
        torch.testing.assert_close(
            compiled(x), torch.tensor(expected, device="cuda"), rtol=0, atol=0
        )

    @parameterized.expand(
        [
            ((3, 2, 4), [1]),
            ((2, 1, 4, 5), [1, 2]),
            ((2, 3, 4, 5), [0, 1, 2, 3]),
            ((6, 7, 5, 4, 5), [1, 3, 4]),
        ]
    )
    def test_sum_dim_sequence(self, input_shape, dim):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.prims.sum.default(x, dim)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ([0], (2, 3), (2, 4), (3, 5)),
            ([1], (2, 3), (2, 4), (3, 5)),
            (
                [
                    2,
                ],
                (2, 2, 4),
                (2, 3, 4),
                (3, 4, 5),
            ),
            ([0, 1], (2, 2, 4), (2, 3, 4), (3, 4, 5)),
        ]
    )
    def test_sum_dynamic_shape(self, dim, min_shape, opt_shape, max_shape):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.prims.sum.default(x, dim)

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
            ),
        ]
        self.run_test_with_dynamic_shape(
            Sum(),
            input_specs,
        )


if __name__ == "__main__":
    run_tests()
