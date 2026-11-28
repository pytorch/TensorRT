# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestWhereConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("2d_condition_xshape_yshape", (2, 2), (2, 2)),
            ("2d_broadcast_condition_xshape_yshape", (2, 2), (2, 1)),
            ("3d_condition_xshape_yshape", (2, 2, 1), (2, 2, 1)),
            ("2d_3d_condition_xshape_yshape", (2, 2), (1, 2, 2)),
            ("3d_2d_condition_xshape_yshape", (1, 2, 2), (2, 2)),
        ]
    )
    def test_(self, _, x_size, y_size):
        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten.where.self(condition, x, y)

        inputX = torch.randn(*x_size)
        inputOther = torch.randn(*y_size)
        condition = inputX < 0
        self.run_test(
            Where(),
            (condition, inputX, inputOther),
        )

    def test_0D_input(self):
        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten.where.self(condition, x, y)

        inputX = torch.randn((5, 6, 7, 1, 3))
        inputOther = torch.tensor(8.0, dtype=torch.float)
        condition = inputX < 0
        self.run_test(
            Where(),
            (condition, inputX, inputOther),
        )

    def test_const_input(self):
        class Where(nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.inputY = torch.randn((5, 6, 7))
                self.inputX = torch.randn((5, 6, 7))

            def forward(self, condition):
                return torch.ops.aten.where.self(condition, self.inputX, self.inputY)

        input1 = torch.randn((5, 6, 7))
        condition = input1 < 0
        self.run_test(
            Where(),
            (condition,),
        )

    def test_const_input_with_broadcast(self):
        class Where(nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.inputY = torch.randn((1,))
                self.inputX = torch.randn((1,))

            def forward(self, condition):
                return torch.ops.aten.where.self(condition, self.inputX, self.inputY)

        input1 = torch.randn((5, 6, 7))
        condition = input1 < 0
        self.run_test(
            Where(),
            (condition,),
        )

    # min/opt/max shape for condition/x/y input
    @parameterized.expand(
        [
            (
                "3d_condition_3d_xshape_3d_yshape",
                (1, 1, 1),
                (1, 2, 3),
                (3, 3, 3),
                (1, 1, 1),
                (1, 2, 3),
                (3, 3, 3),
                (1, 1, 1),
                (1, 2, 3),
                (3, 3, 3),
            ),
            (
                "1d_condition_3d_xshape_2d_yshape",
                (1,),
                (2,),
                (4,),
                (1, 1, 1),
                (3, 2, 2),
                (3, 2, 4),
                (1, 1),
                (2, 2),
                (2, 4),
            ),
            (
                "2d_condition_3d_xshape_2d_yshape",
                (4, 1),
                (4, 2),
                (5, 4),
                (1, 1, 1),
                (3, 1, 2),
                (3, 1, 4),
                (1, 1),
                (1, 2),
                (1, 4),
            ),
        ]
    )
    def test_with_dynamic_shape(self, *args):
        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten.where.self(condition, x, y)

        input_specs = [
            Input(
                min_shape=args[1],
                opt_shape=args[2],
                max_shape=args[3],
                dtype=torch.bool,
            ),
            Input(
                min_shape=args[4],
                opt_shape=args[5],
                max_shape=args[6],
                dtype=torch.float32,
            ),
            Input(
                min_shape=args[7],
                opt_shape=args[8],
                max_shape=args[9],
                dtype=torch.float32,
            ),
        ]
        self.run_test_with_dynamic_shape(Where(), input_specs)

    @parameterized.expand(
        [
            (torch.bfloat16, torch.bfloat16),
            (torch.float16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
            (torch.bfloat16, torch.int32),
        ]
    )
    def test_bf16_promotion(self, x_dtype, y_dtype):
        skip_if_trt_rtx_turing(self, "bfloat16")

        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten.where.self(condition, x, y)

        # Fractional values: int32 truncation would turn these into integers.
        x = torch.tensor([[0.5, 1.5, -2.25, 3.75]], dtype=x_dtype)
        if y_dtype == torch.int32:
            y = torch.tensor([[0, 1, -2, 3]], dtype=y_dtype)
        else:
            y = torch.tensor([[0.25, -1.5, 2.75, -0.5]], dtype=y_dtype)
        condition = torch.tensor([[True, False, True, False]])
        self.run_test(Where(), (condition, x, y))

    @parameterized.expand([("0d_second", False), ("0d_first", True)])
    def test_0d_int64_next_to_argmax(self, _, swap):
        # An argmax is int64 in PyTorch, though the engine holds it in int32, so the 0-dim
        # int64 value keeps its high bits.
        class Where(nn.Module):
            def forward(self, condition, x, y):
                if swap:
                    return torch.ops.aten.where.self(condition, y, x.argmax(-1))
                return torch.ops.aten.where.self(condition, x.argmax(-1), y)

        condition = torch.tensor([True, False, True, False])
        x = torch.tensor([[0.0, 3.0], [2.0, 1.0], [1.0, 5.0], [9.0, 0.0]])
        y = torch.tensor(2**63 - 1)
        self.run_test(
            Where(), (condition, x, y), rtol=0, atol=0, use_dynamo_tracer=True
        )

    @parameterized.expand([("int64", torch.int64), ("int32", torch.int32)])
    def test_int64_promotion(self, _, y_dtype):
        # The int64 values are past the int32 range.
        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten.where.self(condition, x, y)

        condition = torch.tensor([True, False, True])
        x = torch.tensor([2**32, 5, -(2**33)])
        y = torch.tensor([1, -7, 3], dtype=y_dtype)
        self.run_test(Where(), (condition, x, y), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("0d_second", False, True),
            ("0d_first", True, True),
            ("0d_second_shape_propagation", False, False),
            ("0d_first_shape_propagation", True, False),
        ]
    )
    def test_0d_int64_does_not_widen_int32(self, _, swap, exported):
        # The result is int32, so 2**32 + 1 becomes 1.
        class Where(nn.Module):
            def forward(self, condition, x, y):
                return torch.ops.aten._to_copy.default(
                    torch.ops.aten.where.self(condition, x, y), dtype=torch.float32
                )

        condition = torch.tensor([True, False])
        x = torch.tensor([3, 7], dtype=torch.int32)
        y = torch.tensor(2**32 + 1)
        if swap:
            x, y = y, x
        # The converter reads the result dtype from the exported graph or from shape
        # propagation.
        self.run_test(
            Where(),
            (condition, x, y),
            rtol=0,
            atol=0,
            use_dynamo_tracer=exported,
            propagate_shapes=not exported,
        )


class TestWhereBoolDtypePreservation(DispatchTestCase):
    def test_where_bool_bool_output_is_bool_not_int32(self):
        class Where(nn.Module):
            def forward(self, cond, a, b):
                return torch.ops.aten.where.self(cond, a, b)

        cond = torch.tensor([True, False, True, False])
        a = torch.tensor([True, True, False, False])
        b = torch.tensor([False, False, True, True])
        self.run_test(Where(), [cond, a, b])


if __name__ == "__main__":
    run_tests()
