# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase


class TestFloorDivConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("2d", (2, 1)),
            ("3d", (2, 1, 2)),
        ]
    )
    def test_floor_div_default(self, _, shape):
        class floor_div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.floor_divide.default(lhs_val, rhs_val)

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            floor_div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1),
            ("3d", (2, 1, 2), 2.0),
        ]
    )
    def test_floor_div_tensor_scalar(self, _, shape, scalar):
        class floor_div(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.floor_divide.default(
                    lhs_val, torch.tensor(scalar)
                )

        inputs = [torch.randn(shape)]
        self.run_test(
            floor_div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1),
            ("3d", (2, 1, 2), 2.0),
        ]
    )
    def test_floor_div_scalar(self, _, shape, scalar):
        class floor_div(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.floor_divide.default(lhs_val, scalar)

        inputs = [torch.randn(shape)]
        self.run_test(
            floor_div(),
            inputs,
        )

    @parameterized.expand(
        [
            (
                "2d_dim_dtype_half",
                (1, 1),
                (2, 2),
                (4, 4),
                torch.half,
                torch.half,
            ),
            (
                "3d_dim_dtype_float",
                (1, 1, 1),
                (1, 2, 3),
                (3, 3, 3),
                torch.float,
                torch.float,
            ),
        ]
    )
    def test_floor_div_dynamic_shape(
        self, _, min_shape, opt_shape, max_shape, type, output_type
    ):
        class floor_div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.floor_divide.default(lhs_val, rhs_val)

        class floor_div_operator(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return lhs_val // rhs_val

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]
        self.run_test_with_dynamic_shape(
            floor_div(), input_specs, output_dtypes=[output_type]
        )
        self.run_test_with_dynamic_shape(
            floor_div_operator(), input_specs, output_dtypes=[output_type]
        )

    def test_floor_div_of_bool_by_argmax(self):
        # The engine holds the int64 argmax in int32, and the quotient is still int64,
        # so the product past 2**31 does not wrap.
        class FloorDiv(nn.Module):
            def forward(self, x, y):
                quotient = torch.ops.aten.floor_divide.default(x, y.argmax(-1))
                return quotient * 2**30 * 3 // 2

        inputs = [torch.tensor([True, False]), torch.tensor([[0.0, 1.0], [0.0, 1.0]])]
        self.run_test(FloorDiv(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)


if __name__ == "__main__":
    run_tests()
