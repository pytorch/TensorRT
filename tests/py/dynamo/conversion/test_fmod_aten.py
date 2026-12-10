# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase, skip_if_trt_rtx_turing

# In float32, 4.2 / 1.4 and 0.7 / 0.1 round up to whole numbers (3.0 and 7.0), one
# more than the truncated quotient, which gave fmod(4.2, 1.4) = -1.2e-07 instead of 1.4.
LHS = [4.2, -4.2, 4.2, -4.2, 0.7, -0.7, 5.0, -7.5]
RHS = [1.4, 1.4, -1.4, -1.4, 0.1, 0.1, 3.0, 2.5]


class TestFmodConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_quotient_rounds_up(self, _, op):
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return op(lhs_val, rhs_val)

        inputs = [torch.tensor(LHS), torch.tensor(RHS)]
        self.run_test(Mod(), inputs)

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Scalar),
            ("remainder", torch.ops.aten.remainder.Scalar),
        ]
    )
    def test_quotient_rounds_up_scalar(self, _, op):
        class Mod(nn.Module):
            def forward(self, lhs_val):
                return op(lhs_val, 1.4)

        # remainder(-1e-30, 1.4) is 1.4, as -1e-30 + 1.4 rounds to 1.4.
        inputs = [torch.tensor([4.2, -4.2, 2.8, -2.8, 0.7, 1.5, -1e-30])]
        self.run_test(Mod(), inputs)

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_quotient_rounds_up_int(self, _, op):
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return op(lhs_val, rhs_val)

        # 2**20 times 2048 and 2**30 times 3 overflow int32, and so does the absolute
        # value of the int32 minimum.
        inputs = [
            torch.tensor([7, -7, 7, -7, 0, 2**20, -(2**31), 2**30], dtype=torch.int32),
            torch.tensor([3, 3, -3, -3, 5, 2048, 3, 3], dtype=torch.int32),
        ]
        self.run_test(Mod(), inputs)

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_bool_by_argmax(self, _, op):
        # The engine holds the int64 argmax in int32, and the result is still int64,
        # so the product past 2**31 does not wrap.
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return op(lhs_val, rhs_val.argmax(-1)) * 2**30 * 3 // 2

        inputs = [torch.tensor([True, False]), torch.tensor([[0.0, 0.0, 1.0]] * 2)]
        self.run_test(Mod(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            ("fmod_float16", torch.ops.aten.fmod.Scalar, torch.float16, 2 * math.pi),
            ("fmod_bfloat16", torch.ops.aten.fmod.Scalar, torch.bfloat16, 0.7),
            ("remainder_float16", torch.ops.aten.remainder.Scalar, torch.float16, 0.7),
            (
                "remainder_bfloat16",
                torch.ops.aten.remainder.Scalar,
                torch.bfloat16,
                0.7,
            ),
        ]
    )
    def test_half(self, _, op, dtype, divisor):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        # PyTorch computes in float32 from the 16-bit values, so near a multiple of the
        # divisor the result is not off by the divisor.
        class Mod(nn.Module):
            def forward(self, lhs_val):
                return op(lhs_val, divisor)

        self.run_test(Mod(), [torch.linspace(-100, 100, 4001).to(dtype)])

    @parameterized.expand(
        [
            ("by_7", torch.tensor([3590.0, -3590.0, 60000.0]), 7.0),
            ("by_0.7", torch.arange(-6000.0, 6000.0) / 7, 0.7),
        ]
    )
    def test_half_tensor_divisor(self, _, lhs, divisor):
        # In float16, 60000 / 7 rounds to 8568, which gave 24 instead of 3.
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.fmod.Tensor(lhs_val, rhs_val)

        lhs = lhs.half()
        self.run_test(Mod(), [lhs, torch.full_like(lhs, divisor)], rtol=0, atol=0)

    def test_half_by_dynamic_size(self):
        class Mod(nn.Module):
            def forward(self, x):
                return torch.ops.aten.fmod.Scalar((x * 0).sum() + 60000, x.shape[0])

        # The harness runs the max shape, and 60000 % 7 is 3 in float32.
        input_specs = [
            Input(min_shape=(2,), opt_shape=(4,), max_shape=(7,), dtype=torch.half),
        ]
        self.run_test_with_dynamic_shape(
            Mod(), input_specs, rtol=0, atol=0, use_dynamo_tracer=True
        )

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Scalar),
            ("remainder", torch.ops.aten.remainder.Scalar),
        ]
    )
    def test_half_by_float_from_dynamic_size(self, _, op):
        # x.shape[0] / 7 is a number, so a 0-d float16 dividend keeps the result float16
        # and the divisor is rounded to float16 first.
        class Mod(nn.Module):
            def forward(self, x):
                return op((x * 0).sum() - 3, x.shape[0] / 7)

        # The harness runs the max shape, and 6 / 7 rounds in float16.
        input_specs = [
            Input(min_shape=(2,), opt_shape=(4,), max_shape=(6,), dtype=torch.half),
        ]
        self.run_test_with_dynamic_shape(
            Mod(), input_specs, rtol=0, atol=0, use_dynamo_tracer=True
        )

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_half_by_float32_constant(self, _, op):
        # A float32 tensor divisor with dims makes the result float32, as in PyTorch, so
        # 21 % 0.7 is 3.6e-07 and not 0.7.
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.tensor([0.7, 0.7, 7.0, 0.7]))

            def forward(self, lhs_val):
                return op(lhs_val, self.divisor)

        lhs = torch.tensor([7.0, -7.0, 3590.0, 21.0], dtype=torch.float16)
        self.run_test(Mod(), [lhs])

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_half_by_float32_value_made_in_the_engine(self, _, op):
        # Like a number, a 0-d float32 divisor keeps the result float16 and is rounded
        # to float16 first, so 2872 % 0.7 is 0.499 and not 0.600. remainder of -2872
        # adds that rounded divisor and gives 0.2012, not 0.2009.
        class Mod(nn.Module):
            def forward(self, lhs_val):
                return op(lhs_val, (lhs_val.float() * 0).sum() + 0.7)

        self.run_test(
            Mod(),
            [torch.tensor([2870.0, 2872.0, 2878.0, -2872.0], dtype=torch.float16)],
            rtol=0,
            atol=0,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_half_by_0d_float32_constant(self):
        # A 0-d float32 constant keeps the result float16 too.
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.tensor(0.7))

            def forward(self, lhs_val):
                return torch.ops.aten.fmod.Tensor(lhs_val, self.divisor)

        self.run_test(
            Mod(), [torch.tensor([2870.0, 2872.0, 2878.0], dtype=torch.float16)]
        )

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
        ]
    )
    def test_half_by_int32_tensor(self, _, op):
        # As in PyTorch, an int32 divisor is cast to float16, so 12616 % 3 is 1, not 4.
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return op(lhs_val, rhs_val)

        inputs = [
            torch.tensor([12400.0, 12616.0, 12392.0], dtype=torch.float16),
            torch.tensor([-3, 3, 3], dtype=torch.int32),
        ]
        self.run_test(Mod(), inputs)

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Scalar),
            ("remainder", torch.ops.aten.remainder.Scalar),
        ]
    )
    def test_infinite_divisor(self, _, op):
        # x / inf truncates to 0 and 0 * inf is NaN, but fmod(x, inf) is x.
        class Mod(nn.Module):
            def forward(self, lhs_val):
                return op(lhs_val, math.inf)

        self.run_test(Mod(), [torch.tensor([-4.2, 0.0, 4.2, 60000.0]).half()])

    @parameterized.expand(
        [
            ("fmod", torch.ops.aten.fmod.Scalar),
            ("remainder", torch.ops.aten.remainder.Scalar),
        ]
    )
    def test_0d_by_number(self, _, op):
        class Mod(nn.Module):
            def forward(self, lhs_val):
                return op(lhs_val, 0.7)

        self.run_test(Mod(), [torch.tensor(5.0)], rtol=0, atol=0)

    def test_remainder_of_int32_by_half_feeds_half_linear(self):
        # The result is float16, as in PyTorch, so a float16 Linear can read it.
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(2, 2).half()

            def forward(self, lhs_val, rhs_val):
                return self.lin(torch.ops.aten.remainder.Tensor(lhs_val, rhs_val))

        inputs = [
            torch.tensor([[7, 5], [3, 1]], dtype=torch.int32),
            torch.full((2, 2), 2.0, dtype=torch.float16),
        ]
        self.run_test(Mod(), inputs, rtol=1e-2, atol=1e-2, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (f"{name}_{str(dtype)[6:]}", op, dtype)
            for name, op in (
                ("fmod", torch.ops.aten.fmod.Tensor),
                ("remainder", torch.ops.aten.remainder.Tensor),
            )
            for dtype in (torch.float32, torch.float16, torch.bfloat16)
        ]
    )
    def test_sign_of_zero(self, _, op, dtype):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        # A zero result has the sign of the dividend, which the reciprocal shows.
        class Mod(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.reciprocal.default(op(lhs_val, rhs_val))

        lhs = [-0.0, 0.0, -4.0, 4.0] * 2
        rhs = [2.0] * 4 + [-2.0] * 4
        if dtype == torch.float32:
            # A quotient past 2**24, where remainder takes fmod a second time.
            lhs, rhs = lhs + [-100663296.0], rhs + [3.0]
            if op == torch.ops.aten.remainder.Tensor:
                # Not a multiple, so the result has to come back into [0, 0.1).
                lhs, rhs = lhs + [-33554432.0], rhs + [0.1]
        inputs = [torch.tensor(lhs, dtype=dtype), torch.tensor(rhs, dtype=dtype)]
        self.run_test(Mod(), inputs)


if __name__ == "__main__":
    run_tests()
