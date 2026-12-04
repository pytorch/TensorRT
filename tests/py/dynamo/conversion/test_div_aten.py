# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest.mock import patch

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestDivConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("2d", (2, 1)),
            ("3d", (2, 1, 2)),
        ]
    )
    def test_div_tensor(self, _, shape):
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.div.Tensor(lhs_val, rhs_val)

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), None),
            ("3d", (2, 1, 2), "trunc"),
            ("3d", (2, 3, 2), "floor"),
        ]
    )
    def test_div_tensor_rounding_mode(self, _, shape, rounding_mode):
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.div.Tensor_mode(
                    lhs_val, rhs_val, rounding_mode=rounding_mode
                )

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), -1),
            ("3d", (2, 1, 2), 2.0),
        ]
    )
    def test_div_tensor_scalar(self, _, shape, scalar):
        class div(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.div.Tensor(lhs_val, scalar)

        inputs = [torch.randn(shape)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("int64_int64", torch.int64, torch.int64),
            ("int32_int64", torch.int32, torch.int64),
            ("bool_int64", torch.bool, torch.int64),
        ]
    )
    def test_div_tensor_integer(self, _, lhs_dtype, rhs_dtype):
        # true division of integers gives a floating point result
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.div.Tensor(lhs_val, rhs_val)

        inputs = [
            torch.randint(-10, 10, (2, 3)).to(lhs_dtype),
            torch.randint(1, 5, (2, 3)).to(rhs_dtype),
        ]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("int64", torch.int64, 3),
            ("int32", torch.int32, -4),
            ("bool_divisor", torch.int64, True),
        ]
    )
    def test_div_tensor_integer_scalar(self, _, dtype, scalar):
        class div(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.div.Tensor(lhs_val, scalar)

        inputs = [torch.randint(-10, 10, (2, 3)).to(dtype)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1.0, None),
            ("3d", (2, 1, 2), 2.0, "trunc"),
            ("3d", (2, 3, 2), -3.0, "floor"),
        ]
    )
    def test_div_tensor_scalar_rounding_mode(self, _, shape, scalar, rounding_mode):
        class div(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.div.Tensor_mode(
                    lhs_val, scalar, rounding_mode=rounding_mode
                )

        inputs = [torch.randn(shape)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1)),
            ("3d", (2, 1, 2)),
        ]
    )
    def test_prims_div_tensor(self, _, shape):
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.prims.div.default(lhs_val, rhs_val)

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            div(),
            inputs,
        )

    @parameterized.expand([("int32", torch.int32), ("int64", torch.int64)])
    def test_prims_div_truncates_integers(self, _, dtype):
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                # Multiplying back keeps the truncation visible; a cast of the output would hide it.
                return torch.ops.prims.div.default(lhs_val, rhs_val) * rhs_val

        inputs = [
            torch.tensor([-7, 7, -9, 9, 5, -5, 13, -13], dtype=dtype),
            torch.tensor([2, 2, 4, 4, 3, 3, 5, 5], dtype=dtype),
        ]
        self.run_test(div(), inputs)

    @parameterized.expand(
        [
            ("int32", torch.tensor([2**20, -(2**20), 7, -7], dtype=torch.int32), 2048),
            (
                "int32_minimum",
                torch.tensor([-(2**31), 2**31 - 1, -7], dtype=torch.int32),
                3,
            ),
            ("float", torch.tensor([3.5e-30, -3.5e-30, 7.0, -7.0]), 1e-30),
            ("float_zero_divisor", torch.tensor([1.0, -1.0]), 0.0),
            ("int32_float_divisor", torch.tensor([7, -7, 5], dtype=torch.int32), 2.5),
            (
                "float16_int_divisor",
                torch.tensor([3590.0, -3590.0], dtype=torch.float16),
                7,
            ),
            (
                "bfloat16_int_divisor",
                torch.tensor([900.0, -900.0], dtype=torch.bfloat16),
                7,
            ),
            (
                "float16_inexact_divisor",
                torch.tensor([70.0, -70.0], dtype=torch.float16),
                0.7,
            ),
            ("bool_int_divisor", torch.tensor([True, False, True]), 2),
        ]
    )
    def test_trunc_div_keeps_sign(self, _, x, divisor):
        # The large values times the divisor overflow int32 or round to 0 in float32, and
        # the absolute value of the int32 minimum overflows. A zero divisor gives an
        # infinity with the sign of the value. A float divisor of an int32 tensor gives a
        # float32 quotient, so 2.5 does not become 2. A float16 or bfloat16 quotient is
        # not rounded up to 513 or 129 before the truncation, and the number is not
        # rounded to float16 first, so 70 / 0.7 gives 100. A bool tensor divided by 2
        # gives 0, not the mask.
        if x.dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        class div(nn.Module):
            def forward(self, x):
                return torch.ops.aten.div.Tensor_mode(x, divisor, rounding_mode="trunc")

        self.run_test(div(), [x], rtol=0, atol=0)

    @parameterized.expand(
        [
            ("int32", torch.tensor([7, -7, 5], dtype=torch.int32), 2.5),
            ("float16", torch.tensor([3590.0, -3590.0], dtype=torch.float16), 7.0),
            ("bfloat16", torch.tensor([900.0, -900.0], dtype=torch.bfloat16), 7.0),
        ]
    )
    def test_trunc_div_by_float_buffer(self, _, x, divisor):
        # The quotient is float32, so 2.5 does not become 2, and a float16 or bfloat16
        # value is not rounded to 513 or 129 before the division.
        if x.dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.full(x.shape, divisor))

            def forward(self, x):
                return torch.ops.aten.div.Tensor_mode(
                    x, self.divisor, rounding_mode="trunc"
                )

        self.run_test(div(), [x], rtol=0, atol=0)

    @parameterized.expand([("int32", torch.int32), ("float32", torch.float32)])
    def test_trunc_div_by_float64_buffer_needs_truncate_double(self, _, dtype):
        # float32 would round the divisor, so a float64 one is refused, as elsewhere,
        # and runs in float32 with truncate_double.
        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.full((3,), 2.5).double())

            def forward(self, x):
                return torch.ops.aten.div.Tensor_mode(
                    x, self.divisor, rounding_mode="trunc"
                )

        x = torch.tensor([2049.7, -7, 5], device="cuda").to(dtype)
        exported = torch.export.export(div().cuda(), (x,))
        with self.assertRaisesRegex(RuntimeError, "truncate_double"):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                exported, inputs=[x], min_block_size=1
            )
        compiled = torch_tensorrt.dynamo.compile(
            exported, arg_inputs=[x], min_block_size=1, truncate_double=True
        )
        torch.testing.assert_close(compiled(x), div().cuda()(x), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("by_number", 1),
            ("by_0d_int64", torch.tensor(1)),
            ("by_int32_tensor", torch.ones(2, dtype=torch.int32)),
        ]
    )
    def test_trunc_div_of_bool_is_promoted(self, _, divisor):
        # In PyTorch the quotient is int64 next to a number or an int64 tensor, so the
        # product past 2**31 does not wrap before the division, and int32 next to an
        # int32 tensor, where it wraps.
        class div(nn.Module):
            def forward(self, x):
                quotient = torch.ops.aten.div.Tensor_mode(
                    x, divisor, rounding_mode="trunc"
                )
                return quotient * 2**30 * 3 // 2

        self.run_test(div(), [torch.tensor([True, False])], rtol=0, atol=0)

    @parameterized.expand([("made_in_forward", False), ("engine_input", True)])
    def test_trunc_div_half_by_cpu_scalar_tensor(self, _, is_input):
        # A 0-d tensor made in forward stays on the CPU, and PyTorch divides by it as
        # by a number, in float32, so 3590 / 7 gives 512 and not 513. Such a tensor can
        # also be an engine input.
        class div(nn.Module):
            def forward(self, x, divisor):
                return torch.ops.aten.div.Tensor_mode(x, divisor, rounding_mode="trunc")

        class div_by_constant(nn.Module):
            def forward(self, x):
                return div()(x, torch.tensor(7.0))

        model = (div() if is_input else div_by_constant()).eval().cuda()
        x = torch.tensor([3590.0, -3590.0], dtype=torch.float16, device="cuda")
        inputs = (x, torch.tensor(7.0)) if is_input else (x,)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs),
            arg_inputs=list(inputs),
            min_block_size=1,
            require_full_compilation=True,
        )
        torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=0, atol=0)

    @parameterized.expand(
        [
            (
                "trunc",
                lambda x, d: torch.ops.aten.div.Tensor_mode(
                    x, d, rounding_mode="trunc"
                ),
            ),
            ("fmod", torch.ops.aten.fmod.Tensor),
            ("remainder", torch.ops.aten.remainder.Tensor),
            ("floor_before_tensorrt_10_14", torch.ops.aten.floor_divide.default),
        ]
    )
    def test_int32_by_0d_int64_tensor_wraps_the_divisor(self, _, op):
        # A 0-d int64 tensor does not widen an int32 one, so PyTorch divides by 3.
        class div(nn.Module):
            def forward(self, x):
                return op(x, torch.tensor(2**32 + 3))

        inputs = [torch.tensor([7, -7], dtype=torch.int32)]
        # The patch takes floor_divide's path for TensorRT before 10.14. The other ops
        # do not read it.
        with patch(
            "torch_tensorrt.dynamo.conversion.impl.elementwise.ops."
            "is_tensorrt_version_supported",
            return_value=False,
        ):
            self.run_test(div(), inputs, rtol=0, atol=0)

    def test_trunc_div_of_bool_by_argmax(self):
        # The engine holds the int64 argmax in int32, and the quotient is still int64,
        # so the product past 2**31 does not wrap before the division.
        class div(nn.Module):
            def forward(self, x, y):
                quotient = torch.ops.aten.div.Tensor_mode(
                    x, y.argmax(-1), rounding_mode="trunc"
                )
                return quotient * 2**30 * 3 // 2

        inputs = [torch.tensor([True, False]), torch.tensor([[0.0, 1.0], [0.0, 1.0]])]
        self.run_test(div(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    def test_trunc_div_of_bool_buffer_by_argmax(self):
        # A bool constant is divided as an integer too, so the quotient is int64 like
        # the argmax, and the product past 2**31 does not wrap.
        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("mask", torch.tensor([True, False]))

            def forward(self, y):
                quotient = torch.ops.aten.div.Tensor_mode(
                    self.mask, y.argmax(-1), rounding_mode="trunc"
                )
                return quotient * 2**30 * 3 // 2

        inputs = [torch.tensor([[0.0, 1.0], [0.0, 1.0]])]
        self.run_test(div(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    def test_trunc_div_by_int64_buffer(self):
        # The quotient of an int32 tensor by an int64 buffer is int64, so times 9 it
        # does not wrap at 2**31.
        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.tensor([1, -1]))

            def forward(self, x):
                quotient = torch.ops.aten.div.Tensor_mode(
                    x, self.divisor, rounding_mode="trunc"
                )
                return quotient * 9

        inputs = [torch.full((2,), 2**30, dtype=torch.int32)]
        self.run_test(div(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            ("float16", torch.float16, [3590.0, -3590.0]),
            ("bfloat16", torch.bfloat16, [900.0, -900.0]),
        ]
    )
    def test_trunc_div_half_by_tensor(self, _, dtype, values):
        # Unlike a number, a 16-bit tensor divisor gives a quotient rounded to the dtype
        # before the truncation, so 3590 / 7 gives 513 and 900 / 7 gives 129.
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        class div(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.div.Tensor_mode(x, y, rounding_mode="trunc")

        x = torch.tensor(values, dtype=dtype)
        self.run_test(div(), [x, torch.full_like(x, 7)], rtol=0, atol=0)

    def test_trunc_div_keeps_sign_of_zero(self):
        # -1e-30 / 1e30 rounds to -0.0, -0.0 / 1e30 is -0.0, and the reciprocal shows the
        # sign of the zero.
        class div(nn.Module):
            def forward(self, x):
                quotient = torch.ops.aten.div.Tensor_mode(
                    x, 1e30, rounding_mode="trunc"
                )
                return torch.ops.aten.reciprocal.default(quotient)

        self.run_test(
            div(), [torch.tensor([-1e-30, 1e-30, -0.5, -0.0])], rtol=0, atol=0
        )

    def test_trunc_div_half_by_dynamic_size(self):
        class div(nn.Module):
            def forward(self, x):
                return torch.ops.aten.div.Tensor_mode(
                    x * 0 + 3590, x.shape[0], rounding_mode="trunc"
                )

        # The harness runs the max shape, and PyTorch divides by the size 7 in float32,
        # so 3590 / 7 gives 512 and not 513.
        input_specs = [
            Input(min_shape=(2,), opt_shape=(4,), max_shape=(7,), dtype=torch.half),
        ]
        self.run_test_with_dynamic_shape(
            div(), input_specs, rtol=0, atol=0, use_dynamo_tracer=True
        )

    def test_trunc_div_half_buffer_by_dynamic_size(self):
        # As with a computed value, PyTorch divides the float16 buffer by the size 7 in
        # float32, so 3590 / 7 gives 512 and not 513.
        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("dividend", torch.full((2,), 3590.0).half())

            def forward(self, x):
                quotient = torch.ops.aten.div.Tensor_mode(
                    self.dividend, x.shape[0], rounding_mode="trunc"
                )
                return quotient + x[:2] * 0

        input_specs = [
            Input(min_shape=(2,), opt_shape=(4,), max_shape=(7,), dtype=torch.half),
        ]
        self.run_test_with_dynamic_shape(
            div(), input_specs, rtol=0, atol=0, use_dynamo_tracer=True
        )

    def test_div_odd_dynamic_size_gives_float(self):
        class div(nn.Module):
            def forward(self, x):
                return x * (x.shape[0] / 2)

        # The harness runs the max shape, so 15 / 2 has to give 7.5 and not 7.
        input_specs = [
            Input(min_shape=(2, 3), opt_shape=(8, 3), max_shape=(15, 3)),
        ]
        self.run_test_with_dynamic_shape(div(), input_specs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            ("slice", lambda x: x[: x.shape[0] - x.shape[0] % 4]),
            ("new_ones", lambda x: x.new_ones(x.shape[0] % 4 + 1)),
        ]
    )
    def test_dynamic_size_modulo_a_number_in_a_shape(self, _, compute):
        # A size modulo a number keeps the shape of a size, so a shape can use it.
        class mod(nn.Module):
            def forward(self, x):
                return compute(x)

        x = torch.randn(10, 3, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(
                mod(), (x,), dynamic_shapes=({0: torch.export.Dim.DYNAMIC},)
            ),
            arg_inputs=[Input(min_shape=(2, 3), opt_shape=(10, 3), max_shape=(13, 3))],
            min_block_size=1,
            require_full_compilation=True,
        )
        for n in (10, 7, 13):
            x = torch.randn(n, 3, device="cuda")
            torch.testing.assert_close(compiled(x), mod()(x), rtol=0, atol=0)

    def test_div_dynamic_size_keeps_half(self):
        class div(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 4).half()

            def forward(self, x):
                return self.lin(x * (x.shape[0] / 2))

        # A float32 scale would widen x, and the half Linear would then fail to build.
        input_specs = [
            Input(
                min_shape=(2, 8), opt_shape=(8, 8), max_shape=(15, 8), dtype=torch.half
            ),
        ]
        self.run_test_with_dynamic_shape(
            div(), input_specs, rtol=1e-2, atol=1e-2, use_dynamo_tracer=True
        )

    def test_div_dynamic_size_above_half_range(self):
        class div(nn.Module):
            def forward(self, x):
                return (x * 1e-4) * (x.shape[0] / 3)

        # At the max size the quotient is 100000, which float16 cannot hold.
        input_specs = [
            Input(
                min_shape=(2, 6),
                opt_shape=(1000, 6),
                max_shape=(300000, 6),
                dtype=torch.half,
            ),
        ]
        self.run_test_with_dynamic_shape(
            div(), input_specs, rtol=1e-2, atol=1e-2, use_dynamo_tracer=True
        )

    def test_div_dynamic_size_above_half_range_in_cond(self):
        class div(nn.Module):
            def forward(self, x):
                return torch.cond(
                    x.abs().amax() >= 0,
                    lambda v: (v * 1e-4) * (v.shape[0] / 3),
                    lambda v: v * 2,
                    (x,),
                )

        # A branch is converted by its own interpreter, which has to track the quotient too.
        # The run stays at the export size, which sets the engine's opt shape: TensorRT 11.4's
        # conditional can leave the rows past the opt shape unwritten.
        x = torch.rand(300000, 6, dtype=torch.half, device="cuda")
        n = torch.export.Dim("n", min=2, max=300000)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(div(), (x,), dynamic_shapes=({0: n},)),
            arg_inputs=[
                Input(
                    min_shape=(2, 6),
                    opt_shape=(300000, 6),
                    max_shape=(300000, 6),
                    dtype=torch.half,
                )
            ],
            min_block_size=1,
            pass_through_build_failures=True,
        )
        torch.testing.assert_close(compiled(x), div()(x), rtol=1e-2, atol=1e-2)

    @parameterized.expand(
        [
            ("sum", lambda n, m: n / 3 + m / 3),
            ("product", lambda n, m: (n / 4) * (m / 6)),
            ("negation", lambda n, m: -(n / 3)),
        ]
    )
    def test_div_dynamic_size_derived_value_above_half_range(self, _, scale):
        class div(nn.Module):
            def forward(self, x, y):
                return (x * 1e-4) * scale(x.shape[0], y.shape[0])

        # At the max sizes each scale is above 65504, which float16 cannot hold.
        input_specs = [
            Input(
                min_shape=(2, 6),
                opt_shape=(1000, 6),
                max_shape=(300000, 6),
                dtype=torch.half,
            ),
            Input(min_shape=(2,), opt_shape=(3,), max_shape=(6,), dtype=torch.half),
        ]
        self.run_test_with_dynamic_shape(
            div(),
            input_specs,
            rtol=1e-2,
            atol=1e-2,
            use_dynamo_tracer=True,
            torch_export_dynamic_shapes={
                "x": {0: torch.export.Dim("n", min=2, max=300000)},
                "y": {0: torch.export.Dim("m", min=2, max=6)},
            },
        )

    def test_compare_half_with_dynamic_size_quotient(self):
        class div(nn.Module):
            def forward(self, x):
                return (x * 0 + 3000) == (x.shape[0] / 3)

        # At the max size the quotient is 2999.67, which float16 rounds to 3000.
        input_specs = [
            Input(
                min_shape=(2, 6),
                opt_shape=(1000, 6),
                max_shape=(8999, 6),
                dtype=torch.half,
            ),
        ]
        self.run_test_with_dynamic_shape(div(), input_specs, use_dynamo_tracer=True)

    def test_truediv_of_tensor_keeps_rank(self):
        class div(nn.Module):
            def forward(self, x):
                return torch.ops.aten.cat.default([x / 2, x])

        # symbolic_trace records x / 2 as operator.truediv on a tensor, not on sizes.
        self.run_test(div(), [torch.randn(1)], use_dynamo_tracer=False)

    def test_prims_div_truncates_signed_integers(self):
        # Doubling keeps a float quotient from being truncated back at the output.
        class div(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.prims.div.default(lhs_val, rhs_val) * 2

        # Large values catch a sign taken from a product that overflows.
        lhs_val = torch.randint(-50, 50, (2, 8), dtype=torch.int32)
        lhs_val[0, :2] = torch.tensor([3000000, -3000000])
        rhs_val = torch.tensor([1, -2, 3, -4, 5, -6, 7, -8], dtype=torch.int32)
        rhs_val = rhs_val.repeat(2, 1)
        rhs_val[0, :2] = 1000
        self.run_test(div(), [lhs_val, rhs_val])

    def test_div_of_integers_is_float(self):
        # Reciprocal lowers to 1 / x, so it is a true division too. 2**32 has no int32 constant.
        class IntDiv(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return (
                    lhs_val / rhs_val,
                    lhs_val / 255,
                    lhs_val / 2**32,
                    torch.reciprocal(rhs_val),
                )

        inputs = [
            torch.randint(0, 256, (2, 3), dtype=torch.int32),
            torch.randint(1, 256, (2, 3), dtype=torch.int32),
        ]
        self.run_test(IntDiv(), inputs, use_dynamo_tracer=True, enable_passes=True)

    def test_div_and_pow_of_integers_by_a_half_constant_stay_half(self):
        # The Linear needs both inputs in one type, so a float32 result does not build.
        class HalfScale(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.tensor(4.0, dtype=torch.half))
                self.register_buffer("root", torch.tensor(0.5, dtype=torch.half))
                self.lin = nn.Linear(8, 4).half()

            def forward(self, x):
                return self.lin(x / self.scale + x**self.root)

        inputs = [torch.randint(0, 256, (2, 8), dtype=torch.int32)]
        self.run_test(HalfScale(), inputs, use_dynamo_tracer=True, enable_passes=True)

    @parameterized.expand(
        [
            (
                "trunc_div",
                lambda x: torch.ops.aten.div.Tensor_mode(x, 2.0, rounding_mode="trunc"),
            ),
            (
                "scalar_dividend",
                lambda x: torch.ops.aten.div.Tensor_mode(7.0, x, rounding_mode="trunc"),
            ),
        ]
    )
    def test_trunc_division_of_0d_tensor_and_scalar_stays_0d(self, _, compute):
        class Div(nn.Module):
            def forward(self, x):
                return compute(torch.ops.aten.select.int(x, 0, 0))

        self.run_test(
            Div(),
            [torch.randn(4) * 10],
        )

    @parameterized.expand(
        [
            ("true_div", lambda v, n: v / n, torch.int32),
            (
                "trunc_div",
                lambda v, n: torch.div(v, n, rounding_mode="trunc"),
                torch.int32,
            ),
            (
                "trunc_div_float",
                lambda v, n: torch.div(v, n, rounding_mode="trunc"),
                torch.float32,
            ),
            (
                "trunc_div_of_size",
                lambda v, n: torch.div(n, v, rounding_mode="trunc"),
                torch.int32,
            ),
            ("remainder", lambda v, n: v % n, torch.int32),
            ("add_alpha", lambda v, n: torch.add(v, n, alpha=2), torch.int32),
            ("sub_alpha", lambda v, n: torch.sub(v, n, alpha=2), torch.int32),
        ]
    )
    def test_0d_tensor_with_dynamic_size_stays_0d(self, _, compute, dtype):
        """These ops build layers from a size read from a dynamic shape before their
        elementwise layer. The result is still 0-dim, as with a Python number, so the
        two can be stacked."""

        class Div(nn.Module):
            def forward(self, a):
                return torch.stack([compute(a[0, 0], a.shape[0]), compute(a[0, 1], 3)])

        a = torch.randint(1, 50, (4, 3), device="cuda").to(dtype)
        batch = torch.export.Dim("batch", min=2, max=16)
        program = torch.export.export(Div(), (a,), dynamic_shapes=({0: batch},))
        compiled = torch_tensorrt.dynamo.compile(
            program,
            arg_inputs=[
                Input(
                    min_shape=(2, 3),
                    opt_shape=(4, 3),
                    max_shape=(16, 3),
                    dtype=dtype,
                )
            ],
            min_block_size=1,
            pass_through_build_failures=True,
        )
        for n in (2, 4, 7):
            x = torch.randint(1, 50, (n, 3), device="cuda").to(dtype)
            torch.testing.assert_close(compiled(x), Div()(x))


if __name__ == "__main__":
    run_tests()
