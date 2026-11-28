# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
from unittest.mock import patch

import tensorrt as trt
import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo.conversion.impl.elementwise import ops

from .harness import DispatchTestCase


@contextlib.contextmanager
def _layers_built():
    # The elementwise layers floor_divide builds, in order.
    layers = []
    original = ops.convert_binary_elementwise

    def record(ctx, target, source_ir, name, op_type, *args, **kwargs):
        layers.append(op_type)
        return original(ctx, target, source_ir, name, op_type, *args, **kwargs)

    with patch.object(ops, "convert_binary_elementwise", record):
        yield layers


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

    @parameterized.expand(
        [
            ("int32", torch.int32, False),
            ("int64", torch.int64, False),
            ("int32_by_number", torch.int32, True),
        ]
    )
    def test_floor_div_integers_before_tensorrt_10_14(self, _, dtype, by_number):
        # Before TensorRT 10.14 FLOOR_DIV is wrong past 2**24, so the converter divides
        # with DIV and corrects the quotient. The patch takes that path here.
        values = [7, -7, 0, -257, 2**24 + 1, -(2**24 + 300), 2**30 + 300, -(2**31)]
        if dtype == torch.int64:
            values += [2**40 + 300, -(2**40 + 300)]
        x = torch.tensor(values, dtype=dtype).unsqueeze(-1)

        class FloorDiv(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.floor_divide.default(x, y)

        class FloorDivByNumber(nn.Module):
            def forward(self, x):
                return x // 7, x // -256

        if by_number:
            module, inputs = FloorDivByNumber(), [x]
        else:
            divisors = torch.tensor([[7, -7, 256, -256]], dtype=dtype)
            module, inputs = FloorDiv(), [x, divisors]
        with (
            patch(
                "torch_tensorrt.dynamo.conversion.impl.elementwise.ops."
                "is_tensorrt_version_supported",
                return_value=False,
            ),
            _layers_built() as layers,
        ):
            self.run_test(module, inputs, rtol=0, atol=0)
        # From TensorRT 10.14 FLOOR_DIV is exact too, so the values alone cannot tell
        # the two paths apart.
        self.assertIn(trt.ElementWiseOperation.DIV, layers)
        self.assertNotIn(trt.ElementWiseOperation.FLOOR_DIV, layers)

    def test_floor_div_integers_from_tensorrt_10_14(self):
        if not is_tensorrt_version_supported("10.14"):
            self.skipTest("FLOOR_DIV is exact from TensorRT 10.14")

        class FloorDiv(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.floor_divide.default(x, y)

        x = torch.tensor([[2**24 + 1], [-(2**24 + 300)]], dtype=torch.int32)
        y = torch.tensor([[7, -7]], dtype=torch.int32)
        with _layers_built() as layers:
            self.run_test(FloorDiv(), [x, y], rtol=0, atol=0)
        self.assertIn(trt.ElementWiseOperation.FLOOR_DIV, layers)
        self.assertNotIn(trt.ElementWiseOperation.DIV, layers)

    @parameterized.expand([("native", True), ("before_tensorrt_10_14", False)])
    def test_floor_div_of_bool_by_argmax(self, _, native):
        # The engine holds the int64 argmax in int32, and the quotient is still int64,
        # so the product past 2**31 does not wrap.
        class FloorDiv(nn.Module):
            def forward(self, x, y):
                quotient = torch.ops.aten.floor_divide.default(x, y.argmax(-1))
                return quotient * 2**30 * 3 // 2

        inputs = [torch.tensor([True, False]), torch.tensor([[0.0, 1.0], [0.0, 1.0]])]
        with patch(
            "torch_tensorrt.dynamo.conversion.impl.elementwise.ops."
            "is_tensorrt_version_supported",
            return_value=native,
        ):
            self.run_test(FloorDiv(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    def test_floor_div_of_0d_tensor_by_dynamic_size_before_tensorrt_10_14(self):
        # The size comes as a tensor of shape (1,). Next to a 0-d tensor the quotient is
        # still 0-d, as with a Python number, so the two can be stacked.
        class FloorDiv(nn.Module):
            def forward(self, a):
                return torch.stack([a[0, 0] // a.shape[0], a[0, 1] // 3])

        a = torch.randint(1, 50, (4, 3), dtype=torch.int32)
        batch = torch.export.Dim("batch", min=2, max=16)
        program = torch.export.export(FloorDiv(), (a,), dynamic_shapes=({0: batch},))
        with patch(
            "torch_tensorrt.dynamo.conversion.impl.elementwise.ops."
            "is_tensorrt_version_supported",
            return_value=False,
        ):
            compiled = torch_tensorrt.dynamo.compile(
                program,
                arg_inputs=[
                    Input(
                        min_shape=(2, 3),
                        opt_shape=(4, 3),
                        max_shape=(16, 3),
                        dtype=torch.int32,
                    )
                ],
                min_block_size=1,
                pass_through_build_failures=True,
            )
        for n in (2, 7):
            x = torch.randint(1, 50, (n, 3), dtype=torch.int32)
            torch.testing.assert_close(compiled(x.cuda()).cpu(), FloorDiv()(x))


if __name__ == "__main__":
    run_tests()
