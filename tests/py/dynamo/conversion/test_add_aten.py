# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import tempfile

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase


def _to(value, dtype):
    return torch.ops.aten._to_copy.default(value, dtype=dtype)


class TestAddConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("2d", (2, 1)),
            ("3d", (2, 1, 2)),
        ]
    )
    def test_add_tensor(self, _, shape):
        class add(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.add.Tensor(lhs_val, rhs_val)

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            add(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1),
            ("3d", (2, 1, 2), 2.0),
        ]
    )
    def test_add_tensor_alpha(self, _, shape, alpha):
        class add(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.ops.aten.add.Tensor(lhs_val, rhs_val, alpha=alpha)

        inputs = [torch.randn(shape), torch.randn(shape)]
        self.run_test(
            add(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1.0),
            ("3d", (2, 1, 2), 2),
        ]
    )
    def test_add_scalar(self, _, shape, scalar):
        class add(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.add.Tensor(lhs_val, scalar)

        inputs = [torch.randn(shape)]
        self.run_test(
            add(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2d", (2, 1), 1.0, 1.0),
            ("3d", (2, 1, 2), 2, 2),
        ]
    )
    def test_add_scalar_alpha(self, _, shape, scalar, alpha):
        class add(nn.Module):
            def forward(self, lhs_val):
                return torch.ops.aten.add.Tensor(lhs_val, scalar, alpha=alpha)

        inputs = [torch.randn(shape)]
        self.run_test(
            add(),
            inputs,
        )

    @parameterized.expand(
        [
            ("sum", lambda x, y, z: torch.ops.aten.sum.default(x + y)),
            ("to_float32", lambda x, y, z: _to(x + y, torch.float32)),
            ("to_float64", lambda x, y, z: _to(x + y, torch.float64)),
            ("mul_then_add", lambda x, y, z: _to(x * y + z, torch.float32)),
            (
                "maximum_then_add",
                lambda x, y, z: _to(torch.maximum(x, y) + z, torch.float32),
            ),
            (
                "minimum_then_add",
                lambda x, y, z: _to(torch.minimum(x + y, z) + x, torch.float32),
            ),
            ("sum_of_products", lambda x, y, z: (x * y + x * z).sum()),
        ]
    )
    def test_add_bool_stays_bool(self, case, expression):
        # PyTorch keeps True + True, True * True and the maximum or minimum of two bools
        # as True, which the next op reads as 1, not 2. With truncate_double a float64
        # result is float32.
        class Add(nn.Module):
            def forward(self, x, y, z):
                return expression(x, y, z)

        inputs = [
            torch.tensor([True, True, False, True]),
            torch.tensor([True, False, False, True]),
            torch.tensor([True, True, False, False]),
        ]
        self.run_test(Add(), inputs, rtol=0, atol=0, check_dtype=case != "to_float64")

    @parameterized.expand(
        [
            ("exp", torch.exp),
            ("log", torch.log),
            ("sqrt", torch.sqrt),
            ("rsqrt", torch.rsqrt),
            ("erf", torch.erf),
            ("sigmoid", torch.sigmoid),
            ("tanh", torch.tanh),
            ("sin", torch.sin),
            ("asin", torch.asin),
            ("isinf", torch.isinf),
            ("abs", torch.abs),
            ("sign", torch.sign),
            ("amax", lambda v: torch.amax(v, 0)),
            ("amin", lambda v: torch.amin(v, 0)),
            ("max_dim", lambda v: v.max(0).values),
            ("min", lambda v: v.min()),
            ("sort", lambda v: torch.sort(v, descending=True).values),
            ("reciprocal", torch.reciprocal),
            ("cos", torch.cos),
            ("tan", torch.tan),
            ("sinh", torch.sinh),
            ("cosh", torch.cosh),
            ("acos", torch.acos),
            ("atan", torch.atan),
            ("asinh", torch.asinh),
            ("acosh", torch.acosh),
            ("atanh", torch.atanh),
        ]
    )
    def test_op_reads_bool_result(self, _, read):
        # TensorRT rejects bool in these ops, so each casts a bool input first. The bool
        # sum holds True + True as 1, where an int32 sum gives 2, which the float shows.
        class Read(nn.Module):
            def forward(self, x, y):
                return _to(read(x + y), torch.float32)

        inputs = [
            torch.tensor([[True, True], [False, False]]),
            torch.tensor([[True, False], [True, False]]),
        ]
        self.run_test(Read(), inputs)

    @parameterized.expand(
        [
            ("add", torch.ops.aten.add.Tensor),
            ("mul", torch.ops.aten.mul.Tensor),
            ("floor_divide", torch.ops.aten.floor_divide.default),
        ]
    )
    def test_empty_broadcast(self, _, op):
        # A size of 0 broadcasts against 1 to 0, as in PyTorch.
        class Op(nn.Module):
            def forward(self, x, y):
                return op(x, y)

        inputs = [torch.ones(2, 0, 3), torch.ones(1, 3)]
        self.run_test(Op(), inputs)

    def test_add_alpha_names_its_layers_apart(self):
        class add(nn.Module):
            def forward(self, lhs_val, rhs_val):
                return torch.add(lhs_val, rhs_val, alpha=3)

        inputs = (torch.randn(2, 3).cuda(), torch.randn(2, 3).cuda())
        # A timing cache of its own: TensorRT logs an error when it reads the shared
        # default one while another test process writes it.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache_dir:
            with self.assertNoLogs(
                "torch_tensorrt [TensorRT Conversion Context]", level="ERROR"
            ):
                torch_tensorrt.dynamo.compile(
                    torch.export.export(add().cuda().eval(), inputs),
                    arg_inputs=inputs,
                    min_block_size=1,
                    timing_cache_path=os.path.join(cache_dir, "timing_cache.bin"),
                )

    def test_add_int8_buffer(self):
        # TensorRT reads an INT8 constant as quantized data, so a plain int8 weight
        # must not become one.
        class add(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "offsets", torch.arange(-128, 128, dtype=torch.int8).reshape(16, 16)
                )

            def forward(self, x):
                return torch.ops.aten.add.Tensor(self.offsets, x)

        inputs = [torch.randn(16, 16)]
        self.run_test(
            add(),
            inputs,
            rtol=0,
            atol=0,
        )

    def test_add_int8_buffer_computes_in_int32(self):
        # Casting the widened constant back to int8 inside the network sent the TensorRT
        # builder into a very long search on a large model, so the sum stays int32 and an
        # int8 sum that overflows does not wrap around as in PyTorch.
        class add(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "offsets", torch.tensor([100, -100, 120, 5], dtype=torch.int8)
                )

            def forward(self, x):
                total = torch.ops.aten.add.Tensor(self.offsets, x.to(torch.int8))
                return total.to(torch.float32)

        model = add().cuda().eval()
        inputs = (torch.tensor([100.0, -100.0, 120.0, 5.0]).cuda(),)
        with self.assertLogs(
            "torch_tensorrt.dynamo.conversion.impl.elementwise.base", level="WARNING"
        ) as logs:
            trt_model = torch_tensorrt.dynamo.compile(
                torch.export.export(model, inputs), arg_inputs=inputs, min_block_size=1
            )
        self.assertTrue(any("does not wrap around" in line for line in logs.output))
        torch.testing.assert_close(
            trt_model(*inputs).cpu(),
            torch.tensor([200.0, -200.0, 240.0, 10.0]),
            rtol=0,
            atol=0,
        )
        # PyTorch wraps around in int8; the engine does not, as the warning says.
        torch.testing.assert_close(
            model(*inputs).cpu(), torch.tensor([-56.0, 56.0, -16.0, 10.0])
        )

    def test_add_int8_buffer_int8_output_wraps(self):
        # An int8 graph output is cast back from int32 once, at the engine output, so it
        # wraps like PyTorch.
        class add(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "offsets", torch.tensor([100, -100, 120, 5], dtype=torch.int8)
                )

            def forward(self, x):
                return torch.ops.aten.add.Tensor(self.offsets, x.to(torch.int8))

        model = add().cuda().eval()
        inputs = (torch.tensor([100.0, -100.0, 120.0, 5.0]).cuda(),)
        trt_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs), arg_inputs=inputs, min_block_size=1
        )
        out = trt_model(*inputs)
        self.assertEqual(out.dtype, torch.int8)
        torch.testing.assert_close(
            out.cpu(), torch.tensor([-56, 56, -16, 10], dtype=torch.int8)
        )

    def test_add_python_int_to_int8_warns(self):
        class add(nn.Module):
            def forward(self, x):
                return (x.to(torch.int8) + 100).to(torch.float32)

        model = add().cuda().eval()
        inputs = (torch.tensor([100.0, -100.0, 120.0, 5.0]).cuda(),)
        with self.assertLogs(
            "torch_tensorrt.dynamo.conversion.impl.elementwise.base", level="WARNING"
        ) as logs:
            torch_tensorrt.dynamo.compile(
                torch.export.export(model, inputs), arg_inputs=inputs, min_block_size=1
            )
        self.assertTrue(any("does not wrap around" in line for line in logs.output))


if __name__ == "__main__":
    run_tests()
