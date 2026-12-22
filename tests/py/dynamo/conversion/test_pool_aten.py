# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest
from unittest import mock

import tensorrt as trt
import torch
import torch_tensorrt
from parameterized import param, parameterized
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import (
    UnsupportedOperatorException,
    aten_ops_converters,
    impl,
)
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    avg_pool_param_validator,
    max_pool_param_validator,
)

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


def avg_pool2d_ceil_mode(x):
    return torch.ops.aten.avg_pool2d.default(x, (3, 3), (2, 2), (1, 1), True)


def max_pool2d_ceil_mode(x):
    return torch.ops.aten.max_pool2d.default(x, (3, 3), (2, 2), (1, 1), 1, True)


class TestPoolConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (3, 1, 0),
            ((3,), (1,), (1,)),
            ((2,), [], (0,)),
            ((4,), (1,), (1,)),
            ((5,), (2,), (0,)),
            ((7,), (2,), (1,)),
        ]
    )
    def test_avg_pool1d(
        self,
        kernel_size,
        stride=1,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool1d.default(
                    x, kernel_size, stride, padding, ceil_mode, count_include_pad
                )

        inputs = [torch.randn(1, 3, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (3, 1, 0),
            (3, 1, 1),
            ((2, 2), [], (1, 0)),
            ((4, 3), (1, 1), (1, 1)),
            ((5, 4), (2, 1), (1, 0)),
            ((7, 7), (1, 2), (0, 1)),
            ((3,), (2,), (1,)),
        ]
    )
    def test_avg_pool2d(
        self,
        kernel_size,
        stride,
        padding,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool2d.default(
                    x,
                    kernel_size,
                    stride,
                    padding,
                    ceil_mode,
                    count_include_pad,
                    divisor_override,
                )

        inputs = [torch.randn(1, 3, 32, 32)]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (3, 1, 0),
            (3, 1, 1),
            ((2, 2, 3), [], (1, 0, 1)),
            ((4, 3, 2), (1, 1, 1), (1, 1, 0)),
            ((5, 4, 3), (2, 1, 2), (1, 0, 1)),
            ((7, 7, 7), (1, 2, 1), (0, 1, 1)),
            ((3,), (2,), (1,)),
        ]
    )
    def test_avg_pool3d(
        self,
        kernel_size,
        stride,
        padding,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool3d.default(
                    x,
                    kernel_size,
                    stride,
                    padding,
                    ceil_mode,
                    count_include_pad,
                    divisor_override,
                )

        inputs = [torch.randn(1, 3, 32, 32, 32)]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (
                (1, 1, 1),
                (2, 2, 2),
                (3, 3, 3),
                torch.float,
                (3,),
                (1,),
                (1,),
            ),
        ]
    )
    def test_dynamic_shape_pool1d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        kernel_size,
        stride=1,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
    ):
        class pool1d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool1d.default(
                    x, kernel_size, stride, padding, ceil_mode, count_include_pad
                )

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(
            pool1d(), input_specs, use_dynamo_tracer=True, enable_passes=True
        )

    @parameterized.expand(
        [
            (
                (1, 1, 1, 1),
                (2, 2, 2, 2),
                (3, 3, 3, 3),
                torch.float,
                3,
                1,
                1,
            ),
            (
                (1, 1, 1, 1),
                (2, 2, 2, 2),
                (3, 3, 3, 3),
                torch.float,
                (3, 3),
                (1, 1),
                (1, 1),
            ),
        ]
    )
    def test_dynamic_shape_pool2d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        kernel_size,
        stride=1,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
    ):
        class pool2d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool2d.default(
                    x, kernel_size, stride, padding, ceil_mode, count_include_pad
                )

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(pool2d(), input_specs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (
                (1, 1, 1, 1, 1),
                (2, 2, 2, 2, 2),
                (3, 3, 3, 3, 3),
                torch.float,
                2,
                1,
                1,
            ),
            (
                (1, 1, 1, 1, 1),
                (2, 2, 2, 2, 2),
                (3, 3, 3, 3, 3),
                torch.float,
                (2, 2, 2),
                (1, 1, 1),
                (1, 1, 1),
            ),
        ]
    )
    def test_dynamic_shape_pool3d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        kernel_size,
        stride=1,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
    ):
        class pool3d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool3d.default(
                    x, kernel_size, stride, padding, ceil_mode, count_include_pad
                )

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(pool3d(), input_specs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (3, 1, 0),
            ((3,), (1,), (1,)),
            ((2,), [], (0,)),
            ((4,), (1,), (1,)),
            ((5,), (2,), (0,)),
            ((7,), (2,), (1,)),
            ((3,), (2,), (0,), 1, True),
            ((3,), (2,), (1,), 1, True),
            ((3,), (3,), (1,), 1, True),
        ]
    )
    def test_max_pool1d(
        self,
        kernel_size,
        stride,
        padding,
        dilation=1,
        ceil_mode=False,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool1d.default(
                    x, kernel_size, stride, padding, dilation, ceil_mode
                )

        inputs = [torch.randn(1, 3, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (3, 1, 0),
            (3, 1, 1),
            ((2, 2), [], (1, 0)),
            ((4, 3), (1, 1), (1, 1)),
            ((5, 4), (2, 1), (1, 0)),
            ((7, 7), (1, 2), (0, 1)),
            ((3,), (2,), (1,)),
        ]
    )
    def test_max_pool2d(
        self,
        kernel_size,
        stride,
        padding,
        dilation=1,
        ceil_mode=False,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(
                    x, kernel_size, stride, padding, dilation, ceil_mode
                )

        inputs = [torch.randn(1, 3, 32, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (3, 1, 0),
            (3, 1, 1),
            ((2, 2, 3), [], (1, 0, 1)),
            ((4, 3, 2), (1, 1, 1), (1, 1, 0)),
            ((5, 4, 3), (2, 1, 2), (1, 0, 1)),
            ((7, 7, 7), (1, 2, 1), (0, 1, 1)),
            ((3,), (2,), (1,)),
        ]
    )
    def test_max_pool3d(
        self,
        kernel_size,
        stride,
        padding,
        dilation=1,
        ceil_mode=False,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool3d.default(
                    x, kernel_size, stride, padding, dilation, ceil_mode
                )

        inputs = [torch.randn(1, 3, 32, 32, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_max_pool2d_dynamic_channels(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(x, (3, 3), (2, 2), (1, 1))

        input_specs = [
            Input(
                min_shape=(1, 2, 8, 8),
                opt_shape=(1, 3, 8, 8),
                max_shape=(1, 5, 8, 8),
                dtype=torch.float,
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule(), input_specs, use_dynamo_tracer=True
        )

    # A symbolic trace keeps stride=(), which means a stride equal to the kernel size.
    @parameterized.expand(
        [
            (
                "avg",
                lambda x: torch.ops.aten.avg_pool2d.default(x, (3, 3), (), (1, 1)),
            ),
            (
                "max",
                lambda x: torch.ops.aten.max_pool2d.default(x, (3, 3), (), (1, 1)),
            ),
            (
                "avg_ceil_mode",
                lambda x: torch.ops.aten.avg_pool2d.default(
                    x, (3, 3), (), (1, 1), True
                ),
            ),
        ]
    )
    def test_pool2d_empty_stride(self, _, pool):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        inputs = [torch.randn(1, 3, 9, 9)]
        self.run_test(
            TestModule(), inputs, use_dynamo_tracer=False, propagate_shapes=True
        )

    # ceil_mode, on inputs where it adds a window (some reaching past the padding),
    # where it adds none, and where PyTorch drops the extra window because it would
    # start in the right padding.
    @parameterized.expand(
        [
            ((2,), (2,), (0,), True, 32),
            ((3,), (2,), (0,), True, 32),
            ((3,), (2,), (1,), True, 32),
            ((3,), (2,), (1,), False, 32),
            ((3,), (3,), (1,), True, 32),
            ((3,), (3,), (1,), False, 32),
            ((4,), (3,), (2,), True, 31),
        ]
    )
    def test_avg_pool1d_ceil_mode(
        self, kernel_size, stride, padding, count_include_pad, length
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool1d.default(
                    x, kernel_size, stride, padding, True, count_include_pad
                )

        inputs = [torch.randn(1, 3, length)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ((2, 2), (2, 2), (0, 0), True, (32, 32)),
            ((3, 3), (2, 2), (0, 0), True, (32, 32)),
            ((3, 3), (2, 2), (1, 1), True, (32, 32)),
            ((3, 3), (2, 2), (1, 1), False, (32, 32)),
            ((3, 3), (3, 3), (1, 1), True, (32, 32)),
            ((3, 3), (3, 3), (1, 1), False, (32, 32)),
            ((4, 3), (3, 2), (1, 0), True, (33, 30)),
            ((2, 2), (2, 2), (0, 0), True, (33, 31)),
            ((2, 2), (3, 3), (1, 1), True, (5, 5)),
            ((2, 2), (3, 3), (1, 1), False, (5, 5)),
            ((2, 2), (1, 1), (0, 0), True, (32, 31)),
            ((3, 3), (), (1, 1), True, (33, 30)),
        ]
    )
    def test_avg_pool2d_ceil_mode(
        self, kernel_size, stride, padding, count_include_pad, size
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool2d.default(
                    x, kernel_size, stride, padding, True, count_include_pad, None
                )

        inputs = [torch.randn(1, 3, *size)]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            ((2, 2, 2), (2, 2, 2), (0, 0, 0), True, (16, 16, 16)),
            ((3, 3, 3), (2, 2, 2), (1, 1, 1), True, (16, 16, 16)),
            ((3, 3, 3), (2, 2, 2), (1, 1, 1), False, (16, 16, 16)),
            ((3, 2, 3), (3, 2, 2), (1, 0, 1), True, (16, 15, 17)),
        ]
    )
    def test_avg_pool3d_ceil_mode(
        self, kernel_size, stride, padding, count_include_pad, size
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.avg_pool3d.default(
                    x, kernel_size, stride, padding, True, count_include_pad, None
                )

        inputs = [torch.randn(1, 2, *size)]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            ((2, 2), (2, 2), (0, 0), (32, 32)),
            ((3, 3), (2, 2), (0, 0), (32, 32)),
            ((3, 3), (2, 2), (0, 0), (31, 31)),
            ((3, 3), (2, 2), (1, 1), (32, 32)),
            ((3, 3), (3, 3), (1, 1), (32, 32)),
            ((4, 3), (3, 2), (1, 0), (33, 30)),
            ((2, 2), (3, 3), (1, 1), (5, 5)),
            ((2, 2), (1, 1), (0, 0), (32, 31)),
            ((3, 3), (), (1, 1), (32, 31)),
            ((1, 99999), (1, 99999), (0, 0), (1, 3)),
            ((1, 2), (1, 100000), (0, 0), (1, 3)),
        ]
    )
    def test_max_pool2d_ceil_mode(self, kernel_size, stride, padding, size):
        if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx and max(kernel_size) > 256:
            self.skipTest("A window over 256 falls back to PyTorch on TensorRT-RTX")

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(
                    x, kernel_size, stride, padding, 1, True
                )

        inputs = [torch.randn(1, 3, *size)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ((2, 2, 2), (2, 2, 2), (0, 0, 0), (16, 16, 16)),
            ((3, 3, 3), (2, 2, 2), (1, 1, 1), (16, 16, 16)),
            ((3, 2, 3), (3, 2, 2), (1, 0, 1), (16, 15, 17)),
            ((47, 47, 47), (2, 2, 2), (0, 0, 0), (50, 50, 50)),
            ((316, 316, 316), (316, 316, 316), (0, 0, 0), (3, 3, 3)),
        ]
    )
    def test_max_pool3d_ceil_mode(self, kernel_size, stride, padding, size):
        if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx and max(kernel_size) > 256:
            self.skipTest("A window over 256 falls back to PyTorch on TensorRT-RTX")

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool3d.default(
                    x, kernel_size, stride, padding, 1, True
                )

        inputs = [torch.randn(1, 2, *size)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ("avg_half", avg_pool2d_ceil_mode, torch.half),
            ("avg_bfloat16", avg_pool2d_ceil_mode, torch.bfloat16),
            ("max_half", max_pool2d_ceil_mode, torch.half),
            ("max_bfloat16", max_pool2d_ceil_mode, torch.bfloat16),
        ]
    )
    def test_pool2d_ceil_mode_low_precision(self, _, pool, dtype):
        if dtype == torch.bfloat16:
            if trt.__version__.startswith("10.3."):
                self.skipTest("TensorRT 10.3 cannot build a bfloat16 ceil_mode pool")
            skip_if_trt_rtx_turing(self, "bfloat16")

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        inputs = [torch.randn(1, 3, 32, 32).to(dtype)]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    # A symbolic trace keeps 1D pools, which TensorRT cannot build.
    @parameterized.expand(
        [
            (
                "max_1d",
                lambda x: torch.ops.aten.max_pool1d.default(
                    x, (3,), (2,), (0,), (1,), True
                ),
                (1, 3, 8),
            ),
            (
                "max_1d_floor_mode",
                lambda x: torch.ops.aten.max_pool1d.default(
                    x, (3,), (2,), (0,), (1,), False
                ),
                (1, 3, 8),
            ),
            (
                "avg_1d_floor_mode",
                lambda x: torch.ops.aten.avg_pool1d.default(
                    x, (3,), (2,), (0,), False, True
                ),
                (1, 3, 8),
            ),
        ]
    )
    def test_pool1d_symbolic_trace_not_converted(self, _, pool, shape):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(
                TestModule(),
                [torch.randn(shape)],
                use_dynamo_tracer=False,
                propagate_shapes=True,
            )

    # The symbolic trace also keeps a getattr node with no converter, so call the
    # validator directly to reach its check for sizes taken from graph values.
    def test_max_pool2d_ceil_mode_graph_kernel_size_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(
                    x, (x.shape[-2], x.shape[-1]), (2, 2), (0, 0), 1, True
                )

        traced = torch.fx.symbolic_trace(TestModule())
        ShapeProp(traced).propagate(torch.randn(1, 3, 7, 7))
        (node,) = [
            n
            for n in traced.graph.nodes
            if n.target == torch.ops.aten.max_pool2d.default
        ]
        self.assertFalse(max_pool_param_validator(node))

    # TensorRT cannot build a pool of an unbatched input, however dilation is written.
    @parameterized.expand([("int", 1), ("list", (1, 1))])
    def test_max_pool2d_unbatched_not_converted(self, _, dilation):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(
                    x, (3, 3), (2, 2), (1, 1), dilation
                )

        trace = {"use_dynamo_tracer": False, "propagate_shapes": True}
        self.run_test(TestModule(), [torch.randn(1, 3, 32, 32)], **trace)
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), [torch.randn(3, 8, 8)], **trace)

    def test_max_pool2d_ceil_mode_dilation_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(
                    x, (3, 3), (2, 2), (1, 1), (2, 2), True
                )

        inputs = [torch.randn(1, 3, 32, 32)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    def test_max_pool2d_ceil_mode_unbatched_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return max_pool2d_ceil_mode(x)

        inputs = [torch.randn(3, 8, 8)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (
                "max_floor_mode",
                lambda x: torch.ops.aten.max_pool2d.default(
                    x, (250, 400), (1, 1), (0, 0), 1, False
                ),
                (1, 1, 250, 400),
            ),
            (
                "avg",
                lambda x: torch.ops.aten.avg_pool2d.default(
                    x, (250, 400), (1, 1), (0, 0), True
                ),
                (1, 1, 250, 400),
            ),
            (
                "max_3d",
                lambda x: torch.ops.aten.max_pool3d.default(
                    x, (317, 317, 317), (317, 317, 317), (0, 0, 0), 1, True
                ),
                (1, 1, 3, 3, 3),
            ),
        ]
    )
    def test_pool_large_window_not_converted(self, _, pool, shape):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        inputs = [torch.randn(shape)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    @parameterized.expand(
        [
            (
                "max_floor_mode_large_stride",
                lambda x: torch.ops.aten.max_pool2d.default(
                    x, (1, 2), (1, 100001), (0, 0), 1, False
                ),
                (1, 1, 1, 200003),
            ),
            (
                "max_3d_large_post_padding",
                lambda x: torch.ops.aten.max_pool3d.default(
                    x, (1, 1, 150001), (1, 1, 100000), (0, 0, 50000), 1, True
                ),
                (1, 1, 1, 1, 200000),
            ),
        ]
    )
    def test_pool_large_stride_or_padding_not_converted(self, _, pool, shape):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        inputs = [torch.randn(shape)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), inputs, use_dynamo_tracer=True)

    # TensorRT-RTX returns wrong values for a max pool window over 256 in a dimension.
    @parameterized.expand([("floor_mode", False), ("ceil_mode", True)])
    def test_max_pool2d_window_limit_on_tensorrt_rtx(self, _, ceil_mode):
        def converts(k):
            class TestModule(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.aten.max_pool2d.default(
                        x, (1, k), (1, k), (0, 0), 1, ceil_mode
                    )

            traced = torch.fx.symbolic_trace(TestModule())
            ShapeProp(traced).propagate(torch.randn(1, 3, 1, 600))
            (node,) = [n for n in traced.graph.nodes if n.op == "call_function"]
            return max_pool_param_validator(node)

        rtx = aten_ops_converters.ENABLED_FEATURES._replace(tensorrt_rtx=True)
        with mock.patch.object(aten_ops_converters, "ENABLED_FEATURES", rtx):
            self.assertEqual([converts(256), converts(257)], [True, False])

    @parameterized.expand(
        [
            ("avg", impl.pool.adaptive_avg_poolNd),
            ("max", impl.pool.adaptive_max_poolNd),
        ]
    )
    def test_adaptive_pool2d_window_limit_on_tensorrt_rtx(self, _, pool):
        network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        input = network.add_input("input", trt.float32, (1, 3, 600, 600))
        rtx = impl.pool.ENABLED_FEATURES._replace(tensorrt_rtx=True)
        with mock.patch.object(impl.pool, "ENABLED_FEATURES", rtx):
            pool(
                ConversionContext(network), "pool", SourceIR.ATEN, "pool", input, (2, 2)
            )
        windows = []
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.POOLING:
                layer.__class__ = trt.IPoolingLayer
                windows += list(layer.window_size_nd)
        self.assertLessEqual(max(windows, default=1), 256)

    # Without shape propagation a symbolic trace records no input shape.
    def test_max_pool2d_ceil_mode_unknown_shape_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return max_pool2d_ceil_mode(x)

        traced = torch.fx.symbolic_trace(TestModule())
        (node,) = [n for n in traced.graph.nodes if n.op == "call_function"]
        self.assertFalse(max_pool_param_validator(node))

    def test_avg_pool2d_ceil_mode_input_dtype(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return avg_pool2d_ceil_mode(x)

        for dtype, truncate_double, trt_version, supported in (
            (torch.float64, False, trt.__version__, False),
            (torch.float64, True, trt.__version__, True),
            (torch.int64, True, trt.__version__, False),
            (torch.bfloat16, False, "10.3.0", False),
            (torch.bfloat16, False, "11.4.0", True),
        ):
            x = torch.randint(0, 9, (1, 3, 8, 8)).to(dtype)
            exported = torch.export.export(TestModule(), (x,))
            (node,) = [n for n in exported.graph.nodes if n.op == "call_function"]
            settings = CompilationSettings(truncate_double=truncate_double)
            with mock.patch("tensorrt.__version__", trt_version):
                self.assertEqual(avg_pool_param_validator(node, settings), supported)

    @parameterized.expand(
        [
            ((3, 3), (1, 1), (1, 1), 8, False),
            ((2, 2), (2, 2), (1, 1), 8, False),
            ((3, 3), (2, 2), (1, 1), 8, True),
            # 7 gives 4 windows in both modes.
            ((3, 3), (2, 2), (1, 1), 7, False),
        ]
    )
    def test_avg_pool2d_ceil_mode_pads_only_when_it_can_add_a_window(
        self, kernel_size, stride, padding, size, can_add_window
    ):
        network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        input = network.add_input("input", trt.float32, (1, 3, size, size))
        impl.pool.avg_poolNd(
            ConversionContext(network),
            torch.ops.aten.avg_pool2d.default,
            SourceIR.ATEN,
            "pool",
            input,
            kernel_size,
            stride,
            padding,
            ceil_mode=True,
        )
        # constant_padNd pads with a fill-mode slice.
        pads = [
            network.get_layer(i).type == trt.LayerType.SLICE
            for i in range(network.num_layers)
        ]
        self.assertEqual(any(pads), can_add_window)

    @parameterized.expand(
        [
            ("max", torch.ops.aten.max_pool2d.default),
            ("avg", torch.ops.aten.avg_pool2d.default),
        ]
    )
    def test_pool2d_integer(self, _, pool):
        # float32 would give 123456792, so integer pooling runs in PyTorch. CUDA has
        # no integer pooling, so the compiled module runs on the CPU.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x, [2, 2])

        x = torch.full((1, 1, 2, 2), 123456789)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(TestModule(), (x,)),
            arg_inputs=[x.cuda()],
            min_block_size=1,
        )
        names = [name for name, _ in compiled.named_children()]
        self.assertFalse(any("_run_on_acc" in name for name in names))
        torch.testing.assert_close(compiled(x), TestModule()(x), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("max_float32", max_pool_param_validator, torch.float32, True),
            ("max_int32", max_pool_param_validator, torch.int32, False),
            ("max_uint8", max_pool_param_validator, torch.uint8, False),
            ("max_bool", max_pool_param_validator, torch.bool, False),
            ("avg_float32", avg_pool_param_validator, torch.float32, True),
            ("avg_int32", avg_pool_param_validator, torch.int32, False),
            ("avg_uint8", avg_pool_param_validator, torch.uint8, False),
            ("avg_bool", avg_pool_param_validator, torch.bool, False),
            ("avg_int8", avg_pool_param_validator, torch.int8, False),
        ]
    )
    def test_pool2d_validator_refuses_integers(self, _, validator, dtype, supported):
        # Only float pooling and int8 max pooling are exact in TensorRT.
        if validator is max_pool_param_validator:
            pool = torch.ops.aten.max_pool2d.default
        else:
            pool = torch.ops.aten.avg_pool2d.default

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return pool(x, [2, 2])

        graph = torch.fx.symbolic_trace(TestModule())
        node = next(n for n in graph.graph.nodes if n.op == "call_function")
        node.args[0].meta["val"] = torch.empty(1, 1, 4, 4, dtype=dtype, device="meta")
        self.assertEqual(validator(node, CompilationSettings()), supported)

    def test_max_pool2d_int8(self):
        # TensorRT max-pools int8 exactly, so it stays in the engine.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.max_pool2d.default(x, [2, 2])

        x = torch.tensor(
            [[[[-128, 127, -128, -128], [5, -1, -128, -127]]]], dtype=torch.int8
        )
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(TestModule(), (x,)),
            arg_inputs=[x.cuda()],
            min_block_size=1,
        )
        names = [name for name, _ in compiled.named_children()]
        self.assertTrue(any("_run_on_acc" in name for name in names))
        torch.testing.assert_close(
            compiled(x.cuda()).cpu(), TestModule()(x), rtol=0, atol=0
        )


@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestCeilModePoolEndToEnd(TestCase):
    @parameterized.expand(
        [
            (
                "max",
                lambda x: torch.nn.functional.max_pool2d(x, 3, 2, 1, ceil_mode=True),
            ),
            (
                "avg",
                lambda x: torch.nn.functional.avg_pool2d(x, 3, 2, 1, ceil_mode=True),
            ),
            (
                "avg_excluding_padding",
                lambda x: torch.nn.functional.avg_pool2d(
                    x, 3, 2, 1, ceil_mode=True, count_include_pad=False
                ),
            ),
            (
                "max_stride_1",
                lambda x: torch.nn.functional.max_pool2d(x, 2, 1, ceil_mode=True),
            ),
            # Drops the extra window at some sizes and keeps it at others.
            (
                "avg_stride_3",
                lambda x: torch.nn.functional.avg_pool2d(x, 3, 3, 1, ceil_mode=True),
            ),
        ]
    )
    def test_dynamic_pooled_sizes(self, _, pool):
        class Model(torch.nn.Module):
            def forward(self, x):
                return pool(x)

        model = Model().eval().cuda()
        # torch.export rejects named ranges on the pooled dimensions of ceil_mode pools
        # with a stride above 1, so the sizes are automatic. For avg_stride_3, the
        # exported program accepts only sizes that keep or drop the extra window like the
        # example does, so the height always drops it and the width never does.
        exported = torch.export.export(
            model,
            (torch.randn(1, 2, 20, 21).cuda(),),
            dynamic_shapes=({2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO},),
        )
        trt_mod = torch_tensorrt.dynamo.compile(
            exported,
            arg_inputs=[
                Input(
                    min_shape=(1, 2, 8, 8),
                    opt_shape=(1, 2, 20, 21),
                    max_shape=(1, 2, 33, 33),
                )
            ],
            min_block_size=1,
        )
        names = [name for name, _ in trt_mod.named_children()]
        self.assertEqual(sum("_run_on_acc" in name for name in names), 1)
        self.assertFalse(any("_run_on_gpu" in name for name in names))
        for h, w in [(8, 9), (11, 13), (17, 16), (20, 21), (32, 33)]:
            x = torch.randn(1, 2, h, w).cuda()
            torch.testing.assert_close(trt_mod(x), model(x))


if __name__ == "__main__":
    run_tests()
