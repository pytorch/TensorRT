# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import tensorrt as trt
import torch
from parameterized import parameterized
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import UnsupportedOperatorException, impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    adaptive_avg_pool_validator,
)

from .harness import DispatchTestCase


class TestAdaptiveAvgPoolConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (
                (2, 3),
                2,
            ),
            (
                (2, 8),
                8,
            ),
            (
                (1, 2, 3),
                2,
            ),
            (
                (2, 2, 8),
                16,
            ),
            (
                (2, 3),
                (1,),
            ),
            (
                (2, 3),
                (2,),
            ),
            (
                (2, 8),
                (4,),
            ),
            (
                (2, 8),
                (16,),
            ),
            (
                (2, 3, 1),
                (1,),
            ),
            (
                (2, 3, 2),
                (2,),
            ),
            (
                (2, 3, 4),
                (4,),
            ),
            (
                (2, 2, 32),
                (31,),
            ),
            (
                (2, 2, 32),
                (64,),
            ),
        ]
    )
    def test_adaptive_avg_pool1d(
        self,
        input_shape,
        output_size,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool1d.default(x, output_size)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            TestModule(),
            inputs,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                (1, 3, 3),
                (2, 3, 3),
                (3, 3, 3),
                torch.float,
                (2,),
            ),
        ]
    )
    def test_dynamic_shape_adaptive_pool1d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        output_size,
    ):
        class adaptive_pool1d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool1d.default(x, output_size)

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(adaptive_pool1d(), input_specs)

    @parameterized.expand(
        [
            # 3d input
            (
                (1, 2, 3),
                (1, 2),
            ),
            (
                (1, 2, 3),
                (2, 3),
            ),
            (
                (1, 2, 8),
                (4, 4),
            ),
            (
                (2, 3, 2),
                (5, 3),
            ),
            (
                (2, 8, 16),
                (4, 8),
            ),
            (
                (2, 8, 16),
                (8, 8),
            ),
            # 4d input
            (
                (1, 1, 4, 3),
                (4, 8),
            ),
            (
                (3, 2, 3, 2),
                (1, 5),
            ),
            (
                (4, 2, 2, 8),
                (5, 2),
            ),
            (
                (3, 2, 3, 3),
                (6, 4),
            ),
            (
                (1, 2, 3, 2),
                (2, 2),
            ),
            (
                (2, 2, 32, 16),
                (8, 8),
            ),
            (
                (2, 2, 32, 32),
                (31, 16),
            ),
            (
                (1, 1, 64, 64),
                (64, 16),
            ),
            # bins that one stride cannot make
            (
                (1, 2, 8, 14),
                (3, 4),
            ),
            (
                (1, 2, 5, 6),
                (7, 10),
            ),
            (
                (1, 2, 8, 5),
                (3, 7),
            ),
            # a window too large for one TensorRT pooling
            (
                (1, 2, 640, 640),
                (2, 2),
            ),
        ]
    )
    def test_adaptive_avg_pool2d(
        self,
        input_shape,
        output_size,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, output_size)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            TestModule(),
            inputs,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                (1, 1, 3, 3),
                (2, 2, 3, 3),
                (3, 3, 3, 3),
                torch.float,
                (2, 2),
            ),
            (
                (1, 2, 8, 11),
                (2, 2, 8, 11),
                (4, 2, 8, 11),
                torch.float,
                (3, 4),
            ),
            (
                (1, 2, 5, 6),
                (2, 2, 5, 6),
                (4, 2, 5, 6),
                torch.float,
                (7, 10),
            ),
        ]
    )
    def test_dynamic_shape_adaptive_pool2d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        output_size,
    ):
        class adaptive_pool2d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, output_size)

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(adaptive_pool2d(), input_specs)

    @parameterized.expand(
        [
            # 4d input
            (
                (1, 1, 4, 3),
                (4, 8, 2),
            ),
            (
                (1, 2, 3, 1),
                (1, 5, 2),
            ),
            (
                (1, 2, 3, 2),
                (1, 5, 3),
            ),
            (
                (4, 2, 2, 8),
                (8, 5, 2),
            ),
            (
                (3, 2, 3, 3),
                (6, 4, 1),
            ),
            (
                (1, 2, 3, 2),
                (2, 2, 2),
            ),
            (
                (2, 2, 32, 16),
                (8, 8, 8),
            ),
            (
                (2, 2, 32, 32),
                (31, 16, 64),
            ),
            (
                (1, 1, 64, 64),
                (64, 16, 1),
            ),
            # 5d input
            (
                (1, 1, 1, 4, 3),
                (4, 8, 2),
            ),
            (
                (4, 3, 1, 2, 3),
                (2, 4, 6),
            ),
            (
                (1, 4, 2, 2, 2),
                (5, 2, 4),
            ),
            (
                (3, 2, 3, 3, 2),
                (6, 4, 1),
            ),
            (
                (2, 2, 32, 16, 8),
                (8, 8, 8),
            ),
            (
                (2, 2, 32, 32, 32),
                (31, 16, 64),
            ),
            (
                (1, 1, 64, 64, 64),
                (64, 16, 1),
            ),
            (
                (1, 2, 8, 14, 5),
                (3, 4, 7),
            ),
            (
                (1, 1, 200002, 1, 1),
                (2, 1, 1),
            ),
        ]
    )
    def test_adaptive_avgpool3d(
        self,
        input_shape,
        output_size,
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool3d.default(x, output_size)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            TestModule(),
            inputs,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                (1, 1, 3, 3, 3),
                (2, 2, 3, 3, 3),
                (3, 3, 3, 3, 3),
                torch.float,
                (2, 2, 2),
            ),
        ]
    )
    def test_dynamic_shape_adaptive_pool3d(
        self,
        min_shape,
        opt_shape,
        max_shape,
        type,
        output_size,
    ):
        class adaptive_pool3d(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool3d.default(x, output_size)

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=type,
            ),
        ]

        self.run_test_with_dynamic_shape(adaptive_pool3d(), input_specs)

    # Pooling 8 to 3 pads the shorter bins. The padding must add nothing, even when it
    # repeats an infinite member.
    def test_adaptive_avg_pool_infinite_values(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, (3, 3))

        inputs = [torch.full((1, 2, 8, 8), float("inf"))]
        self.run_test(TestModule(), inputs, atol=0, enable_passes=True)

    # The first bin of 8 pooled to 3 is [1e8, 32, -1e8]. Dividing each member by 3
    # before the sum gives 10 instead of 32 / 3.
    def test_adaptive_avg_pool_members_that_cancel(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, (1, 3))

        x = torch.zeros(1, 1, 1, 8)
        x[..., :3] = torch.tensor([1e8, 32.0, -1e8])
        self.run_test(TestModule(), [x], enable_passes=True)

    # These float16 averages, rounded once from float32 as in PyTorch, give PyTorch's
    # values. Rounding after each axis would not.
    @parameterized.expand(
        [
            ((1, 2, 5, 6), (7, 10)),
            ((1, 2, 8, 5), (4, 7)),
        ]
    )
    def test_adaptive_avg_pool2d_float16_rounds_once(self, input_shape, output_size):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, output_size)

        inputs = [torch.randn(input_shape).half()]
        self.run_test(TestModule(), inputs, atol=0, rtol=0, enable_passes=True)

    # The harness casts engine outputs to the expected dtype, so check the layer output.
    def test_adaptive_avg_pool_keeps_float16(self):
        network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        input = network.add_input("input", trt.float16, (1, 2, 8, 8))
        output = impl.pool.adaptive_avg_poolNd(
            ConversionContext(network),
            torch.ops.aten.adaptive_avg_pool2d.default,
            SourceIR.ATEN,
            "pool",
            input,
            (3, 3),
        )
        self.assertEqual(output.dtype, trt.float16)

    # The converter needs static pooled sizes, so a dynamic height stays in PyTorch.
    def test_adaptive_avg_pool2d_dynamic_height_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, (3, 4))

        exported = torch.export.export(
            TestModule(),
            (torch.randn(1, 2, 8, 14),),
            dynamic_shapes=({2: torch.export.Dim("h", min=4, max=32)},),
        )
        (node,) = [n for n in exported.graph.nodes if n.op == "call_function"]
        self.assertFalse(adaptive_avg_pool_validator(node))

    def test_adaptive_avg_pool2d_float64_needs_truncate_double(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, (3, 4))

        exported = torch.export.export(
            TestModule(), (torch.randn(1, 2, 8, 14, dtype=torch.float64),)
        )
        (node,) = [n for n in exported.graph.nodes if n.op == "call_function"]
        for truncate_double in (False, True):
            settings = CompilationSettings(truncate_double=truncate_double)
            self.assertEqual(
                adaptive_avg_pool_validator(node, settings), truncate_double
            )

    @parameterized.expand(
        [
            ("empty_output", (1, 2, 5, 6), (0, 3)),
            ("empty_channel", (1, 0, 5, 6), (3, 4)),
        ]
    )
    def test_adaptive_avg_pool2d_empty_not_converted(self, _, input_shape, output_size):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, output_size)

        inputs = [torch.randn(input_shape)]
        with self.assertRaises(UnsupportedOperatorException):
            self.run_test(TestModule(), inputs, enable_passes=True)

    # Without shape metadata, the output size alone decides.
    def test_adaptive_avg_pool2d_empty_output_without_metadata_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, (0, 3))

        traced = torch.fx.symbolic_trace(TestModule())
        (node,) = [n for n in traced.graph.nodes if n.op == "call_function"]
        self.assertFalse(adaptive_avg_pool_validator(node))

    @parameterized.expand(
        [
            ("grow", (0, 2, 5, 6), (7, 10)),
            ("shrink", (0, 2, 8, 14), (3, 4)),
        ]
    )
    def test_adaptive_avg_pool2d_empty_batch(self, _, input_shape, output_size):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, output_size)

        inputs = [torch.randn(input_shape)]
        self.run_test(TestModule(), inputs, enable_passes=True)

    def test_adaptive_avg_pool2d_graph_output_size_not_converted(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.adaptive_avg_pool2d.default(x, x.shape[-2:])

        traced = torch.fx.symbolic_trace(TestModule())
        ShapeProp(traced).propagate(torch.randn(1, 2, 5, 6))
        (node,) = [
            n
            for n in traced.graph.nodes
            if n.target == torch.ops.aten.adaptive_avg_pool2d.default
        ]
        self.assertFalse(adaptive_avg_pool_validator(node))


if __name__ == "__main__":
    run_tests()
