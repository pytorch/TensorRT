# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import tensorrt as trt
import torch
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt._utils import is_tensorrt_version_supported

from .harness import DispatchTestCase


class TestReshapeConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((-1,),),
            ((20,),),
            ((1, 20),),
            ((1, 10, -1),),
        ]
    )
    @unittest.skipIf(
        not is_tensorrt_version_supported("8.5"),
        "Shape tensor supported well in TensorRT 8.5 and later",
    )
    def test_reshape(self, target_shape):
        class Reshape(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.view.default(x, target_shape)

        inputs = [torch.randn(1, 2, 10)]
        self.run_test(
            Reshape(),
            inputs,
        )

    @parameterized.expand(
        [
            ((-1,),),
            ((-1, 10),),
            ((-1, 5),),
            ((2, 2, -1),),
        ]
    )
    @unittest.skipIf(
        not is_tensorrt_version_supported("8.5"),
        "Shape tensor supported well in TensorRT 8.5 and later",
    )
    def test_reshape_with_dynamic_shape(self, target_shape):
        class Reshape(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.view.default(x, target_shape)

        input_specs = [
            Input(
                shape=(-1, 2, 5),
                dtype=torch.float32,
                shape_ranges=[((1, 2, 5), (10, 2, 5), (10, 2, 5))],
            ),
        ]
        self.run_test_with_dynamic_shape(
            Reshape(),
            input_specs,
        )

    @parameterized.expand([((0, 4), (2, -1)), ((2, 0, 3), (-1, 2, 3))])
    def test_reshape_inferred_empty_dim(self, input_shape, output_shape):
        class Reshape(torch.nn.Module):
            def forward(self, x):
                return x.view(output_shape)

        self.run_test(Reshape(), [torch.empty(input_shape)], use_dynamo_tracer=True)

    def test_reshape_static_inferred_dim_with_sizes_from_other_input(self):
        # Sizes from another input leave TensorRT unable to infer the -1 (8) as
        # static, which split on that dim requires
        class Reshape(torch.nn.Module):
            def forward(self, x, mask):
                y = torch.ops.aten.view.default(x, [mask.shape[0], 4, -1])
                return torch.ops.aten.split.Tensor(y, 4, -1)

        batch = torch.export.Dim("batch", min=1, max=4)
        input_specs = [
            Input(min_shape=(1, 32), opt_shape=(2, 32), max_shape=(4, 32)),
            Input(min_shape=(1,), opt_shape=(2,), max_shape=(4,)),
        ]
        self.run_test_with_dynamic_shape(
            Reshape(),
            input_specs,
            use_dynamo_tracer=True,
            torch_export_dynamic_shapes={"x": {0: batch}, "mask": {0: batch}},
        )


if __name__ == "__main__":
    run_tests()
