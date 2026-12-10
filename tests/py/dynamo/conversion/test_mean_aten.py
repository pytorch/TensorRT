# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase


class TestMeanDimConverter(DispatchTestCase):
    def test_mean_dim_keepdims(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, [0, 1], True)

        inputs = [torch.randn(1, 10)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ("int64_to_float", torch.int64, torch.float32),
            ("int64_to_half", torch.int64, torch.float16),
            ("half_to_float", torch.float16, torch.float32),
            ("int64_to_double", torch.int64, torch.float64),
        ]
    )
    def test_mean_dim_with_dtype(self, _, input_dtype, dtype):
        # The mean of 2048 and 1 is 1024.5, which is lost if the input is reduced in
        # its own dtype: int64 truncates and float16 rounds. With truncate_double a
        # float64 result is float32.
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, [0], dtype=dtype)

        inputs = [torch.tensor([[2048, 1], [1, 2]], dtype=input_dtype)]
        self.run_test(
            TestModule(),
            inputs,
            rtol=0,
            atol=0,
            check_dtype=dtype != torch.float64,
        )

    def test_mean_dim_of_0d_tensor(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, [0], True)

        inputs = [torch.randn(())]
        self.run_test(TestModule(), inputs)

    def test_mean_dim_keepdims_with_dynamic_shape(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, [0, 1, 2], True)

        input_specs = [
            Input(
                shape=(-1, -1, -1),
                dtype=torch.float32,
                shape_ranges=[((1, 1, 1), (1, 2, 3), (3, 3, 3))],
            ),
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    def test_mean_dim_keepdims_false(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, 0, False)

        inputs = [torch.randn(3, 5, 7)]
        self.run_test(TestModule(), inputs)

    def test_mean_dim_keepdims_false_with_dynamic_shape(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.dim(x, -1, False)

        input_specs = [
            Input(
                shape=(-1, -1, -1),
                dtype=torch.float32,
                shape_ranges=[((1, 1, 1), (1, 2, 3), (3, 3, 3))],
            ),
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)


class TestMeanConverter(DispatchTestCase):
    def test_mean(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.default(x)

        inputs = [torch.randn(3, 8, 5, 7, 1)]
        self.run_test(TestModule(), inputs)

    def test_mean_with_dynamic_shape(self):
        class TestModule(nn.Module):
            def forward(self, x):
                return torch.ops.aten.mean.default(x)

        input_specs = [
            Input(
                shape=(-1, -1, -1),
                dtype=torch.float32,
                shape_ranges=[((1, 1, 1), (1, 5, 8), (3, 10, 10))],
            ),
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)


if __name__ == "__main__":
    run_tests()
