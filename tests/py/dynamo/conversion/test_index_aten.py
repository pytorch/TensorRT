# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import ENABLED_FEATURES, Input

from .harness import DispatchTestCase


class TestIndexConstantConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (
                "index_zero_two_dim_indices_input",
                [None, torch.randint(0, 1, (1, 1))],
                torch.randn(2, 2),
            ),
            (
                "index_zero_three_dim_indices_input",
                [None, torch.randint(0, 1, (1, 1)), None],
                torch.randn(2, 2, 2),
            ),
            (
                "index_zero_index_one_three_dim_indices_input",
                [None, torch.randint(0, 1, (1, 1)), torch.randint(0, 1, (1, 1))],
                torch.randn(2, 2, 2),
            ),
            (
                "index_zero_index_one_four_dim_indices_input",
                [None, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1]), None],
                torch.randn(2, 4, 4, 2),
            ),
            (
                "index_zero_index_one_four_dim_indices_input_SD",
                [
                    None,
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),
                    None,
                ],
                torch.randn(2, 1280, 8, 8),
            ),
            (
                "index_zero_index_one_four_dim_indices_input_SD_unsqueeze",
                [
                    None,
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
                    .unsqueeze(0)
                    .T.long(),
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
                    .unsqueeze(0)
                    .T.long(),
                    None,
                ],
                torch.randn(2, 1280, 8, 8),
            ),
            (
                "index_zero_index_one_four_dim_indices_input_SD_unsqueeze_broadcast",
                [
                    None,
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),
                    torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
                    .unsqueeze(0)
                    .T.long(),
                    None,
                ],
                torch.randn(2, 1280, 8, 8),
            ),
            (
                "index_zero_index_one_four_dim_indices_input_non_continuous",
                [None, torch.tensor([0, 0, 1, 1]), None, torch.tensor([0, 0, 1, 1])],
                torch.randn(2, 4, 4, 2),
            ),
            (
                "negative_in_first_index",
                [torch.tensor([-1, 1]), torch.tensor([7, 3])],
                torch.randn(3, 8),
            ),
            (
                "negative_in_last_index",
                [torch.tensor([0, 1]), torch.tensor([-1, 3])],
                torch.randn(3, 8),
            ),
            (
                "negative_in_three_indices",
                [
                    torch.tensor([0, -1, 2]),
                    torch.tensor([-1, 1, -4]),
                    torch.tensor([-5, -2, 0]),
                ],
                torch.randn(3, 4, 5),
            ),
            (
                "negative_in_non_continuous_broadcast_indices",
                [None, torch.tensor([[0], [-1]]), None, torch.tensor([-1, 1, -2])],
                torch.randn(2, 3, 4, 5),
            ),
        ]
    )
    def test_index_constant(self, _, index, input):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                return torch.ops.aten.index.Tensor(input, index)

        inputs = [input]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            (
                "mask_index_three_dim",
                [None, torch.tensor([True, False]), None],
                torch.randn(2, 2, 2),
            ),
            (
                "mask_index_two_dim",
                [torch.tensor([True, False])],
                torch.randn(2, 2),
            ),
            (
                # covers multi axis and discontinuous indices
                "mask_index_multi_axis",
                [
                    None,
                    torch.tensor([True, False]),  # axis 1
                    None,
                    torch.tensor([True, False]),  # axis 3
                ],
                torch.randn(2, 2, 2, 2),
            ),
            (
                "mask_2d_after_none",
                [None, torch.tensor([[True, False, True], [False, True, False]])],
                torch.randn(2, 2, 3),
            ),
        ]
    )
    @unittest.skipIf(
        ENABLED_FEATURES.tensorrt_rtx,
        "Skipped on tensorrt_rtx due to nonzero not supported",
    )
    def test_index_constant_bool_mask(self, _, index, input):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                return torch.ops.aten.index.Tensor(input, index)

        inputs = [input]
        self.run_test(TestModule(), inputs)


# The below tests cannot be included in the parameterized
# [None, index0] cannot be passed as torch.Tensor to DispatchTestCase.run_test()
# tensorrt.Input requires the input to be torch Tensor
class TestIndexConverter(DispatchTestCase):
    def test_index_zero_two_dim_ITensor(self):
        class TestModule(nn.Module):
            def forward(self, x, index0):
                indices = [None, index0]
                out = torch.ops.aten.index.Tensor(x, indices)
                return out

        input = torch.randn(2, 2)
        index0 = torch.randint(0, 1, (1, 1))
        index0 = index0.to(torch.int32)
        self.run_test(
            TestModule(),
            [input, index0],
        )

    @unittest.skipIf(
        ENABLED_FEATURES.tensorrt_rtx,
        "Skipped on tensorrt_rtx due to nonzero not supported",
    )
    def test_index_zero_two_dim_ITensor_mask(self):
        class TestModule(nn.Module):
            def forward(self, x, index0):
                indices = [None, index0]
                out = torch.ops.aten.index.Tensor(x, indices)
                return out

        input = torch.randn(2, 2)
        index0 = torch.tensor([True, False])
        self.run_test(
            TestModule(), [input, index0], use_dynamo_tracer=True, enable_passes=True
        )

    def test_index_zero_index_three_dim_ITensor(self):
        class TestModule(nn.Module):
            def forward(self, x, index0):
                indices = [None, index0, None]
                out = torch.ops.aten.index.Tensor(x, indices)
                return out

        input = torch.randn(2, 2, 2)
        index0 = torch.randint(0, 1, (1, 1))
        index0 = index0.to(torch.int32)
        self.run_test(
            TestModule(), [input, index0], use_dynamo_tracer=True, enable_passes=True
        )

    @unittest.skipIf(
        ENABLED_FEATURES.tensorrt_rtx,
        "Skipped on tensorrt_rtx due to nonzero not supported",
    )
    def test_index_zero_index_three_dim_mask_ITensor(self):
        class TestModule(nn.Module):
            def forward(self, x, index0):
                indices = [None, index0, None]
                out = torch.ops.aten.index.Tensor(x, indices)
                return out

        input = torch.randn(2, 2, 2)
        index0 = torch.tensor([True, False])
        self.run_test(
            TestModule(), [input, index0], use_dynamo_tracer=True, enable_passes=True
        )

    def test_index_negative_ITensor(self):
        class TestModule(nn.Module):
            def forward(self, x, index0, index1):
                indices = [index0, index1, torch.tensor([-5, -2, 0])]
                out = torch.ops.aten.index.Tensor(x, indices)
                return out

        input = torch.randn(3, 4, 5)
        index0 = torch.tensor([0, -1, 2], dtype=torch.int32)
        index1 = torch.tensor([-1, 1, -4], dtype=torch.int32)
        self.run_test(
            TestModule(),
            [input, index0, index1],
            use_dynamo_tracer=True,
            enable_passes=True,
        )


class TestIndexDynamicConstantConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (
                "index_zero_two_dim_indices_input_min_opt_max",
                [None, torch.randint(0, 1, (1, 1))],
                (2, 1),
                (2, 2),
                (2, 2),
            ),
            (
                "index_zero_three_dim_indices_input_min_opt_max",
                [None, torch.randint(0, 1, (1, 1)), None],
                (2, 1, 2),
                (2, 2, 2),
                (2, 2, 2),
            ),
            (
                "index_zero_index_one_three_dim_indices_input_min_opt_max",
                [None, torch.randint(0, 1, (1, 1)), torch.randint(0, 1, (1, 1))],
                (2, 1, 2),
                (2, 2, 2),
                (2, 2, 2),
            ),
            (
                "index_zero_index_one_four_dim_indices_input_min_opt_max",
                [None, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1]), None],
                (2, 1, 4, 2),
                (2, 4, 4, 2),
                (2, 4, 4, 2),
            ),
            (
                "last_indexed_dim_is_dynamic",
                [torch.tensor([0, 1]), torch.tensor([3, 1])],
                (3, 4),
                (3, 6),
                (3, 8),
            ),
            (
                "last_indexed_dim_is_dynamic_negative",
                [torch.tensor([0, -1]), torch.tensor([-1, 3])],
                (3, 4),
                (3, 6),
                (3, 8),
            ),
            (
                "middle_indexed_dim_is_dynamic_negative",
                [torch.tensor([0, -1]), torch.tensor([-1, 1]), torch.tensor([-2, 3])],
                (2, 3, 4),
                (2, 5, 4),
                (2, 7, 4),
            ),
            (
                "first_indexed_dim_is_dynamic_negative",
                [torch.tensor([0, -1]), torch.tensor([-1, 3])],
                (3, 4),
                (5, 4),
                (7, 4),
            ),
        ]
    )
    def test_index_constant_dynamic(
        self, _, index, input_min_shape, input_opt_shape, input_max_shape
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                return torch.ops.aten.index.Tensor(input, index)

        input_specs = [
            Input(
                min_shape=input_min_shape,
                opt_shape=input_opt_shape,
                max_shape=input_max_shape,
                dtype=torch.float32,
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule(), input_specs, use_dynamo_tracer=True
        )


@unittest.skipIf(
    torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx,
    "nonzero is not supported for tensorrt_rtx",
)
class TestIndexDynamicInputNonDynamicIndexConverter(DispatchTestCase):
    def test_index_input_non_dynamic_index_dynamic(self):
        class TestIndexWithRuntimeIndex(torch.nn.Module):
            def forward(self, x):
                mask = x > 0
                idx = torch.nonzero(mask, as_tuple=True)
                return torch.ops.aten.index.Tensor(x, idx)

        input_specs = [
            Input(
                min_shape=(2, 2),
                opt_shape=(2, 2),
                max_shape=(8, 8),
                dtype=torch.float32,
            ),
        ]
        # In this case the index args[1] gets itself converted to a List of TRTTensors with use_dynamo_tracer=True
        self.run_test_with_dynamic_shape(
            TestIndexWithRuntimeIndex(), input_specs, use_dynamo_tracer=True
        )


if __name__ == "__main__":
    run_tests()
