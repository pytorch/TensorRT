# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input

from .harness import DispatchTestCase


class TestAmaxConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("amax", torch.ops.aten.amax.default),
            ("amin", torch.ops.aten.amin.default),
            ("max", torch.ops.aten.max.default),
            ("min", torch.ops.aten.min.default),
        ]
    )
    def test_int32_reduction_is_exact(self, _, op):
        # Through float32, 123456789 became 123456792.
        class Reduce(nn.Module):
            def forward(self, x):
                return op(x, [1]) if "am" in op.__name__ else op(x)

        x = torch.tensor(
            [[123456789, -123456789, 7], [16777217, 5, 0]], dtype=torch.int32
        )
        self.run_test(Reduce(), [x], rtol=0, atol=0)

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True),
            ((2, 3, 4, 5), 3, True),
            ((2, 3, 4, 5), 2, False),
            ((6, 7, 5, 4, 5), 4, False),
            ((1, 5, 2, 1), -1, True),
            ((), 0, True),
        ]
    )
    def test_amax_dim_int_default(self, input_shape, dim, keep_dims):
        class Amax(nn.Module):
            def forward(self, x):
                return torch.ops.aten.amax.default(x, dim, keep_dims)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            Amax(),
            inputs,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True),
            ((3, 2, 4), [1], True),
            ((2, 1, 4, 5), [0, 3], True),
            ((2, 3, 4, 5), [0, 1, 2, 3], False),
            ((6, 7, 5, 4, 5), [1, 3, 4], False),
        ]
    )
    def test_amax_dim_tuple_default(self, input_shape, dim, keep_dims):
        class Amax(nn.Module):
            def forward(self, x):
                return torch.ops.aten.amax.default(x, dim, keep_dims)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Amax(),
            inputs,
        )

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True, torch.int, 0, 5),
            ((2, 3, 4, 5), 3, True, torch.int, -10, 10),
            ((2, 3, 4, 5), 2, False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), 4, False, torch.int32, -5, 5),
            ((1, 5, 2, 1), -4, False, torch.int32, -5, 5),
        ]
    )
    def test_amax_dim_int_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Amax(nn.Module):
            def forward(self, x):
                return torch.ops.aten.amax.default(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Amax(),
            inputs,
            check_dtype=False,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True, torch.int, 0, 5),
            ((3, 2, 4), [1], True, torch.int, 0, 5),
            ((2, 1, 4, 5), [0, 3], True, torch.int, -10, 10),
            ((2, 3, 4, 5), [0, 1, 2, 3], False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), [1, 3, 4], False, torch.int32, -5, 5),
            ((1, 5, 2, 1), [-3, -1], False, torch.int32, -5, 5),
        ]
    )
    def test_amax_dim_tuple_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Amax(nn.Module):
            def forward(self, x):
                return torch.ops.aten.amax.default(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Amax(),
            inputs,
            check_dtype=False,
        )

    @parameterized.expand(
        [
            ((0, 1), True, (2, 3, 5), (3, 4, 6), (4, 5, 7)),
            ((0,), True, (2, 3, 5), (3, 4, 6), (4, 5, 7)),
            (1, True, (2, 3, 5), (3, 4, 6), (4, 5, 7)),
            (2, True, (2, 3, 5), (3, 4, 6), (4, 5, 7)),
            (-1, True, (2, 3, 5), (3, 4, 6), (4, 5, 7)),
            ((-1, 0), True, (2, 2, 5), (3, 3, 6), (4, 5, 7)),
        ]
    )
    def test_amax_dynamic_shape(self, dim, keep_dim, min_shape, opt_shape, max_shape):
        class Amax(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                return torch.ops.aten.amax.default(x, dim, keep_dim)

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
            ),
        ]
        self.run_test_with_dynamic_shape(
            Amax(dim),
            input_specs,
        )

    @parameterized.expand(
        [
            ("amax", lambda i: torch.ops.aten.amax.default(i, [0]), True),
            ("amin", lambda i: torch.ops.aten.amin.default(i, [0]), True),
            ("max_dim", lambda i: torch.ops.aten.max.dim(i, 0)[0], True),
            (
                "amax_without_metadata",
                lambda i: torch.ops.aten.amax.default(i, [0]),
                False,
            ),
        ]
    )
    def test_extremum_of_argmax_keeps_int64(self, _, extremum, exported):
        # The engine holds the int64 argmax in int32. An int32 input is reduced in int64
        # and goes back to int32 unless the graph says int64 or has no dtype, else times
        # 65536 the extremum would wrap to 0.
        class Extremum(nn.Module):
            def forward(self, x):
                return extremum(torch.ops.aten.argmax.default(x, -1)) * 65536

        x = torch.eye(2, 65537).flip(-1)
        self.run_test(Extremum(), [x], rtol=0, atol=0, use_dynamo_tracer=exported)


if __name__ == "__main__":
    run_tests()
