# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests

from .harness import DispatchTestCase


class TestWhileLoopConverter(DispatchTestCase):
    @parameterized.expand([("zero_steps", 0), ("one_step", 1), ("many_steps", 5)])
    def test_while_loop_runtime_condition(self, _, steps):
        class Accumulate(nn.Module):
            def forward(self, i, x, limit, update):
                def cond(i, x):
                    zero = torch.tensor(0, dtype=limit.dtype, device=limit.device)
                    return i < limit + zero

                def body(i, x):
                    scale = torch.tensor([0.5, 2.0], device=x.device)
                    return i + 1, x * scale + update

                return torch.while_loop(cond, body, (i, x))

        self.run_test(
            Accumulate(),
            [
                torch.zeros((), dtype=torch.int32),
                torch.randn(3, 2),
                torch.tensor(steps, dtype=torch.int32),
                torch.randn(3, 2),
            ],
            use_dynamo_tracer=True,
            enable_passes=True,
            require_full_compilation=True,
        )


if __name__ == "__main__":
    run_tests()
