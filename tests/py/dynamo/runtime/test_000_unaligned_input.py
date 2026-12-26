# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""TensorRT's 256-byte alignment rule, for an engine input that is a view into a larger buffer."""

import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.dynamo.runtime._TRTEngine import TRTEngine


def _run(runtime, model, *inputs):
    """Returns the output of a call, and how many tensors it allocated."""
    run = torch_tensorrt.compile(
        model, "dynamo", [x.clone() for x in inputs], min_block_size=1
    )
    if runtime == "python":
        # A build with the C++ runtime picks the C++ engine, so drive the Python engine from
        # the same serialized info.
        (module,) = (m for m in run.modules() if isinstance(m, TorchTensorRTModule))
        engine = TRTEngine(module._pack_engine_info())
        run = lambda *inputs: engine.execute(list(inputs))
    torch.cuda.reset_accumulated_memory_stats()
    output = run(*inputs)
    return output, torch.cuda.memory_stats()["allocation.all.allocated"]


class TestUnalignedInput(TestCase):
    # 128 bytes past a boundary, TensorRT often works without a copy, so the first test counts
    # the copies. With x[1:], a missing copy would break every later CUDA call of the process.
    @parameterized.expand([("default",), ("python",)])
    def test_view_is_copied(self, runtime):
        class Model(torch.nn.Module):
            def forward(self, x, y, aligned):
                return x * y + aligned

        # Of the same size, so that a copy of x that is freed too early becomes the copy of y.
        x, y = (torch.randn((1 << 20) + 32, device="cuda")[32:] for _ in range(2))
        aligned = torch.randn(1 << 20, device="cuda")
        output, allocations = _run(runtime, Model(), x, y, aligned)
        self.assertEqual(allocations, 3)  # The output and the copies of x and y
        torch.testing.assert_close(output, x * y + aligned)

    @parameterized.expand([("default",), ("python",)])
    def test_input_updated_in_place_is_not_copied(self, runtime):
        class Model(torch.nn.Module):
            def forward(self, cache, update):
                cache[:, :, 3:4] = update
                return cache.sum()

        buffer = torch.zeros(32 + 512, device="cuda")
        update = torch.ones(1, 4, 1, 8, device="cuda")
        _run(runtime, Model(), buffer[32:].view(1, 4, 16, 8), update)
        # A copy would take the engine's update, and the caller's cache would lose it.
        self.assertEqual(buffer.sum().item(), update.numel())


if __name__ == "__main__":
    run_tests()
