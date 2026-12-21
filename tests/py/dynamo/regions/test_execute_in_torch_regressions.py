# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Capture boundaries, TensorRT placement, and serialization of PyTorch regions."""

import unittest
from contextlib import ExitStack
from unittest import mock

import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt import region
from torch_tensorrt.dynamo.region_compilation import (
    get_region_records,
)
from torch_tensorrt.region._errors import RegionCaptureError

from ._utils import capture_regions, compile_regions


class SharedBlock(torch.nn.Module):
    """All operations have converters; one invocation has an explicit Torch policy."""

    def __init__(self):
        super().__init__()
        self.block = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())

    def forward(self, x):
        h = self.block(x)
        with region.execute_in_torch(name="shared"):
            y = self.block(h)
        return self.block(y) + h


class MultipleOutputs(torch.nn.Module):
    def __init__(self, direct_output=False):
        super().__init__()
        self.register_buffer("scale", torch.tensor(2.0))
        self.direct_output = direct_output

    def forward(self, x, y):
        h = x + 1
        with region.execute_in_torch(name="branches"):
            a = torch.relu(h * self.scale)
            b = torch.sigmoid(y - 1)
        return (a, b) if self.direct_output else (a + h, b * 3)


class CpuScalarRegion(torch.nn.Module):
    """A literal and a scalar buffer that stay on the CPU, as PyTorch allows."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(2.0))

    def forward(self, x):
        with region.execute_in_torch():
            y = torch.relu(x) * self.scale + torch.tensor(0.5)
        return y + 1


class DeadRegion(torch.nn.Module):
    """Torch-TensorRT decomposes full_like into full(shape), so the region dies."""

    def forward(self, x):
        with region.execute_in_torch(name="shape_only"):
            y = torch.relu(x) * 2
        return torch.full_like(y, 3.0) + x


class ShapeOnlyRegion(DeadRegion):
    """A live region follows the region that decomposition removes."""

    def forward(self, x):
        z = super().forward(x)
        with region.execute_in_torch(name="live"):
            w = torch.sin(z)
        return w + 1


class TestExecuteInTorchCapture(TestCase):

    @parameterized.expand([("autocast",), ("no_grad",)])
    def test_higher_order_operator_can_read_region_output(self, construct):
        class ReadAfter(torch.nn.Module):
            def forward(self, x):
                with region.execute_in_torch():
                    y = torch.relu(x)
                scope = (
                    torch.autocast("cpu", enabled=False)
                    if construct == "autocast"
                    else torch.no_grad()
                )
                # The block's body copies y's tags onto its input and cast guard.
                with scope:
                    z = y.float().softmax(-1)
                return z + 1

        model, x = ReadAfter().eval(), torch.randn(2, 8)
        with torch.enable_grad():
            gm = capture_regions(model, x)
        self.assertEqual(len(get_region_records(gm)), 1)
        torch.testing.assert_close(gm(x), model(x))


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestExecuteInTorchIntegration(TestCase):
    @staticmethod
    def _compile(model, inputs, use_fast_partitioner=True, **overrides):
        options = dict(disable_tf32=True)
        options.update(overrides)
        return compile_regions(
            model, inputs, use_fast_partitioner=use_fast_partitioner, **options
        )

    @parameterized.expand([("fast", True), ("global", False)])
    def test_region_left_dead_by_decomposition_is_a_noop(self, _, fast):
        model = ShapeOnlyRegion().eval().cuda()
        x = torch.randn(2, 8, device="cuda")
        compiled = self._compile(model, (x,), fast)
        self.assertEqual([r.id for r in get_region_records(compiled)], ["live#1"])
        torch.testing.assert_close(compiled(x), model(x))

    def test_cpu_scalars_do_not_make_a_region_span_devices(self):
        x = torch.randn(2, 8, device="cuda")
        model = CpuScalarRegion().eval()  # Keep the 0-dim buffer on the CPU.
        compiled = self._compile(model, [x])
        self.assertEqual(len(get_region_records(compiled)), 1)
        torch.testing.assert_close(compiled(x), model(x))
        # A CPU tensor with dimensions still makes the region span devices.
        with self.assertRaisesRegex(
            RegionCaptureError, "'branches#0' cannot span multiple devices: cpu, cuda"
        ):
            capture_regions(MultipleOutputs().cuda(), x, torch.randn(2, 8))

    @parameterized.expand(
        [
            (f"{setting}_{dryrun=}", setting, dryrun)
            for setting in (
                "require_full_compilation",
                "offload_module_to_cpu",
                "enable_autocast",
                "enable_resource_partitioning",
            )
            for dryrun in (False, True)
            # A dry run moves no weights, so it turns offload_module_to_cpu off.
            if not (setting == "offload_module_to_cpu" and dryrun)
        ]
    )
    def test_conflicting_settings_stop_before_unsafe_stages(self, _, setting, dryrun):
        model, x = SharedBlock().eval().cuda(), torch.randn(2, 8, device="cuda")
        forbidden_stages = (
            "torch_tensorrt.dynamo._compiler.convert_module",
            "torch_tensorrt.dynamo._compiler.deallocate_module",
            "torch_tensorrt.dynamo._compiler.resource_partition",
            "torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass.trace_intermediate_node_outputs",
        )
        with ExitStack() as stack:
            for target in forbidden_stages:
                stack.enter_context(
                    mock.patch(
                        target, side_effect=AssertionError(f"Unexpected {target}")
                    )
                )
            # A dry run rejects the conflict as a compilation does.
            stack.enter_context(
                self.assertRaisesRegex((RuntimeError, ValueError), setting)
            )
            self._compile(model, (x,), dryrun=dryrun, **{setting: True})

    def test_engine_only_output_is_rejected(self):
        model, x = SharedBlock().eval().cuda(), torch.randn(2, 8, device="cuda")
        with self.assertRaisesRegex(RuntimeError, "serialized-engine-only"):
            torch_tensorrt.convert_method_to_trt_engine(
                model,
                inputs=[x],
                ir="dynamo",
                strict=True,
                offload_module_to_cpu=False,
            )


if __name__ == "__main__":
    run_tests()
