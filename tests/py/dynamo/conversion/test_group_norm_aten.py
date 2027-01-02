# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
import unittest

import torch
import torch_tensorrt
from parameterized import param, parameterized
from torch.export import Dim
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import TRTInterpreter

from .harness import DispatchTestCase, TRTTestCase

SIZES = {2: Dim("height", min=8, max=512), 3: Dim("width", min=8, max=512)}
MULTIPLES_OF_8 = dict.fromkeys((2, 3), 8 * Dim("size", min=1, max=64))


class GroupNormOf(torch.nn.Module):
    """A group norm of what a function makes from the inputs."""

    def __init__(self, function):
        super().__init__()
        self.function = function
        self.norm = torch.nn.GroupNorm(32, 64)

    def forward(self, *args):
        return self.norm(self.function(*args))


class TestNativeGroupNormConverter(DispatchTestCase):
    def test_groupnorm_1d(self):
        class GroupNorm(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.native_group_norm.default(
                    x, None, None, 3, 6, 224, 2, 1e-05
                )[0]

        inputs = [torch.randn(3, 6, 224)]
        self.run_test(GroupNorm(), inputs, use_dynamo_tracer=True, enable_passes=True)

    def test_groupnorm_2d(self):
        class GroupNorm(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.native_group_norm.default(
                    x, weight, bias, 3, 6, 224 * 224, 2, 1e-05
                )[0]

        inputs = [torch.randn(3, 6, 224, 224), torch.ones(6), torch.zeros(6)]
        self.run_test(GroupNorm(), inputs, use_dynamo_tracer=True, enable_passes=True)

    def test_groupnorm_sd(self):
        class GroupNorm(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.native_group_norm.default(
                    x, weight, bias, 2, 320, 64 * 64, 32, 1e-05
                )[0]

        inputs = [
            torch.randn(2, 320, 64, 64, dtype=torch.half),
            torch.randn(320, dtype=torch.half),
            torch.randn(320, dtype=torch.half),
        ]
        self.run_test(
            GroupNorm(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (5, 4, 4, 1, (2, 4, 2), (3, 4, 2), (5, 4, 4)),
            (5, 4, 2 * 2, 4, (2, 4, 2, 2), (3, 4, 2, 2), (5, 4, 2, 2)),
            (5, 9, 6 * 3, 3, (3, 9, 3, 3), (4, 9, 3, 3), (5, 9, 6, 3)),
            (8, 9, 6 * 3 * 2, 3, (3, 9, 2, 3, 2), (5, 9, 3, 3, 2), (8, 9, 6, 3, 2)),
        ]
    )
    def test_groupnorm_with_dynamic_shape(
        self, N, C, HxW, group, min_shape, opt_shape, max_shape
    ):
        class GroupNorm(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.native_group_norm.default(
                    x, weight, bias, N, C, HxW, group, 1e-05
                )[0]

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
            ),
            Input(dtype=torch.float32, shape=(C,)),
            Input(dtype=torch.float32, shape=(C,)),
        ]
        self.run_test_with_dynamic_shape(GroupNorm(), input_specs, check_dtype=False)

    @parameterized.expand(
        [
            # The engine gets the height and the width as inputs, beside a flat tensor.
            (lambda x: torch.erf(x.flatten(2)).reshape(x.shape).repeat(1, 1, 1, 2),),
            # The length of its input has no value where height and width are equal.
            (
                lambda x: torch.erf(
                    x[:, :, : 8 * x.shape[2] // (x.shape[2] - x.shape[3])].mean(3)
                ),
            ),
        ]
    )
    def test_groupnorm_behind_a_graph_break(self, function):
        model = GroupNormOf(function).eval().cuda()
        x = torch.randn(2, 64, 40, 20, device="cuda")
        sizes = {2: Dim("height", min=32, max=512), 3: Dim("width", min=8, max=24)}
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,), dynamic_shapes=((sizes,),)),
            arg_inputs=[
                Input(
                    min_shape=(2, 64, 32, 8),
                    opt_shape=(2, 64, 48, 16),
                    max_shape=(2, 64, 64, 24),
                )
            ],
            min_block_size=1,
            torch_executed_ops={"torch.ops.aten.erf.default"},
        )
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-3, atol=1e-3)

    def test_groupnorm_with_torch_compile(self):
        """The user gives no upper bound for the length here."""
        model = GroupNormOf(lambda x: torch.erf(x[..., ::2])).eval().cuda()
        compiled = torch.compile(
            model,
            backend="torch_tensorrt",
            options={
                "min_block_size": 1,
                "pass_through_build_failures": True,
                "torch_executed_ops": {"torch.ops.aten.erf.default"},
            },
        )
        with torch.no_grad():
            for length in (16, 32, 64):
                x = torch.randn(2, 64, length, device="cuda")
                torch.testing.assert_close(compiled(x), model(x), rtol=1e-3, atol=1e-3)

    def test_groupnorm_with_a_length_from_data(self):
        """No size of the inputs says how many positions the mask keeps."""

        def masked(x, mask):
            kept = mask.nonzero()[:, 0]
            torch._check(kept.shape[0] > 0)
            return x.index_select(2, kept)

        model = GroupNormOf(masked).eval().cuda()
        x = torch.randn(2, 64, 512, device="cuda")
        inputs = (x, x[0, 0] > 0)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs), arg_inputs=inputs, min_block_size=1
        )
        torch.testing.assert_close(
            compiled(*inputs), model(*inputs), rtol=1e-3, atol=1e-3
        )

    @parameterized.expand(
        [
            # The largest group just fits in the shared memory of one thread block, next to
            # 2 KiB of other data, or not.
            (32, SIZES, 0, torch.float32, "ELEMENTWISE"),
            (32, SIZES, 1, torch.float32, "NORMALIZATION"),
            (32, SIZES, 1, torch.float16, "ELEMENTWISE"),
            (32, MULTIPLES_OF_8, 64, torch.float32, "ELEMENTWISE"),
            (32, MULTIPLES_OF_8, 256, torch.float32, "NORMALIZATION"),
            # An engine for other GPUs uses only 48 KiB of this memory.
            param(32, SIZES, 96, torch.float32, "NORMALIZATION", other_gpus=True),
            # A scale of 1 is right here: one size in each profile, one channel per group,
            # one group, and a fixed size.
            param(32, SIZES, 64, torch.float32, "NORMALIZATION", one_size_each=True),
            (64, SIZES, 64, torch.float32, "NORMALIZATION"),
            (1, SIZES, 16, torch.float32, "NORMALIZATION"),
            (32, {0: Dim("batch", min=8, max=64)}, 64, torch.float32, "NORMALIZATION"),
        ]
    )
    @unittest.skipIf(
        torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx
        or not is_tensorrt_version_supported("11.0.0"),
        "The converter uses a scale of 2 only with TensorRT 11",
    )
    def test_groupnorm_scales_by_two_only_where_needed(
        self,
        groups,
        sizes,
        largest,
        dtype,
        last_layer,
        other_gpus=False,
        one_size_each=False,
    ):
        """A scale of 2 adds a last layer, and makes a large group slower."""
        if largest < 2:
            gpu = torch.cuda.get_device_properties()
            largest += math.isqrt(gpu.shared_memory_per_block_optin // 8) - 1
        shapes = [
            [size if dim in sizes else n for dim, n in enumerate((2, 64, 16, 16))]
            for size in (8, 16, largest)
        ]
        ranges = [[shape] * 3 for shape in shapes[::-1]] if one_size_each else [shapes]
        names = ("min_shape", "opt_shape", "max_shape")
        profiles = [dict(zip(names, profile)) for profile in ranges]
        inputs = [Input(profiles=profiles, dtype=dtype)]
        graph = self.generate_graph(
            torch.nn.GroupNorm(groups, 64, affine=False),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
            torch_export_dynamic_shapes={"input": sizes},
        )
        settings = CompilationSettings(hardware_compatible=other_gpus)
        for x in (inputs[0].example_tensor("max_shape"), inputs[0].torch_tensor):
            interpreter = TRTInterpreter(graph, inputs, compilation_settings=settings)
            TRTTestCase.run_test(self, graph, [x], interpreter, atol=1e-2)
            net = interpreter.ctx.net
            self.assertEqual(net.get_layer(net.num_layers - 1).type.name, last_layer)


if __name__ == "__main__":
    run_tests()
