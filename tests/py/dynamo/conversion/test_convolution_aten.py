# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import torch
from parameterized import param, parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import ENABLED_FEATURES, Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    turing_rejects_convolution,
)

from .harness import DispatchTestCase, skip_if_trt_rtx_turing

# Import torch_tensorrt first to define the TensorRT-RTX alias.
import tensorrt as trt  # isort: skip


class TestConvolutionConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("default", 1),
            param("no_bias", 1, bias=False),
            ("tuple_parameters", 1, (1), (1)),
            param("non_zero_padding", 1, padding=1),
            param("dilation", 1, dilation=2),
            param("groups", 1, groups=3),
            param("stride", 1, stride=1),
            param("stride_2", 1, stride=2),
            param("stride_tuple", 1, stride=(2,)),
        ]
    )
    def test_conv1d(
        self,
        _,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(
                    3, 6, kernel_size, stride, padding, dilation, groups, bias
                )

            def forward(self, x):
                return self.conv(x)

        inputs = [torch.randn(1, 3, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ("default", 1),
            param("no_bias", 1, bias=False),
            ("tuple_parameters", 1, (1), (1)),
            param("non_zero_padding", 1, padding=1),
            param("dilation", 1, dilation=2),
            param("stride", 1, stride=2),
        ]
    )
    def test_conv1d_TRTTensor_weight(
        self,
        _,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, w):
                return torch.ops.aten.convolution.default(
                    x,
                    w,
                    None,
                    (stride,) if isinstance(stride, int) else stride,
                    (padding,) if isinstance(padding, int) else padding,
                    (dilation,) if isinstance(dilation, int) else dilation,
                    False,
                    (0,),
                    groups,
                )

        inputs = [
            torch.randn(1, 3, 32),
            torch.randn(
                6, 3, 1
            ),  # Conv1d weight shape: (out_channels, in_channels, kernel_size)
        ]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
        )

    def test_conv1d_with_dynamic_shape(
        self,
        kernel_size=1,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(
                    3, 6, kernel_size, stride, padding, dilation, groups, bias
                )

            def forward(self, x):
                return self.conv(x)

        input_specs = [
            Input(
                shape=(-1, 3, 3),
                dtype=torch.float32,
                shape_ranges=[((1, 3, 3), (3, 3, 3), (5, 3, 3))],
            ),
        ]

        self.run_test_with_dynamic_shape(
            TestModule(),
            input_specs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ("default", 1),
            param("no_bias", 1, bias=False),
            ("tuple_parameters", 1, (1, 1), (1, 1)),
            param("list_stride", 2, stride=[2]),
            param("non_zero_padding", 1, padding=1),
            param("list_zero_padding", 1, padding=[0]),
            param("list_non_padding", 1, padding=[1]),
            param("dilation", 2, dilation=3),
            param("tuple_dilation", 2, dilation=(3, 3)),
            param("list_dilation", 2, dilation=[3]),
            param("groups", 1, groups=3),
            param("stride", 1, stride=(2, 2)),
        ]
    )
    def test_conv2d(
        self,
        _,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    3,
                    6,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    groups,
                    bias,
                )

            def forward(self, x):
                return self.conv(x)

        inputs = [torch.randn(1, 3, 32, 32)]
        self.run_test(
            TestModule(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    # Testing with (-1, -1, -1, -1) results into Error:
    # AssertionError: Channel dim can't be dynamic for convolution.

    def test_conv2d_with_dynamic_shape(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 6, 1)

            def forward(self, x):
                return self.conv(x)

        input_specs = [
            Input(
                shape=(-1, 3, -1, -1),
                dtype=torch.float32,
                shape_ranges=[((1, 3, 1, 1), (2, 3, 4, 4), (32, 3, 128, 128))],
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule(),
            input_specs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ("default", 1),
            param("no_bias", 1, bias=False),
            param("fp16", 3, padding=1, dtype=torch.float16),
            param("fp16_groups", 3, padding=1, groups=3, dtype=torch.float16),
            ("tuple_parameters", 1, (1, 1, 1), (1, 1, 1)),
            param("list_stride", 2, stride=[2]),
            param("non_zero_padding", 1, padding=1),
            param("list_zero_padding", 1, padding=[0]),
            param("list_non_padding", 1, padding=[1]),
            param("dilation", 2, dilation=2),
            param("list_dilation", 2, dilation=[2]),
            ## TODO TRT 8.4.1 will trigger issue with this test. T127981773
            # param("groups", 1, groups=3),
        ]
    )
    def test_conv3d(
        self,
        _,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        dtype=torch.float32,
    ):
        if turing_rejects_convolution(
            dtype, 3, node_name="conv3d", transposed=False, groups=groups
        ):
            skip_if_trt_rtx_turing(
                self, f"3D convolution with dtype={dtype} and groups={groups}"
            )

        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(
                    3, 6, kernel_size, stride, padding, dilation, groups, bias
                )

            def forward(self, x):
                return self.conv(x)

        inputs = [torch.randn(1, 3, 32, 32, 32, dtype=dtype)]
        self.run_test(
            TestModule().to(dtype),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_conv3d_fp16_groups_tensor_weight_and_bias(self):
        if turing_rejects_convolution(
            torch.float16, 3, node_name="conv3d", transposed=False, groups=28
        ):
            skip_if_trt_rtx_turing(self, "fp16 3D convolution with groups")

        class TestModule(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.nn.functional.conv3d(x, weight, bias, padding=1, groups=28)

        shapes = ((1, 28, 1, 8, 8), (28, 1, 3, 3, 3), (28,))
        inputs = [torch.randn(shape, dtype=torch.float16) for shape in shapes]
        self.run_test(TestModule(), inputs, use_dynamo_tracer=True, enable_passes=True)

    @parameterized.expand(
        [
            param("multiples_of_8", trt.float16, channels=(16, 32), groups=2),
            param("4_per_group", trt.float16, channels=(8, 8), groups=2),
            param("1_per_group", trt.float16, channels=(32, 32), groups=32),
            param("no_groups", trt.float16, channels=(3, 16), groups=1),
            param("2d", trt.float16, size=(4, 4)),
            param("thor", trt.float16, thor=True),
            param("weight_streaming", trt.float16, enable_weight_streaming=True),
            param("level_4_dynamic_batch", trt.float16, batch=-1, optimization_level=4),
            param("level_5", trt.float16, optimization_level=5),
            param("fp8_weight", trt.float16, exponent_bits=4),
            param("padded_kernel_depth_1", trt.float16, kernel=(1, 3, 3), padding=1),
            param("padded_height", trt.float32, kernel=(1, 3, 3), padding=(0, 1, 1)),
            param("level_3", trt.float32, optimization_level=3),
            param("input_4_per_group", trt.float32, channels=(8, 16), groups=2),
            param("output_4_per_group", trt.float32, channels=(16, 8), groups=2),
            param("2_per_group", trt.float32, channels=(16, 16), groups=8),
            param("1_to_2_per_group", trt.float32, channels=(8, 16), groups=8),
            param("12_in_3", trt.float32, channels=(12, 12), groups=3),
            param("depth_1", trt.float32, size=(1, 4, 4), kernel=(3, 3, 3), padding=1),
            param("dynamic_depth", trt.float32, size=(-1, 4, 4), optimization_level=4),
            param("width", trt.float32, size=(4, 4, -1), enable_weight_streaming=True),
            param("one_sided_pad", trt.float32, padding=None, optimization_level=4),
            param("all_gpus", trt.float32, thor=True, hardware_compatible=True),
            param("int8_weight_fp8_input", trt.float32, exponent_bits=0),
        ]
    )
    def test_conv3d_fp16_groups_returns_fp16(
        self,
        _,
        conv_dtype,
        channels=(28, 28),
        groups=28,
        batch=1,
        size=(4, 4, 4),
        kernel=(1, 1, 1),
        padding=0,
        thor=False,
        exponent_bits=None,
        **settings,
    ):
        if ENABLED_FEATURES.tensorrt_rtx:  # The converter leaves TensorRT-RTX alone
            conv_dtype = trt.float16
        # The test harness casts every engine output to the expected type, so only the
        # converter's own output shows whether it casts the float32 result back.
        builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
        flag = trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
        network = builder.create_network(1 << int(flag))
        call = (
            ConversionContext(network, CompilationSettings(**settings)),
            torch.ops.aten.convolution.default,
            SourceIR.ATEN,
        )
        x = network.add_input("x", trt.float16, (batch, channels[0], *size))
        weight_shape = (channels[1], channels[0] // groups, *kernel[-len(size) :])
        weight = network.add_input("w", trt.float16, weight_shape)
        if exponent_bits is not None:
            amax = torch.tensor(4.0)
            x = impl.quantize.quantize(*call, "x", x, amax, 8, 4)
            weight = impl.quantize.quantize(*call, "w", weight, amax, 8, exponent_bits)
        pads = {}
        if padding is None:  # One-sided, as from a fused pad layer
            pads = {"pre_padding": [0, 1, 1], "post_padding": [0, 0, 0]}
        with mock.patch.object(impl.conv, "is_thor", return_value=thor):
            output = impl.conv.convNd(
                *call, "conv", False, x, weight, None, 1, padding, 1, groups, **pads
            )
        (conv,) = (n for n in network if n.type == trt.LayerType.CONVOLUTION)
        for i in range(conv.num_inputs):
            self.assertEqual(conv.get_input(i).dtype, conv_dtype)
        self.assertEqual(output.dtype, trt.float16)
        if exponent_bits is None and not thor and (kernel[0], padding) != (1, 1):
            network.mark_output(output)
            config = builder.create_builder_config()
            profile = builder.create_optimization_profile()
            shapes = [[n if s < 0 else s for s in x.shape] for n in (1, 2, 3)]
            profile.set_shape("x", *shapes)
            config.add_optimization_profile(profile)
            if "enable_weight_streaming" in settings:
                config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
            if "optimization_level" in settings:
                config.builder_optimization_level = settings["optimization_level"]
            self.assertIsNotNone(builder.build_serialized_network(network, config))

    # Testing with (-1, -1, -1, -1, -1) results into Error:
    # AssertionError: Channel dim can't be dynamic for convolution.

    @parameterized.expand([("fp32", torch.float32), ("fp16", torch.float16)])
    def test_conv3d_with_dynamic_shape(self, _, dtype):
        if turing_rejects_convolution(dtype, 3, node_name="conv3d", transposed=False):
            skip_if_trt_rtx_turing(self, f"3D convolution with dtype={dtype}")

        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(3, 6, 1)

            def forward(self, x):
                return self.conv(x)

        input_specs = [
            Input(
                shape=(-1, 3, -1, -1, -1),
                dtype=dtype,
                shape_ranges=[((1, 3, 1, 1, 1), (2, 3, 4, 4, 4), (8, 3, 32, 32, 32))],
            ),
        ]
        self.run_test_with_dynamic_shape(
            TestModule().to(dtype),
            input_specs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )


if __name__ == "__main__":
    run_tests()
