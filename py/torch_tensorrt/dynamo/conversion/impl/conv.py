# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Optional, Sequence, Union

import numpy as np

# @manual=//deeplearning/trt/python:py_tensorrt
import tensorrt as trt
import torch
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt._utils import is_thor
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    SourceIR,
    cast_trt_tensor,
    get_trt_tensor,
    has_dynamic_shape,
    set_layer_name,
    to_torch,
    to_trt_weights,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)


def _fp16_conv3d_needs_fp32(
    ctx: ConversionContext,
    input: TRTTensor,
    weight: Union[TRTTensor, torch.Tensor, np.ndarray],
    groups: int,
    pads: Sequence[Union[int, Sequence[int], None]],
) -> bool:
    """True if no fp16 kernel is known (TensorRT up to 11.5) and fp32 is safe."""
    if ENABLED_FEATURES.tensorrt_rtx or input.dtype != trt.float16 or groups == 1:
        return False
    settings = ctx.compilation_settings
    # A Jetson Thor builds all shapes that were tried.
    if is_thor() and not settings.hardware_compatible:
        return False
    # With a padded depth and a kernel depth of 1, fp32 is wrong for some layers (A100).
    if weight.shape[2] == 1 and any(np.ravel(pad)[0] for pad in pads):
        return False
    # With a static depth, height and width and equal padding, these settings have most
    # fp16 kernels. With a dynamic batch, most layers build, and fp32 is usually slower.
    most = settings.enable_weight_streaming or (settings.optimization_level or 0) >= 4
    if most and pads[0] == pads[1] and not has_dynamic_shape(input.shape[2:]):
        return False
    # Channels with an fp16 kernel on A100 and H100 (TensorRT 10.3 to 11.5). A depthwise
    # layer with an input depth of 1 can have one too, but often not before an add.
    per_group = (weight.shape[1], weight.shape[0] // groups)
    small = per_group in ((1, 1), (4, 4)) and input.shape[1] % 8 == 0
    if small or all(channels % 8 == 0 for channels in per_group):
        return False
    # A layer with an FP8 weight can have an FP8 kernel.
    return not isinstance(weight, TRTTensor) or not any(
        layer.type == trt.LayerType.DEQUANTIZE
        and layer.get_input(0).dtype == trt.DataType.FP8
        and layer.get_output(0).name == weight.name
        for layer in ctx.net
    )


def convNd(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    is_conv1d: bool,
    input: TRTTensor,
    weight: Union[TRTTensor, torch.Tensor, np.ndarray],
    bias: Optional[Union[TRTTensor, torch.Tensor, np.ndarray]],
    stride: Union[int, Sequence[int]],
    padding: Optional[Union[int, Sequence[int]]],
    dilation: Union[int, Sequence[int]],
    groups: Optional[int],
    output_padding: Union[int, Sequence[int]] = 0,
    scale: Optional[Union[torch.Tensor, float]] = None,
    zero_point: Optional[Union[torch.Tensor, float]] = None,
    pre_padding: Optional[Sequence[int]] = None,
    post_padding: Optional[Sequence[int]] = None,
) -> TRTTensor:
    # Fail fast: asymmetric padding requires both sides before any layer work.
    if (pre_padding is None) != (post_padding is None):
        raise ValueError(
            f"Convolution {name}: pre_padding and post_padding must both be set"
        )
    if pre_padding is not None and padding is not None:
        raise ValueError(
            f"Convolution {name}: cannot specify both pre_padding/post_padding and padding"
        )

    if has_dynamic_shape(input.shape):
        assert input.shape[1] != -1, "Channel dim can't be dynamic for convolution."

    num_dims = len(input.shape) - 2
    if is_conv1d:
        # Apply an unsqueeze operation to transform the conv1d problem into conv2d
        input = impl.unsqueeze.unsqueeze(
            ctx, target, source_ir, name + "_unsqueeze_conv1d", input, -1
        )

    output_dtype = input.dtype
    pads = (pre_padding or padding, post_padding or padding)
    if num_dims == 3 and _fp16_conv3d_needs_fp32(ctx, input, weight, groups or 1, pads):
        _LOGGER.debug(f"Convolution {name} runs in fp32: no known fp16 kernel")
        input = cast_trt_tensor(
            ctx, input, trt.float32, f"{name}_input_cast", target, source_ir
        )

    # Process bias terms
    if isinstance(bias, (torch.Tensor, np.ndarray)):
        bias = to_torch(bias, dtype=input.dtype)
        bias = to_trt_weights(
            ctx,
            bias,
            name,
            layer_type_name="CONVOLUTION",
            weight_type_name="BIAS",
            target=target,
            source_ir=source_ir,
        )

    elif isinstance(bias, TRTTensor):
        bias = get_trt_tensor(ctx, bias, f"{name}_bias")

    elif bias is not None:
        raise RuntimeError(
            f"Convolution {name} has bias of type {type(bias)}, Expected Torch Tensor or TRT Tensor"
        )

    num_output_maps = 0
    kernel_shape = ()
    # Process weight terms
    if isinstance(weight, TRTTensor):
        weight = get_trt_tensor(ctx, weight, f"{name}_weight")
        # Append new dimension (unsqueeze) if the convolution is 1d
        if is_conv1d:
            weight = impl.unsqueeze.unsqueeze(
                ctx, target, source_ir, weight.name + "_unsqueeze_conv1d", weight, -1
            )
        num_output_maps = weight.shape[0]
        kernel_shape = weight.shape[2:]
    elif isinstance(weight, (torch.Tensor, np.ndarray)):
        weight = to_torch(weight, dtype=input.dtype)
        # Append new dimension (unsqueeze) if the convolution is 1d
        if is_conv1d:
            weight = torch.unsqueeze(weight, -1)

        num_output_maps = weight.shape[0]
        kernel_shape = weight.shape[2:]
        weight = to_trt_weights(
            ctx,
            weight,
            name,
            layer_type_name="CONVOLUTION",
            weight_type_name="KERNEL",
            target=target,
            source_ir=source_ir,
        )

    else:
        raise RuntimeError(
            f"Convolution {name} has weight of type {type(weight)}, Expect Optional[Tensor]"
        )

    assert (
        num_output_maps > 0
    ), "Number of output channels in convolution must be greater than 0"
    assert len(kernel_shape) > 0, "Convolution kernel shape must be non-empty"

    # add conv layer
    conv_layer = ctx.net.add_convolution_nd(
        input=input,
        num_output_maps=num_output_maps,
        kernel_shape=kernel_shape,
        kernel=trt.Weights() if isinstance(weight, TRTTensor) else weight,
        bias=trt.Weights() if isinstance(bias, TRTTensor) else bias,
    )

    set_layer_name(conv_layer, target, name, source_ir)

    # If the weight is a TRTTensor, set it as an input of the layer
    if isinstance(weight, TRTTensor):
        weight = cast_trt_tensor(
            ctx, weight, input.dtype, f"{name}_weight_cast", target, source_ir
        )
        conv_layer.set_input(1, weight)

    # If the bias is a TRTTensor, set it as an input of the layer
    if isinstance(bias, TRTTensor):
        bias = cast_trt_tensor(
            ctx, bias, input.dtype, f"{name}_bias_cast", target, source_ir
        )
        conv_layer.set_input(2, bias)

    # Cast certain fields to tuples, in accordance with TRT requirements
    if isinstance(padding, int):
        padding = (padding,) * num_dims
    elif isinstance(padding, (list, tuple)):
        padding = tuple(padding)
        if len(padding) == 1:
            padding = (padding[0],) * num_dims

    if isinstance(stride, int):
        stride = (stride,) * num_dims
    elif isinstance(stride, (list, tuple)):
        stride = tuple(stride)
        if len(stride) == 1:
            stride = (stride[0],) * num_dims

    if isinstance(dilation, int):
        dilation = (dilation,) * num_dims
    elif isinstance(dilation, (list, tuple)):
        dilation = tuple(dilation)
        if len(dilation) == 1:
            dilation = (dilation[0],) * num_dims

    # Expand parameters manually for Conv1D computations
    if is_conv1d:
        padding = (tuple(padding) + (0,)) if padding is not None else padding
        # stride in conv1d is (2,) -> need to change to (2, 1) in conv2d
        stride = (stride[0], 1) if stride is not None else stride
        dilation = (dilation[0], 1) if dilation is not None else dilation

    # Set relevant attributes of convolution layer
    if pre_padding is not None:
        # Asymmetric padding (e.g. causal 3D conv) must use pre/post padding.
        # Symmetric padding_nd cannot express (pad_before, 0) on a spatial dim.
        # Both sides are guaranteed non-None by the entry check above.
        conv_layer.pre_padding = tuple(pre_padding)
        conv_layer.post_padding = tuple(post_padding)
    elif padding is not None:
        conv_layer.padding_nd = padding
    if stride is not None:
        conv_layer.stride_nd = stride
    if dilation is not None:
        conv_layer.dilation_nd = dilation
    if groups is not None:
        conv_layer.num_groups = groups

    result = conv_layer.get_output(0)

    if is_conv1d:
        # Apply a squeeze operation to transform the conv2d problem back into conv1d
        result = impl.squeeze.squeeze(
            ctx, target, source_ir, name + "_squeeze_conv1d", result, -1
        )

    return cast_trt_tensor(
        ctx, result, output_dtype, f"{name}_output_cast", target, source_ir
    )
