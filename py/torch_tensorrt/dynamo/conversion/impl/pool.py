# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
from typing import Dict, Optional, Sequence, Union

import numpy as np
import tensorrt as trt
import torch_tensorrt.dynamo.conversion.impl as impl
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    cast_trt_tensor,
    extend_attr_to_tuple,
    get_trt_tensor,
    has_dynamic_shape,
    set_layer_name,
)

# TensorRT does not build a pooling window of this many elements or more.
MAX_POOLING_WINDOW = {2: 100000, 3: 31622776}


def avg_poolNd(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    kernel_size: Sequence[int],
    stride: Union[int, Sequence[int]],
    padding: Union[int, Sequence[int]] = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: Optional[int] = None,
) -> TRTTensor:
    if ceil_mode is not False:
        raise RuntimeError("ceil_mode is not yet supported!")

    if divisor_override is not None:
        raise RuntimeError("divisor_override is not yet supported!")

    dim = len(kernel_size)

    kernel_size = extend_attr_to_tuple(kernel_size, dim)

    if stride == []:
        stride = kernel_size
    else:
        stride = extend_attr_to_tuple(stride, dim)

    padding = extend_attr_to_tuple(padding, dim)

    # add average pooling layer
    pool_layer = ctx.net.add_pooling_nd(
        input=input,
        type=trt.PoolingType.AVERAGE,
        window_size=kernel_size,
    )

    pool_layer.stride_nd = stride
    pool_layer.padding_nd = padding
    pool_layer.average_count_excludes_padding = not count_include_pad

    set_layer_name(pool_layer, target, name, source_ir)
    return pool_layer.get_output(0)


def max_poolNd(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    kernel_size: Sequence[int],
    stride: Union[int, Sequence[int]],
    padding: Union[int, Sequence[int]] = 0,
    dilation: Union[int, Sequence[int]] = 1,
    ceil_mode: bool = False,
) -> TRTTensor:
    if has_dynamic_shape(input.shape):
        assert input.shape[1] != -1, "Channel dim can't be dynamic for pooling."

    if dilation != 1:
        raise RuntimeError("dilation is not yet supported!")

    if ceil_mode is not False:
        raise RuntimeError("ceil_mode is not yet supported!")

    dim = len(kernel_size)

    kernel_size = extend_attr_to_tuple(kernel_size, dim)

    if stride == []:
        stride = kernel_size
    else:
        stride = extend_attr_to_tuple(stride, dim)

    padding = extend_attr_to_tuple(padding, dim)

    # add max pooling layer
    pool_layer = ctx.net.add_pooling_nd(
        input=input,
        type=trt.PoolingType.MAX,
        window_size=kernel_size,
    )

    pool_layer.stride_nd = stride
    pool_layer.padding_nd = padding

    set_layer_name(pool_layer, target, name, source_ir)
    return pool_layer.get_output(0)


def adaptive_avg_pool1d(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    output_size: Union[int, Sequence[int]],
) -> TRTTensor:
    def start_index(idx: int, out_dim: int, in_dim: int) -> int:
        """Calculate the start index of each pooling window"""
        return math.floor((float(idx) * float(in_dim)) / out_dim)

    def end_index(idx: int, out_dim: int, in_dim: int) -> int:
        """Calculate the end index of each pooling window"""
        return math.ceil((float(idx + 1) * float(in_dim)) / out_dim)

    if has_dynamic_shape(input.shape):
        assert (
            input.shape[-1] != -1 and input.shape[-2] != -1
        ), "Last 2 dimensions can't be dynamic for adaptive_avg_pool1d."

    in_dim = input.shape[-1]
    out_dim = output_size if isinstance(output_size, int) else output_size[0]
    output_list = []

    # store {index: slice} for reducing repeated slice ops
    idx_slice_map: Dict[int, TRTTensor] = {}
    # iterate over each output dimension
    for i in range(out_dim):
        # calculate the start and end index of each pooling window
        start = start_index(i, out_dim, in_dim)
        end = end_index(i, out_dim, in_dim)

        # slice the input tensor from start to end index, the result of which is the window waiting for pooling
        slices = []
        for j in range(start, end):
            if j in idx_slice_map:
                slice = idx_slice_map[j]
            else:
                slice = impl.select.select(
                    ctx, target, source_ir, f"{name}_select_{j}", input, -1, j
                )
                slice = impl.shuffle.reshape(
                    ctx,
                    target,
                    source_ir,
                    f"{name}_reshape_{i}_{j}",
                    slice,
                    (*slice.shape, 1),
                )
                idx_slice_map[j] = slice

            slices.append(slice)

        slices = impl.cat.cat(
            ctx, target, source_ir, f"{name}_slices_cat_{i}", slices, dim=-1
        )
        # calculate the mean of the slices (average pooling output) and append to the output list
        output_list.append(
            impl.reduce.mean(
                ctx, target, source_ir, f"{name}_sum_{i}", slices, dim=-1, keepdim=True
            )
        )

    output = impl.cat.cat(ctx, target, source_ir, f"{name}_cat", output_list, dim=-1)
    return output


def _average_bins(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dim: int,
    out_size: int,
) -> TRTTensor:
    """Average PyTorch's adaptive pooling bins along dim. The members of each bin are
    gathered, padded with the bin's last member to the longest bin, summed without the
    padding, and divided by the bin length."""
    in_size = input.shape[dim]
    j = np.arange(out_size, dtype=np.int64)
    starts = j * in_size // out_size
    ends = ((j + 1) * in_size + out_size - 1) // out_size
    positions = starts[:, None] + np.arange(int((ends - starts).max()))
    members = np.minimum(positions, ends[:, None] - 1).astype(np.int32)
    in_bin = positions < ends[:, None]
    shape = (1,) * dim + in_bin.shape + (1,) * (len(input.shape) - dim - 1)
    windows = impl.select.index_select(
        ctx,
        target,
        source_ir,
        f"{name}_windows",
        input,
        dim,
        get_trt_tensor(ctx, members, f"{name}_members"),
    )
    # A padding slot repeats a real member and must add nothing, even an infinite one.
    if not in_bin.all():
        windows = impl.condition.where(
            ctx,
            target,
            source_ir,
            f"{name}_in_bin",
            windows,
            np.zeros((1,) * len(shape), dtype=np.float32),
            in_bin.reshape(shape),
        )
    total = impl.reduce.sum(
        ctx, target, source_ir, f"{name}_sum", windows, dim + 1, keepdim=False
    )
    # Summing before dividing keeps the precision of members that cancel.
    return impl.elementwise.div(
        ctx,
        target,
        source_ir,
        f"{name}_mean",
        total,
        (ends - starts)
        .reshape((1,) * dim + (out_size,) + (1,) * (len(input.shape) - dim - 1))
        .astype(np.float32),
    )


def adaptive_avg_poolNd(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    output_size: Sequence[int],
) -> TRTTensor:
    if has_dynamic_shape(input.shape):
        if len(output_size) == 2:  # adaptive_avg_pool2d
            assert (
                input.shape[-1] != -1 and input.shape[-2] != -1
            ), "Last 2 dimensions can't be dynamic for adaptive_avg_pool2d."
        elif len(output_size) == 3:  # adaptive_avg_pool3d
            assert (
                input.shape[-1] != -1
                and input.shape[-2] != -1
                and input.shape[-3] != -1
            ), "Last 3 dimensions can't be dynamic for adaptive_avg_pool3d."

    input_shape = input.shape
    input_rank = len(input_shape)
    output_rank = len(output_size)
    need_reshape_back = False

    if input_rank == output_rank + 1:  # reshape to 4D/5D for TRT pooling
        input = impl.shuffle.reshape(
            ctx, target, source_ir, f"{name}_reshape", input, (1, *input.shape)
        )
        need_reshape_back = True
        input_shape = input.shape
        input_rank = len(input_shape)

    # A strided pooling gives PyTorch's bins [floor(j * in / out), ceil((j + 1) * in / out))
    # only if in is a multiple of out, or one more. Other axes average the members of each
    # bin directly. An average over a box is the average over each of its axes in turn, so
    # the pooling leaves those axes as they are, and runs first to shrink the others.
    first_spatial = input_rank - output_rank
    uneven = [
        in_size < out_size or in_size % out_size > 1
        for in_size, out_size in zip(input_shape[first_spatial:], output_size)
    ]
    stride = tuple(
        1 if skip else in_size // out_size
        for in_size, out_size, skip in zip(
            input_shape[first_spatial:], output_size, uneven
        )
    )
    kernel_size = tuple(
        1 if skip else in_size - (out_size - 1) * s
        for in_size, out_size, s, skip in zip(
            input_shape[first_spatial:], output_size, stride, uneven
        )
    )
    # TensorRT does not build a pooling window this large, so those axes average their
    # bins directly too.
    if math.prod(kernel_size) >= MAX_POOLING_WINDOW[output_rank]:
        uneven = [skip or k > 1 for skip, k in zip(uneven, kernel_size)]
        stride = kernel_size = (1,) * output_rank

    # With bins, the whole average runs in float32 and is cast back once, so float16
    # rounds once, as in PyTorch.
    output = input
    if any(uneven):
        output = cast_trt_tensor(
            ctx, input, trt.float32, f"{name}_float32", target, source_ir
        )
    if any(s != 1 for s in stride) or any(k != 1 for k in kernel_size):
        layer = ctx.net.add_pooling_nd(
            input=output, type=trt.PoolingType.AVERAGE, window_size=kernel_size
        )
        layer.stride_nd = stride
        set_layer_name(layer, target, f"{name}_pooling_{output_rank}d", source_ir)
        output = layer.get_output(0)

    # Axes that shrink go first, so an axis that grows does not enlarge the tensor that
    # another axis then reduces. Axes that grow go from the innermost one outwards,
    # which measures faster.
    grows = [
        output_size[i] > input_shape[first_spatial + i] for i in range(output_rank)
    ]
    order = [i for i in range(output_rank) if uneven[i] and not grows[i]] + [
        i for i in reversed(range(output_rank)) if uneven[i] and grows[i]
    ]
    for i in order:
        dim = first_spatial + i
        output = _average_bins(
            ctx, target, source_ir, f"{name}_bins_{dim}", output, dim, output_size[i]
        )
    if any(uneven):
        output = cast_trt_tensor(
            ctx, output, input.dtype, f"{name}_cast", target, source_ir
        )

    if need_reshape_back:  # reshape back
        output = impl.shuffle.reshape(
            ctx, target, source_ir, f"{name}_reshape_back", output, (*output.shape[1:],)
        )

    return output


def adaptive_max_poolNd(
    ctx: ConversionContext,
    target: Union[Target, str],
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    output_size: Sequence[int],
) -> TRTTensor:
    spatial_rank = len(output_size)
    # TensorRT pooling needs a batch dimension in front of the channels.
    unbatched = len(input.shape) == spatial_rank + 1
    if unbatched:
        input = impl.unsqueeze.unsqueeze(
            ctx, target, source_ir, f"{name}_unsqueeze", input, 0
        )

    # The max over a box is the max over each of its axes in turn, so pool one axis at a time.
    # Axes that shrink go first, so an axis that grows does not multiply the size of an
    # intermediate that another axis then reduces.
    first_spatial = len(input.shape) - spatial_rank
    order = sorted(
        range(spatial_rank),
        key=lambda i: output_size[i] >= input.shape[first_spatial + i],
    )
    for i in order:
        out_size = output_size[i]
        dim = first_spatial + i
        in_size = input.shape[dim]
        if in_size == out_size:
            continue

        # PyTorch's bins are [floor(j * in / out), ceil((j + 1) * in / out)). If in is a
        # multiple of out, or one more, the bins have one length and a fixed step, so a
        # strided pooling computes them. TensorRT rejects a 2D pooling window of 100000 or
        # more, and the stride is never larger than the window, so longer bins take the
        # gather path below.
        stride = in_size // out_size
        window = in_size - (out_size - 1) * stride
        if (
            in_size > out_size
            and in_size % out_size <= 1
            and window < MAX_POOLING_WINDOW[2]
        ):
            layer = ctx.net.add_pooling_nd(
                input=input,
                type=trt.PoolingType.MAX,
                window_size=[window if d == i else 1 for d in range(spatial_rank)],
            )
            layer.stride_nd = [stride if d == i else 1 for d in range(spatial_rank)]
            set_layer_name(layer, target, f"{name}_pooling_{dim}", source_ir)
            input = layer.get_output(0)
            continue

        # Otherwise gather the members of each bin, padding the shorter ones with their last
        # member, and take the max.
        j = np.arange(out_size, dtype=np.int64)
        starts = j * in_size // out_size
        ends = ((j + 1) * in_size + out_size - 1) // out_size
        longest = int((ends - starts).max())
        members = np.minimum(
            starts[:, None] + np.arange(longest), ends[:, None] - 1
        ).astype(np.int32)
        windows = impl.select.index_select(
            ctx,
            target,
            source_ir,
            f"{name}_windows_{dim}",
            input,
            dim,
            get_trt_tensor(ctx, members, f"{name}_bin_members_{dim}"),
        )
        input = impl.reduce.amax(
            ctx, target, source_ir, f"{name}_max_{dim}", windows, dim + 1, keepdim=False
        )

    if unbatched:
        input = impl.squeeze.squeeze(
            ctx, target, source_ir, f"{name}_squeeze", input, 0
        )
    return input
