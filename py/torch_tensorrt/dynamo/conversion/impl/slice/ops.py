# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
import operator
import sys
from typing import Any, Optional, Sequence, Union

import numpy as np
import tensorrt as trt
import torch
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt import _enums
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    calculate_strides,
    cast_trt_tensor,
    flatten_dims,
    get_positive_dim,
    get_trt_tensor,
    has_dynamic_shape,
    prepend_ones,
    set_layer_name,
)
from torch_tensorrt.dynamo.conversion.impl.cat import cat
from torch_tensorrt.dynamo.conversion.impl.elementwise import floor_divide
from torch_tensorrt.dynamo.conversion.impl.elementwise.ops import (
    convert_binary_elementwise,
)
from torch_tensorrt.dynamo.conversion.impl.shape import get_shape_with_dynamic_shape
from torch_tensorrt.dynamo.conversion.impl.shape import shape as get_shape
from torch_tensorrt.dynamo.conversion.impl.slice.base import slice
from torch_tensorrt.dynamo.types import Shape
from torch_tensorrt.dynamo.utils import DYNAMIC_DIM


def slice_op(  # TODO: This should be slice not whatever is in base
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dim: int,
    start: Optional[Union[int, TRTTensor]],
    stop: Optional[Union[int, TRTTensor]],
    step: int,
    output_shape: Optional[Shape] = None,
) -> TRTTensor:
    # check if dim is same as dynamic shape dimension
    # this is required when stop is ITensor
    dynamic_input_dim_equal = False
    for i in range(len(input.shape)):
        if input.shape[i] == DYNAMIC_DIM and i == dim:
            dynamic_input_dim_equal = True

    # Special case for start being None
    if start is None:
        start = 0

    # Special case for stop being None
    stop_dynamic_None = False
    if stop is None:
        stop_dynamic_None = True if input.shape[dim] == -1 else False
        stop = 0 if input.shape[dim] == -1 else input.shape[dim]

    dim = get_positive_dim(dim, len(input.shape))

    # A literal negative `start` is wrapped around below via a static
    # isinstance/sign check (it's known at trace time). When `start` is
    # itself a TRTTensor (e.g. computed at runtime by another converter),
    # its sign isn't known at trace time, so the same wraparound has to be
    # computed dynamically here. Python's slice semantics clamp an
    # out-of-range start to the nearest valid bound rather than wrapping
    # past it, so a start below -dim_size must clamp to 0 (not
    # start + dim_size, which would still be negative) and a start above
    # dim_size must clamp to dim_size:
    #   start = start < 0 ? max(start + dim_size, 0) : min(start, dim_size)
    if isinstance(start, TRTTensor):
        dim_size = get_shape(
            ctx, target, source_ir, name + "_start_dim_size", input, dim
        )
        is_negative = impl.elementwise.lt(
            ctx, target, source_ir, name + "_start_is_negative", start, 0
        )
        wrapped_start = impl.elementwise.add(
            ctx, target, source_ir, name + "_start_wrapped", start, dim_size
        )
        wrapped_start = impl.elementwise.max(
            ctx, target, source_ir, name + "_start_wrapped_clamped", wrapped_start, 0
        )
        clamped_start = impl.elementwise.min(
            ctx, target, source_ir, name + "_start_clamped", start, dim_size
        )
        start = impl.condition.where(
            ctx,
            target,
            source_ir,
            name + "_start_where",
            wrapped_start,
            clamped_start,
            is_negative,
        )

    # Assign the initial start tensor
    start_slice = []
    # the add_slice will take care of dynamic input shape cases here
    if isinstance(start, int):
        start_slice = [0] * len(input.shape)
        start_slice[dim] = start
    else:
        for i in range(len(input.shape)):
            start_slice.append(0) if i != dim else start_slice.append(start)

    # Assign the initial stop tensor
    stop_slice = []
    if isinstance(stop, int) and dynamic_input_dim_equal:
        stop_slice = list(input.shape)
        stop_slice[dim] = stop
    else:
        # required for cases where stop is ITensor and dim != dynamic dim of input
        # not required for cases where stop is negative and dim != dynamic dim of inpu
        for i in range(len(input.shape)):
            if input.shape[i] == DYNAMIC_DIM and i != dim:
                stop_slice.append(
                    get_shape(
                        ctx, target, source_ir, name + f"_shape_dim_stop_{i}", input, i
                    )
                )
            elif i == dim:
                stop_slice.append(stop)
            else:
                stop_slice.append(input.shape[i])

    finite_stop_on_dynamic_dim = (
        input.shape[dim] == DYNAMIC_DIM
        and isinstance(stop, int)
        and 0 <= stop < sys.maxsize
    )
    if finite_stop_on_dynamic_dim:
        dim_size = get_shape(
            ctx, target, source_ir, name + "_stop_dim_size", input, dim
        )
        if isinstance(start, int) and start > 0:
            # A runtime axis can be shorter than a positive literal start.
            # Normalize it just like Python so the slice extent cannot go negative.
            start_slice[dim] = impl.elementwise.min(
                ctx, target, source_ir, name + "_start_clamped", start, dim_size
            )
        stop_slice[dim] = impl.elementwise.min(
            ctx, target, source_ir, name + "_stop_clamped", stop, dim_size
        )

    stride_slice = [1] * len(input.shape)
    stride_slice[dim] = step
    input_shape = list(input.shape)

    if input.shape[dim] != -1 and isinstance(start, int) and isinstance(stop, int):
        # Clamp out-of-range bounds like Python slicing instead of wrapping them
        # like a dimension index: x[-15:] on a size-10 dim is the whole dim.
        dim_size = input.shape[dim]
        start = max(start + dim_size, 0) if start < 0 else min(start, dim_size)
        stop = max(stop + dim_size, 0) if stop < 0 else min(stop, dim_size)
        start_slice[dim] = start
    else:
        # the start and stop or None is dynamic along dim or or start or stop is an ITensor
        if (
            not (isinstance(start, int))
            or not (isinstance(stop, int))
            or start < 0
            or stop < 0
            or stop_dynamic_None
            or stop == sys.maxsize
            or finite_stop_on_dynamic_dim
        ):
            # special assignments for dynamic cases
            if isinstance(start, int) and start < 0:
                # Count from the end, clamped at 0 like Python: the axis can be
                # shorter than -start (a sliding window longer than the sequence)
                dim_size = get_shape(
                    ctx, target, source_ir, name + "_start_dim_size", input, dim
                )
                start_slice[dim] = impl.elementwise.max(
                    ctx,
                    target,
                    source_ir,
                    name + "_start_from_end",
                    impl.elementwise.add(
                        ctx, target, source_ir, name + "_start_plus", dim_size, start
                    ),
                    0,
                )
            if (isinstance(stop, int) and stop < 0) or stop_dynamic_None:
                stop_slice = [0] * len(input.shape)
                stop_slice[dim] = -1 * stop
            if stop == sys.maxsize:
                stop_slice = [0] * len(input.shape)
            start_slice_tensor = cat(
                ctx,
                target,
                source_ir,
                name + "_start_slice_concat",
                tuple(start_slice),
                0,
                cast_dtype=trt.int32,
            )
            stop_slice_tensor = cat(
                ctx,
                target,
                source_ir,
                name + "_stop_slice_concat",
                tuple(stop_slice),
                0,
                cast_dtype=trt.int32,
            )
            stride_slice_tensor = cat(
                ctx,
                target,
                source_ir,
                name + "_stride_slice_concat",
                tuple(stride_slice),
                0,
                cast_dtype=trt.int32,
            )

            if isinstance(stop, int) and (
                (stop < 0) or stop_dynamic_None or stop == sys.maxsize
            ):
                shape = get_shape_with_dynamic_shape(
                    ctx, target, source_ir, name, input_shape, input
                )
                stop_slice_tensor = convert_binary_elementwise(
                    ctx,
                    target,
                    source_ir,
                    name + "_sub_stop",
                    trt.ElementWiseOperation.SUB,
                    shape,
                    stop_slice_tensor,
                )

            # this is required for the ceil operation
            output_shape_tensor_num = convert_binary_elementwise(
                ctx,
                target,
                source_ir,
                name + "_sub_num",
                trt.ElementWiseOperation.SUB,
                start_slice_tensor,
                stop_slice_tensor,
            )
            output_shape_tensor_neg = floor_divide(
                ctx,
                target,
                source_ir,
                name + "_div",
                output_shape_tensor_num,
                stride_slice_tensor,
            )
            output_shape_tensor = convert_binary_elementwise(
                ctx,
                target,
                source_ir,
                name + "_prod",
                trt.ElementWiseOperation.PROD,
                output_shape_tensor_neg,
                -1,
            )
            if output_shape is not None and any(
                size != DYNAMIC_DIM for size in output_shape
            ):
                # Runtime bound arithmetic can obscure constant extents such as
                # min(1, n + 12) == 1 or (n + 12) - n == 12. Preserve the sizes
                # proven by export, while retaining runtime values for symbols.
                output_shape_tensor = cat(
                    ctx,
                    target,
                    source_ir,
                    name + "_output_shape",
                    tuple(
                        (
                            np.array([size], dtype=np.int32)
                            if size != DYNAMIC_DIM
                            else slice(
                                ctx,
                                target,
                                source_ir,
                                name + f"_output_dim_{i}",
                                output_shape_tensor,
                                (i,),
                                (1,),
                                (1,),
                            )
                        )
                        for i, size in enumerate(output_shape)
                    ),
                    0,
                    cast_dtype=trt.int32,
                )
            layer = ctx.net.add_slice(
                input, start=trt.Dims(), shape=trt.Dims(), stride=trt.Dims()
            )
            layer.set_input(1, start_slice_tensor)
            layer.set_input(2, output_shape_tensor)
            layer.set_input(3, stride_slice_tensor)
            return layer.get_output(0)

    input_shape[dim] = max(math.ceil((stop - start) / step), 0)
    return slice(
        ctx, target, source_ir, name, input, start_slice, input_shape, stride_slice
    )


def expand(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_t: TRTTensor,
    shape: Shape,
) -> TRTTensor:
    shape_rank = len(shape)
    initial_tensor_rank = len(input_t.shape)

    # If the rank of the input tensor is less than the shape's rank, pad with ones
    if initial_tensor_rank < shape_rank:
        input_t = prepend_ones(
            ctx,
            input_t,
            name + "_expand_broadcast",
            shape_rank - initial_tensor_rank,
        )
    # If the rank of the input tensor is more than the shape's rank, raise error
    elif initial_tensor_rank > shape_rank:
        raise RuntimeError(
            f"expand called with {shape_rank}-dimensional shape on Tensor with {len(shape)} dimensions. "
            "Cannot expand to shape with rank smaller than original tensor."
        )

    # After the above padding, the shape and tensor rank must be equal
    assert len(input_t.shape) == shape_rank

    # PyTorch only expands a dim larger than 1 to its own size, so a runtime
    # target there must equal the static input dim. Keep the dim instead of
    # broadcasting its first element.
    shape = [
        i if isinstance(o, TRTTensor) and i not in (1, DYNAMIC_DIM) else o
        for i, o in zip(input_t.shape, shape)
    ]

    # Configure the start, strides and output shape tensors
    start = tuple([0] * shape_rank)

    # stride[dim]=0 implies that dimension is being broadcasted.
    # stride should be 1 for all non-broadcasted dims
    stride = []
    input_tensor_shape = tuple(input_t.shape)
    for k, (i, o) in enumerate(zip(input_tensor_shape, shape)):
        # If input dim and target shape dim are static, broadcast if they are not equal
        # If input dim is known and target shape dim is dynamic we treat it as a broadcasted dim
        if (
            isinstance(i, int)
            and i != DYNAMIC_DIM
            and isinstance(o, int)
            and o != DYNAMIC_DIM
        ):
            stride.append(int(i == o))
        elif isinstance(i, int) and i != DYNAMIC_DIM and isinstance(o, TRTTensor):
            stride.append(0)
        elif i == DYNAMIC_DIM and (isinstance(o, TRTTensor) or o != DYNAMIC_DIM):
            # A runtime dim is either 1, and broadcasts, or already the target size.
            size = get_shape(
                ctx, target, source_ir, f"{name}_stride_dim{k}", input_t, k
            )
            is_full = impl.elementwise.gt(
                ctx, target, source_ir, f"{name}_stride_gt{k}", size, 1
            )
            stride.append(cast_trt_tensor(ctx, is_full, trt.int32, f"{name}_stride{k}"))
        else:
            # No broadcasting is happening. The output should have the same size as input at this dimension.
            stride.append(1)

    # Resolve dynamic dimensions in the target shape. These are not broadcasted dims.
    # The value at this dimension should be same as input.
    target_shape = []
    for i in range(shape_rank):
        if shape[i] == DYNAMIC_DIM:
            target_shape.append(
                get_shape(ctx, target, source_ir, name + f"_shape_dim{i}", input_t, i)
            )
        else:
            target_shape.append(shape[i])

    target_shape_t = target_shape
    # Handle dynamic shapes case where shape has dynamic dimension
    if any(isinstance(ele, TRTTensor) for ele in (*target_shape_t, *stride)):
        target_shape_t = cat(
            ctx,
            target,
            source_ir,
            name + "_shape_concat",
            target_shape_t,
            0,
            cast_dtype=trt.int32,
        )
        start_tensor = cat(
            ctx,
            target,
            source_ir,
            name + "_start_concat",
            start,
            0,
            cast_dtype=trt.int32,
        )
        stride_tensor = cat(
            ctx,
            target,
            source_ir,
            name + "_stride_concat",
            stride,
            0,
            cast_dtype=trt.int32,
        )
        layer = ctx.net.add_slice(
            input_t, start=trt.Dims(), shape=trt.Dims(), stride=trt.Dims()
        )
        layer.set_input(1, start_tensor)
        layer.set_input(2, target_shape_t)
        layer.set_input(3, stride_tensor)
    else:
        layer = ctx.net.add_slice(
            input_t, start=start, shape=target_shape_t, stride=stride
        )

    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def _cumsum_with_loop(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dim: int,
    dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    # Kept for TensorRT without the cumulative layer.
    # aten.cumsum accumulates bool and integer inputs in int64 and floats in
    # their own dtype; an explicit dtype wins over both
    input_dtype = _enums.dtype._from(input.dtype).to(torch.dtype)
    if dtype is not None:
        output_dtype = torch.float32 if dtype is torch.float64 else dtype
    elif not input_dtype.is_floating_point:
        output_dtype = torch.int64
    else:
        output_dtype = input_dtype

    # eager sums float16 / bfloat16 in float32; rounding every partial total to the
    # narrow type drifts badly over a long axis
    acc_dtype = output_dtype
    if output_dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32

    if input_dtype != acc_dtype:
        input = cast_trt_tensor(ctx, input, acc_dtype, f"{name}_input_cast")

    input_shape = input.shape
    dim = get_positive_dim(dim, len(input_shape))
    if input_shape[dim] < 0:
        trip_limit = impl.shape.shape(
            ctx, target, source_ir, name + "_shape", input, dim
        )
        # the trip_limit has to be a 0D shape tensor, however this impl.shape.shape gives a 1D shape
        # for example if the trip limit is 3, it wants a tensor(3), not a tensor([3])
        # in order to reduce it from 1D to 0D, i have to use this impl.reduce.sum
        trip_limit = impl.reduce.sum(
            ctx, target, source_ir, name, trip_limit, 0, keepdim=False
        )
    else:
        axis = np.array(input_shape[dim])
        trip_limit = get_trt_tensor(ctx, axis, f"{name}_trip_limit")

    loop = ctx.net.add_loop()
    loop.add_trip_limit(trip_limit, trt.TripLimit.COUNT)
    iterator = loop.add_iterator(input, dim, reverse=False)
    data = iterator.get_output(0)
    if has_dynamic_shape(data.shape):
        data_shape = []
        for i in range(len(input_shape)):
            if i != dim:
                if input_shape[i] < 0:
                    data_shape.append(
                        impl.shape.shape(
                            ctx, target, source_ir, name + f"_{i}_shape", input, i
                        )
                    )
                else:
                    data_shape.append(input_shape[i])
    else:
        data_shape = list(data.shape)

    # full rather than np.zeros: numpy has no bf16
    zero_trttensor = impl.full.full(
        ctx, target, source_ir, f"{name}_initial_value", data_shape, 0, dtype=acc_dtype
    )

    running_sum = loop.add_recurrence(zero_trttensor)
    set_layer_name(running_sum, target, f"{name}_running_sum", source_ir)
    running_sum_tensor = running_sum.get_output(0)

    current_sum = impl.elementwise.add(
        ctx,
        target,
        source_ir,
        f"{name}_elementwise_add",
        data,
        running_sum_tensor,
    )
    running_sum.set_input(1, current_sum)

    loop_output = loop.add_loop_output(current_sum, trt.LoopOutput.CONCATENATE, dim)
    set_layer_name(loop_output, target, f"{name}_loop_output", source_ir)
    loop_output.set_input(1, trip_limit)
    result = loop_output.get_output(0)
    if acc_dtype is not output_dtype:
        result = cast_trt_tensor(
            ctx, result, output_dtype, f"{name}_output_cast", target, source_ir
        )
    return result


def cumsum(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dim: int,
    dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    if len(input.shape) == 0:
        # Neither path takes a 0-d input, so sum it as shape (1,) and drop that dim again.
        input = impl.shuffle.reshape(ctx, target, source_ir, f"{name}_1d", input, (1,))
        result = cumsum(ctx, target, source_ir, name, input, 0, dtype)
        return impl.shuffle.reshape(ctx, target, source_ir, f"{name}_0d", result, ())
    if not is_tensorrt_version_supported("10.8.0"):
        # No cumulative layer before this version, so build it out of a loop.
        return _cumsum_with_loop(ctx, target, source_ir, name, input, dim, dtype)

    # torch.cumsum accumulates a bool or integer input in int64 and returns int64, so
    # accumulating in the input type would turn every non-zero running total for a bool
    # input back into True. An explicit dtype argument overrides that choice.
    input_dtype = _enums.dtype._from(input.dtype).to(torch.dtype)
    if dtype is not None:
        # The layer has no float64, so a caller who asked for it has already accepted
        # float32 by setting truncate_double; the validator refuses it otherwise.
        output_dtype = torch.float32 if dtype is torch.float64 else dtype
    elif input_dtype.is_floating_point:
        output_dtype = input_dtype
    else:
        output_dtype = torch.int64

    # A running sum loses precision fast in a narrow float: every partial total is rounded
    # to the operand type, so a long float16 or bfloat16 sum drifts far from eager, which
    # accumulates in float32. Accumulate in float32 and cast the result back, the way the
    # old loop did by seeding a float32 accumulator.
    accumulator_dtype = output_dtype
    if output_dtype in (torch.float16, torch.bfloat16):
        accumulator_dtype = torch.float32

    casted_input = cast_trt_tensor(
        ctx, input, accumulator_dtype, f"{name}_casted", target, source_ir
    )

    # addCumulative requires a rank 0 axis; a shape (1,) axis fails its parameter check
    # and returns None.
    axis = get_trt_tensor(
        ctx,
        get_positive_dim(dim, len(input.shape)),
        f"{name}_axis",
        dtype=trt.int32,
        min_rank=0,
    )
    layer = ctx.net.add_cumulative(
        casted_input, axis, trt.CumulativeOperation.SUM, exclusive=False, reverse=False
    )
    assert layer, f"Failed to add a cumulative layer for {name}"
    set_layer_name(layer, target, name, source_ir)
    result = layer.get_output(0)
    if accumulator_dtype is not output_dtype:
        result = cast_trt_tensor(
            ctx, result, output_dtype, f"{name}_output_cast", target, source_ir
        )
    return result


def tile(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dims: Sequence[Union[int, TRTTensor]],
) -> TRTTensor:
    diff = len(dims) - len(input.shape)
    # A symbolic repeat count (ITensor) needs the dynamic path as well, even
    # when the input shape itself is static.
    is_dynamic = has_dynamic_shape(input.shape) or any(
        isinstance(dim, TRTTensor) for dim in dims
    )
    if diff > 0:
        # prepend 1 to input.shape
        new_shape = (1,) * diff + tuple(input.shape)
        input = impl.shuffle.reshape(
            ctx, target, source_ir, f"{name}_prepend_input_shape", input, new_shape
        )
    elif diff < 0:
        # prepend 1 to dims
        dims = (1,) * -diff + tuple(dims)

    starts = tuple([0] * len(dims))
    strides = tuple([1] * len(dims))
    # layer = ctx.net.add_slice(input, tuple(starts), tuple(shapes), tuple(strides))
    if not is_dynamic:
        shapes = [i * j for i, j in zip(input.shape, dims)]
        layer = ctx.net.add_slice(input, tuple(starts), tuple(shapes), tuple(strides))
    else:
        shapes = []
        index = 0
        for i, j in zip(input.shape, dims):
            if i == DYNAMIC_DIM:
                i = get_shape(
                    ctx, target, source_ir, name + f"_input_{index}", input, index
                )
            prod_shape = convert_binary_elementwise(
                ctx,
                target,
                source_ir,
                name + f"_prod_{index}",
                trt.ElementWiseOperation.PROD,
                i,
                j,
            )
            shapes.append(prod_shape)
            index = index + 1
        layer = ctx.net.add_slice(
            input, start=trt.Dims(), shape=trt.Dims(), stride=trt.Dims()
        )
        shape_tensor = cat(
            ctx,
            target,
            source_ir,
            name + "_shape_concat",
            tuple(shapes),
            0,
            cast_dtype=trt.int32,
        )
        start_tensor = cat(
            ctx,
            target,
            source_ir,
            name + "_start_concat",
            starts,
            0,
            cast_dtype=trt.int32,
        )
        stride_tensor = cat(
            ctx,
            target,
            source_ir,
            name + "_stride_concat",
            strides,
            0,
            cast_dtype=trt.int32,
        )
        layer.set_input(1, start_tensor)
        layer.set_input(2, shape_tensor)
        layer.set_input(3, stride_tensor)
    layer.mode = trt.SampleMode.WRAP
    set_layer_name(layer, target, name)
    return layer.get_output(0)


def flip(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    dims: Sequence[int],
) -> TRTTensor:
    # A 0-d tensor has nothing to flip.
    if len(input.shape) == 0:
        return input
    start_slice = []
    output_shape = list(input.shape)
    stride_slice = []

    dynamic_shape = has_dynamic_shape(input.shape)

    shape = input.shape
    rank = len(shape)
    dims = get_positive_dim(dims, rank)

    for i in range(rank):
        if i in dims:
            if shape[i] == DYNAMIC_DIM:
                dim = get_shape(
                    ctx, target, source_ir, f"{name}_shape_dim_{i}", input, i
                )
                last_element_index = impl.elementwise.sub(
                    ctx, target, source_ir, f"{name}_sub_{i}", dim, 1
                )
                start_slice.append(last_element_index)
            else:
                start_slice.append(shape[i] - 1)
            stride_slice.append(-1)
        else:
            start_slice.append(0)
            stride_slice.append(1)

    layer = ctx.net.add_slice(
        input,
        start=[] if dynamic_shape else start_slice,
        shape=[] if dynamic_shape else output_shape,
        stride=stride_slice,
    )
    if dynamic_shape:
        output_shape = get_shape_with_dynamic_shape(
            ctx, target, source_ir, f"{name}_shape", output_shape, input
        )

        start_slice_tensor = cat(
            ctx,
            target,
            source_ir,
            f"{name}_start_slice_concat",
            start_slice,
            0,
        )
        layer.set_input(1, start_slice_tensor)
        layer.set_input(2, output_shape)

    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def diagonal(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    offset: int,
    dim1: int,
    dim2: int,
) -> TRTTensor:
    """
    This implementation is inspired by the reference implementation in PyTorch:
    https://github.com/pytorch/pytorch/blob/082251e76b93b277ff2791d0e2b64934add34644/torch/_refs/__init__.py#L4255
    """
    input_shape = input.shape
    num_dims = len(input_shape)

    # Adjust dimensions to be positive and canonicalize
    dim1 = get_positive_dim(dim1, num_dims)
    dim2 = get_positive_dim(dim2, num_dims)

    # Calculate the size of the diagonal
    if offset >= 0:
        diag_size = max(min(input_shape[dim1], input_shape[dim2] - offset), 0)
    else:
        diag_size = max(min(input_shape[dim1] + offset, input_shape[dim2]), 0)

    if diag_size == 0:
        raise ValueError("The size of the diagonal is non-positive.")

    strides = calculate_strides(input_shape)

    # Compute the storage offset
    storage_offset = 0
    if offset >= 0:
        storage_offset += offset * strides[dim2]
    else:
        storage_offset -= offset * strides[dim1]

    # Calculate new sizes and strides for as_strided
    sizes = [s for i, s in enumerate(input_shape) if i not in (dim1, dim2)]
    sizes.append(diag_size)

    input_strides = [s for i, s in enumerate(strides) if i not in (dim1, dim2)]
    new_stride = strides[dim1] + strides[dim2]
    input_strides.append(new_stride)

    # Use as_strided to get the diagonal elements
    diagonal_output = as_strided(
        ctx,
        target,
        source_ir,
        f"{name}_as_strided",
        input,
        sizes,
        input_strides,
        storage_offset,
    )

    return diagonal_output


# A graph that torch.fx.symbolic_trace makes has these for x * 2 and the like, and
# they make a new tensor.
_ARITHMETIC_OPERATORS = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.pow,
    operator.neg,
)


def has_storage_of_its_own(node: Any) -> bool:
    """Whether the storage of the 0-d value of ``node`` holds that value only."""
    # A 0-d value that a view op makes, such as x[1], is part of a larger tensor, and
    # as_strided reads the storage of that tensor, which the converter does not have. A
    # 0-d value that an op computes, such as x[1] * 2, has a storage of its own, and so
    # does a view of it, such as (x[1] * 2).unsqueeze(0).squeeze(0).
    viewed = False
    while (
        isinstance(node, torch.fx.Node)
        and isinstance(node.target, torch._ops.OpOverload)
        and any(r.alias_info is not None for r in node.target._schema.returns)
    ):
        node, viewed = node.args[0], True
    if not (
        isinstance(node, torch.fx.Node)
        and (
            node.target in _ARITHMETIC_OPERATORS
            or isinstance(node.target, torch._ops.OpOverload)
        )
    ):
        return False
    value = node.meta.get("val")
    return not viewed or (isinstance(value, torch.Tensor) and value.numel() == 1)


def as_strided_gather_indices(
    input_shape: Sequence[int],
    size: Sequence[int],
    stride: Sequence[int],
    storage_offset: int,
    input_stride: Optional[Sequence[int]] = None,
    input_offset: int = 0,
) -> Optional[np.ndarray]:
    """Map storage offsets to logical flat indices, or reject inaccessible storage."""

    def offsets(
        shape: Sequence[int], strides: Sequence[int], offset: int
    ) -> np.ndarray:
        positions = np.full(tuple(shape), offset, dtype=np.int64)
        for axis, (extent, step) in enumerate(zip(shape, strides)):
            broadcast_shape = [1] * len(shape)
            broadcast_shape[axis] = extent
            positions += (
                np.arange(extent, dtype=np.int64).reshape(broadcast_shape) * step
            )
        return positions.ravel()

    indices = offsets(size, stride, storage_offset)
    if not indices.size:
        return indices.astype(np.int32)
    if input_stride is None:
        if indices.min() < 0 or indices.max() >= math.prod(input_shape):
            return None
        return indices.astype(np.int32)

    positions = offsets(input_shape, input_stride, input_offset)
    if not positions.size:
        return None
    order = positions.argsort()
    sorted_positions = positions[order]
    locations = sorted_positions.searchsorted(indices)
    if (locations == positions.size).any() or not np.array_equal(
        sorted_positions[locations], indices
    ):
        return None
    return order[locations].astype(np.int32)


def as_strided(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    size: Sequence[int],
    stride: Sequence[int],
    storage_offset: Optional[int],
    input_stride: Optional[Sequence[int]] = None,
    input_offset: int = 0,
) -> TRTTensor:
    if len(input.shape) == 0:
        if ctx.current_node is None or not has_storage_of_its_own(
            ctx.current_node.args[0]
        ):
            raise RuntimeError(
                f"{name}: as_strided of a 0-dim tensor is not supported, because the "
                "tensor can be a view of a larger tensor whose storage as_strided reads."
            )
        input = impl.shuffle.reshape(ctx, target, source_ir, f"{name}_1d", input, (1,))
    # Ensure storage_offset is an integer before passing to nested
    if storage_offset is None:
        storage_offset = input_offset

    flatten_shape = flatten_dims(input, 0, -1)
    flatten_output = impl.shuffle.reshape(
        ctx, target, source_ir, f"{name}_reshape_flatten_output", input, flatten_shape
    )

    indices = as_strided_gather_indices(
        tuple(input.shape), size, stride, storage_offset, input_stride, input_offset
    )
    if indices is None:
        raise RuntimeError(f"{name}: as_strided reads memory outside its input")

    indices_tensor = get_trt_tensor(ctx, indices, f"{name}_indices")

    # Use gather to reorder elements based on computed indices
    gather_layer = ctx.net.add_gather(flatten_output, indices_tensor, axis=0)
    gather_output = gather_layer.get_output(0)

    # Reshape the gathered tensor to the desired size
    reshape_output = impl.shuffle.reshape(
        ctx,
        target,
        source_ir,
        f"{name}_reshape_gather_output",
        gather_output,
        tuple(size),
    )

    return reshape_output
