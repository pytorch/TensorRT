from typing import Optional, Union

import numpy as np
import tensorrt as trt
import torch
from torch.fx.node import Target
from torch_tensorrt import _enums
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    cast_trt_tensor,
    get_trt_tensor,
    set_layer_name,
)
from torch_tensorrt.dynamo.utils import DYNAMIC_DIM


def histc(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: trt.ITensor,
    bins: int,
    min: float,
    max: float,
) -> trt.ITensor:
    # aten returns the input dtype, so integer ids in means integer counts out.
    out_dtype = _enums.dtype._from(input.dtype).to(torch.dtype)

    flat = impl.shuffle.reshape(ctx, target, source_ir, f"{name}_flat", input, (-1, 1))
    x = cast_trt_tensor(ctx, flat, torch.float32, f"{name}_f32", target, source_ir)

    # bin = floor((x - min) / (max - min) * bins), with x == max folded back into
    # the last bin instead of overflowing to index `bins`.
    shifted = impl.elementwise.sub(ctx, target, source_ir, f"{name}_shift", x, min)
    scaled = impl.elementwise.mul(
        ctx, target, source_ir, f"{name}_scale", shifted, bins / (max - min)
    )
    idx = impl.unary.floor(ctx, target, source_ir, f"{name}_floor", scaled)
    idx = impl.elementwise.min(
        ctx, target, source_ir, f"{name}_lastbin", idx, float(bins - 1)
    )

    # Values outside [min, max] are dropped, not clamped.
    in_range = impl.elementwise.logical_and(
        ctx,
        target,
        source_ir,
        f"{name}_inrange",
        impl.elementwise.ge(ctx, target, source_ir, f"{name}_ge_min", x, min),
        impl.elementwise.le(ctx, target, source_ir, f"{name}_le_max", x, max),
    )

    edges = get_trt_tensor(
        ctx, np.arange(bins, dtype=np.float32).reshape(1, bins), f"{name}_edges"
    )
    hit = impl.elementwise.eq(ctx, target, source_ir, f"{name}_hit", idx, edges)
    hit = impl.elementwise.logical_and(
        ctx, target, source_ir, f"{name}_hit_valid", hit, in_range
    )

    counts = impl.reduce.sum(
        ctx,
        target,
        source_ir,
        f"{name}_count",
        cast_trt_tensor(ctx, hit, torch.float32, f"{name}_hit_f32", target, source_ir),
        dim=0,
        keepdim=False,
    )
    return cast_trt_tensor(ctx, counts, out_dtype, f"{name}_out", target, source_ir)


def _index_column(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: trt.ITensor,
) -> trt.ITensor:
    """The indices of the input's first dimension, as an (n, 1) column."""
    size = input.shape[0]
    if size != DYNAMIC_DIM:
        return get_trt_tensor(ctx, np.arange(size, dtype=np.int32)[:, None], name)
    # The size in the graph can belong to the example input only.
    size = impl.shape.shape(ctx, target, source_ir, f"{name}_size", input, 0)
    indices = impl.arange.arange(
        ctx, target, source_ir, f"{name}_range", 0, size, 1, torch.int32
    )
    return impl.shuffle.reshape(ctx, target, source_ir, name, indices, (-1, 1))


def grouped_mm(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    mat1: trt.ITensor,
    mat2: trt.ITensor,
    offs: Union[trt.ITensor, torch.Tensor, np.ndarray],
    out_dtype: Optional[Union[torch.dtype, trt.DataType]] = None,
) -> trt.ITensor:
    compute_dtype = _enums.dtype._from(mat2.dtype).to(torch.dtype)

    # Rows arrive sorted by group and `offs` holds each group's exclusive end,
    # so the group owning row i is how many offsets are <= i.
    rows = _index_column(ctx, target, source_ir, f"{name}_rows", mat1)
    # Fixed group sizes, such as a buffer, reach the converter as a constant tensor.
    offs = get_trt_tensor(ctx, offs, f"{name}_offs")
    offs_i32 = cast_trt_tensor(
        ctx, offs, torch.int32, f"{name}_offs_i32", target, source_ir
    )
    groups = mat2.shape[0]
    if groups == DYNAMIC_DIM:
        groups = impl.shape.shape(ctx, target, source_ir, f"{name}_groups", mat2, 0)
    # The layers below would broadcast 1 group or 1 offset. TensorRT skips an assertion
    # if it does not know K or N either, but not the check of this reshape.
    check = f"{name}_one_offset_per_group"
    offs_row = impl.shuffle.reshape(
        ctx, target, source_ir, check, offs_i32, (1, groups), zero_is_placeholder=False
    )
    passed = impl.elementwise.le(
        ctx, target, source_ir, f"{name}_passed", offs_row, rows
    )
    group = impl.reduce.sum(
        ctx,
        target,
        source_ir,
        f"{name}_group",
        cast_trt_tensor(
            ctx, passed, torch.int32, f"{name}_passed_i32", target, source_ir
        ),
        dim=1,
        keepdim=False,
    )

    # Dense lowering: every row through every expert, then mask.
    lhs = impl.unsqueeze.unsqueeze(ctx, target, source_ir, f"{name}_lhs", mat1, 0)
    per_expert = impl.matmul.matrix_multiply(
        ctx, target, source_ir, f"{name}_mm", lhs, mat2
    )

    # A constant is faster, and TensorRT may know the length of only one of them.
    known = mat2 if offs.shape[0] == DYNAMIC_DIM else offs
    expert_ids = _index_column(ctx, target, source_ir, f"{name}_expert_ids", known)
    group_row = impl.shuffle.reshape(
        ctx, target, source_ir, f"{name}_group_row", group, (1, -1)
    )
    selected = impl.elementwise.eq(
        ctx, target, source_ir, f"{name}_selected", expert_ids, group_row
    )
    selected = impl.shuffle.reshape(
        ctx,
        target,
        source_ir,
        f"{name}_selected_3d",
        selected,
        (0, 0, 1),
    )

    # Not a product with 0, which is nan if another group's result is inf.
    zero = get_trt_tensor(ctx, 0.0, f"{name}_zero", dtype=compute_dtype)
    masked = impl.condition.where(
        ctx, target, source_ir, f"{name}_masked", per_expert, zero, selected
    )
    out = impl.reduce.sum(
        ctx, target, source_ir, f"{name}_reduce", masked, dim=0, keepdim=False
    )

    if out_dtype is not None:
        out = cast_trt_tensor(
            ctx, out, out_dtype, f"{name}_out_dtype", target, source_ir
        )
    return out


def grouped_mm_kernel(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    mat1: trt.ITensor,
    mat2: trt.ITensor,
    offs: Union[trt.ITensor, torch.Tensor],
) -> trt.ITensor:
    # Imported here because it needs Triton.
    from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

    offs = get_trt_tensor(ctx, offs, f"{name}_offs")
    # The kernel is compiled for mat2's group count and K. It would read the wrong
    # number of offsets, or read mat1's rows at the wrong stride.
    groups, k, _ = mat2.shape
    if tuple(offs.shape) != (groups,):
        raise ValueError(
            f"grouped_mm: offs must have shape ({groups},), one offset per group of "
            f"mat2, but has shape {tuple(offs.shape)}"
        )
    if len(mat1.shape) != 2 or mat1.shape[1] != k:
        raise ValueError(
            f"grouped_mm: mat1 must have shape (rows, {k}), with the K of mat2, but "
            f"has shape {tuple(mat1.shape)}"
        )
    plugin = _grouped_mm_kernel.plugin()
    layer = ctx.net.add_plugin(plugin(mat1, mat2, offs), aot=True)
    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)
