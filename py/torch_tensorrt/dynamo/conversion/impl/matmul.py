# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Optional

import tensorrt as trt
import torch
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt import _enums
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    broadcast,
    cast_trt_tensor,
    get_trt_tensor,
    set_layer_name,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)


def matrix_multiply(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    input_matrix_op: trt.MatrixOperation = trt.MatrixOperation.NONE,
    other_matrix_op: trt.MatrixOperation = trt.MatrixOperation.NONE,
    result_dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    """Multiply two matrices. ``result_dtype`` is the dtype of the product in the graph,
    which an integer multiply wraps to."""
    if not isinstance(input, trt.ITensor):
        input = get_trt_tensor(ctx, input, f"{name}_input")
    if not isinstance(other, trt.ITensor):
        dtype = _enums.dtype._from(input.dtype).to(torch.dtype)
        # An int32 engine tensor can hold an int64 value, such as an argmax, so an
        # int64 constant is not cut to int32.
        if input.dtype == trt.int32 and torch.as_tensor(other).dtype == torch.int64:
            dtype = torch.int64
        other = get_trt_tensor(ctx, other, f"{name}_other", dtype=dtype)

    preset_diff = 0

    if len(input.shape) == 1:
        preset_diff -= 1
        input_matrix_op = trt.MatrixOperation.VECTOR

    if len(other.shape) == 1:
        preset_diff += 1
        other_matrix_op = trt.MatrixOperation.VECTOR

    input, other = broadcast(
        ctx, input, other, f"{name}_input", f"{name}_other", preset_diff
    )
    # The int64 products take one more dim, and TensorRT allows at most 8, so
    # gemm_capability_validator leaves a rank-8 integer multiply to PyTorch.
    if (
        all(value.dtype in (trt.int32, trt.int64) for value in (input, other))
        and max(len(input.shape), len(other.shape)) < 8
    ):
        return _integer_matrix_multiply(
            ctx,
            target,
            source_ir,
            name,
            input,
            other,
            input_matrix_op,
            other_matrix_op,
            result_dtype,
        )

    # Get the original input dtype
    input_dtype = _enums.dtype._from(input.dtype).to(torch.dtype)

    if (
        ctx.net.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        and ctx.compilation_settings.use_fp32_acc
        and input_dtype == torch.float16
    ):
        input = cast_trt_tensor(ctx, input, torch.float32, f"{name}_input_casted")
        other = cast_trt_tensor(ctx, other, torch.float32, f"{name}_other_casted")

    matmul_layer = ctx.net.add_matrix_multiply(
        input, input_matrix_op, other, other_matrix_op
    )
    matmul_output = matmul_layer.get_output(0)

    if (
        ctx.net.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        and ctx.compilation_settings.use_fp32_acc
        and input_dtype == torch.float16
    ):
        matmul_output = cast_trt_tensor(
            ctx, matmul_output, input_dtype, f"{name}_output_casted"
        )

    set_layer_name(matmul_layer, target, name, source_ir)
    return matmul_output


def _integer_matrix_multiply(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    input_matrix_op: trt.MatrixOperation,
    other_matrix_op: trt.MatrixOperation,
    result_dtype: Optional[torch.dtype],
) -> TRTTensor:
    """Multiply integer matrices exactly, as int64 products summed over the inner dim.

    TensorRT matrix multiply takes no int32 or int64, and float32 or TF32 would round
    them. This is tens of times slower than a float32 matrix multiply, and memory stays
    low only when TensorRT fuses the multiply and the sum, see the mixed precision user
    guide.
    The products tensor has batch x M x K x N elements, with the batch dims broadcast,
    which TensorRT allows only up to 2**40, so gemm_capability_validator leaves a
    larger multiply to PyTorch, up to the upper bound of each dynamic size.
    """

    _LOGGER.warning(
        f"{name} multiplies integer matrices exactly, which is much slower than a float "
        "multiply. See Integer Matrix Multiply in the mixed precision guide for a fast "
        "float32 multiply when the values are small."
    )

    def as_matrix(value: TRTTensor, op: trt.MatrixOperation, side: str) -> TRTTensor:
        value = cast_trt_tensor(ctx, value, trt.int64, f"{name}_{side}_int64")
        rank = len(value.shape)
        if op == trt.MatrixOperation.VECTOR:
            # A vector on the left is one row, a vector on the right is one column.
            dim = rank - 1 if side == "input" else rank
            return impl.unsqueeze.unsqueeze(
                ctx, target, source_ir, f"{name}_{side}_matrix", value, dim
            )
        if op == trt.MatrixOperation.TRANSPOSE:
            permutation = list(range(rank))
            permutation[-2:] = [rank - 1, rank - 2]
            return impl.permutation.permute(
                ctx, target, source_ir, f"{name}_{side}_transpose", value, permutation
            )
        return value

    lhs = as_matrix(input, input_matrix_op, "input")
    rhs = as_matrix(other, other_matrix_op, "other")
    rank = len(lhs.shape)
    lhs = impl.unsqueeze.unsqueeze(ctx, target, source_ir, f"{name}_lhs", lhs, rank)
    rhs = impl.unsqueeze.unsqueeze(ctx, target, source_ir, f"{name}_rhs", rhs, rank - 2)
    products = impl.elementwise.mul(
        ctx, target, source_ir, f"{name}_products", lhs, rhs
    )
    output = impl.reduce.sum(
        ctx, target, source_ir, f"{name}_sum", products, rank - 1, False
    )
    if other_matrix_op == trt.MatrixOperation.VECTOR:
        output = impl.squeeze.squeeze(
            ctx, target, source_ir, f"{name}_other_vector", output, -1
        )
    if input_matrix_op == trt.MatrixOperation.VECTOR:
        output = impl.squeeze.squeeze(
            ctx,
            target,
            source_ir,
            f"{name}_input_vector",
            output,
            -1 if other_matrix_op == trt.MatrixOperation.VECTOR else -2,
        )

    # An int32 engine tensor can hold an int64 value, such as an argmax, so the graph's
    # result dtype comes first. A cast of int64 products to int32 wraps like PyTorch.
    if result_dtype == torch.int32 or (
        result_dtype is None and input.dtype == other.dtype == trt.int32
    ):
        output = cast_trt_tensor(ctx, output, trt.int32, f"{name}_int32")
    return output
