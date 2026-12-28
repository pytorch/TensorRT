# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import operator
import warnings
from typing import Any, Callable, Dict, Optional, Tuple, Union

import tensorrt as trt
import torch
from torch.fx.node import Target
from torch_tensorrt import _enums
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    broadcast,
    broadcast_to_same_shape,
    cast_trt_tensor,
    get_trt_tensor,
    has_dynamic_shape,
    set_layer_name,
    to_torch,
)
from torch_tensorrt.dynamo.types import TRTDataType, TRTElementWiseOp, TRTTensor

logger = logging.getLogger(__name__)


_PYTHON_FOLD_OPS: Dict[TRTElementWiseOp, Callable[[Any, Any], Any]] = {
    trt.ElementWiseOperation.SUM: operator.add,
    trt.ElementWiseOperation.PROD: operator.mul,
    trt.ElementWiseOperation.SUB: operator.sub,
    trt.ElementWiseOperation.DIV: operator.truediv,
    trt.ElementWiseOperation.POW: operator.pow,
    trt.ElementWiseOperation.FLOOR_DIV: operator.floordiv,
    trt.ElementWiseOperation.EQUAL: operator.eq,
    trt.ElementWiseOperation.GREATER: operator.gt,
    trt.ElementWiseOperation.LESS: operator.lt,
    trt.ElementWiseOperation.MAX: max,
    trt.ElementWiseOperation.MIN: min,
    trt.ElementWiseOperation.AND: lambda a, b: bool(a) and bool(b),
    trt.ElementWiseOperation.OR: lambda a, b: bool(a) or bool(b),
    trt.ElementWiseOperation.XOR: lambda a, b: bool(a) != bool(b),
}

_TORCH_FOLD_OPS: Dict[TRTElementWiseOp, Callable[[Any, Any], Any]] = {
    trt.ElementWiseOperation.MAX: torch.maximum,
    trt.ElementWiseOperation.MIN: torch.minimum,
    trt.ElementWiseOperation.AND: torch.logical_and,
    trt.ElementWiseOperation.OR: torch.logical_or,
    trt.ElementWiseOperation.XOR: torch.logical_xor,
}


def _fold_constants(
    trt_op: TRTElementWiseOp,
    lhs_val: Any,
    rhs_val: Any,
) -> Any:
    """Fold constants without changing scalar promotion or tensor rank."""
    if trt_op not in _PYTHON_FOLD_OPS:
        raise RuntimeError(f"{trt_op} is not supported yet!")
    lhs_is_scalar = isinstance(lhs_val, (int, float, bool))
    rhs_is_scalar = isinstance(rhs_val, (int, float, bool))
    if trt_op in _TORCH_FOLD_OPS and not (lhs_is_scalar and rhs_is_scalar):
        # Convert only for these operations, so NumPy arithmetic keeps NumPy dtypes
        # (int64 / int64 is float64 in NumPy but float32 in PyTorch).
        if not lhs_is_scalar:
            lhs_val = torch.as_tensor(lhs_val)
        if not rhs_is_scalar:
            rhs_val = torch.as_tensor(rhs_val)
        # result_type gives the dtype eager would use, including weak promotion when one
        # side is a Python scalar (a float scalar keeps a float16 tensor at float16).
        dtype = torch.result_type(lhs_val, rhs_val)
        return _TORCH_FOLD_OPS[trt_op](
            torch.as_tensor(lhs_val, dtype=dtype), torch.as_tensor(rhs_val, dtype=dtype)
        )
    return _PYTHON_FOLD_OPS[trt_op](lhs_val, rhs_val)


def _python_int_as_0d(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    value: TRTTensor,
    other: TRTTensor,
) -> TRTTensor:
    if (
        value not in ctx.python_ints
        or len(other.shape) != 0
        or tuple(value.shape) != (1,)
    ):
        return value
    layer = ctx.net.add_shuffle(value)
    layer.reshape_dims = ()
    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def python_ints_as_0d(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Any,
    rhs_val: Any,
) -> Tuple[Any, Any]:
    """A Python int that the graph computes, such as a size read from a dynamic shape,
    comes as a tensor of shape (1,). Next to a 0-d tensor it becomes 0-d, as in PyTorch.
    A converter that builds layers from its operands before the elementwise layer calls
    this first, because the tensors those layers make are not known to hold the int."""
    if isinstance(lhs_val, TRTTensor) and isinstance(rhs_val, TRTTensor):
        lhs_val = _python_int_as_0d(
            ctx, target, source_ir, f"{name}_lhs_0d", lhs_val, rhs_val
        )
        rhs_val = _python_int_as_0d(
            ctx, target, source_ir, f"{name}_rhs_0d", rhs_val, lhs_val
        )
    return lhs_val, rhs_val


def convert_binary_elementwise(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    op_type: trt.ElementWiseOperation,
    lhs_val: Union[int, float, bool, TRTTensor, torch.Tensor],
    rhs_val: Union[int, float, bool, TRTTensor, torch.Tensor],
) -> TRTTensor:
    """
    This function adds a TensorRT elementwise layer. We allow both operands to be
    constant (not a trt tensor) because in implicit batch dimension mode, we could
    introduce constant via .size() op. Other scenario should be const folded first.
    If any operand is not a trt tensor, we make it a trt constant layer while preserve
    its dtype. Then we broadcast these two inputs to have the same number of dimensions.
    We also promote the types of the two tensors to avoid dtype errors in TRT.

    Limitation:
        If we are using implicit batch dim mode, the operand that is not a trt
    tensor are not allowed to have larger ranks than the trt tensor operand.

    Args:
        ctx (ConversionContext): TensorRT ConversionContext object.
        target (Target): Target of fx node.
        source_ir (SourceIR): The IR that is calling the function.
        name (str): The name we want to assign to the created TensorRT layer.
        lhs_val (TRTTensor): Left operand of the binary operation. Could
            be a TensorRT tensor, a PyTorch tensor or a simple value.
        rhs_val (TRTTensor): Right operand of the binary operation. Similar
            to lhs_val.
        op_type (trt.ElementWiseOperation): Type of the TensorRT elementwise binary operation.

    Returns:
        The output of TensorRT Elementwise layer.
    """
    lhs_dtype = None
    rhs_dtype = None
    is_lhs_trt_tensor = False
    is_rhs_trt_tensor = False

    if isinstance(lhs_val, TRTTensor):
        lhs_dtype = lhs_val.dtype
        is_lhs_trt_tensor = True
    if isinstance(rhs_val, TRTTensor):
        rhs_dtype = rhs_val.dtype
        is_rhs_trt_tensor = True

    if not is_lhs_trt_tensor and not is_rhs_trt_tensor:
        warnings.warn(
            f"Both operands of the binary elementwise op {name} "
            "are constant. In this case, please consider constant fold the model first."
        )
        return _fold_constants(op_type, lhs_val, rhs_val)

    # TensorRT takes an INT8 constant only as quantized data, so int8 constants (and
    # Python ints next to an int8 tensor) become int32 ones, and an int8 result made
    # from one does not wrap around as in PyTorch until it is cast back to int8 at a
    # graph output.
    output = getattr(ctx.current_node, "meta", {}).get("val")
    if getattr(output, "dtype", None) == torch.int8 and any(
        (isinstance(v, torch.Tensor) and v.dtype == torch.int8)
        or (isinstance(v, int) and not isinstance(v, bool))
        for v in (lhs_val, rhs_val)
    ):
        logger.warning(
            f"{name} computes an int8 result from an int8 constant in int32, so int8 "
            "overflow does not wrap around as it does in PyTorch when the result feeds "
            "other ops in the engine. An int8 graph output is cast back to int8 and wraps."
        )

    # PyTorch on a GPU computes these ops of a 16-bit tensor and a number in float32.
    # That costs two casts, so it is for numbers that are infinite only in 16 bits.
    tensor: TRTTensor = lhs_val if is_lhs_trt_tensor else rhs_val
    number = rhs_val if is_lhs_trt_tensor else lhs_val
    ops = {
        trt.ElementWiseOperation.SUM,
        trt.ElementWiseOperation.SUB,
        trt.ElementWiseOperation.PROD,
    }
    if is_lhs_trt_tensor:  # In number / tensor, PyTorch rounds the number first.
        ops |= {trt.ElementWiseOperation.DIV, trt.ElementWiseOperation.FLOOR_DIV}
    too_large = (
        op_type in ops
        and tensor.dtype in (trt.float16, trt.bfloat16)
        and isinstance(number, (float, int))
        and abs(to_torch(float(number), trt.float32).tolist()[0]) < float("inf")
        and abs(to_torch(float(number), tensor.dtype).tolist()[0]) == float("inf")
    )
    if too_large and ctx.compilation_settings.immutable_weights:
        wide = cast_trt_tensor(
            ctx, tensor, trt.float32, f"{name}_cast_tensor", target, source_ir
        )
        args = (wide, float(number)) if is_lhs_trt_tensor else (float(number), wide)
        out = convert_binary_elementwise(ctx, target, source_ir, name, op_type, *args)
        name = f"{name}_cast_output"
        return cast_trt_tensor(ctx, out, tensor.dtype, name, target, source_ir)
    if too_large:  # A refit can change the number but not the layers.
        logger.warning(
            f"{name}: {number} does not fit {tensor.dtype}, so this refittable engine "
            "computes with inf. Compile with immutable_weights=True, try "
            "use_fp32_pointwise=True, or cast the tensor to float32."
        )

    # Wrap Python scalars using PyTorch's weak scalar-promotion rules. This
    # preserves low-precision floating-point tensors while allowing mixed
    # integer/float and bool/numeric expressions to promote when required.
    def _scalar_wrap_dtype(
        tensor_dtype: TRTDataType, scalar: Union[float, int, bool]
    ) -> TRTDataType:
        torch_tensor_dtype = _enums.dtype._from(tensor_dtype).to(torch.dtype)
        promoted = torch.result_type(torch.empty([1], dtype=torch_tensor_dtype), scalar)
        return _enums.dtype._from(promoted).to(trt.DataType)

    # A scalar next to a 0-d tensor stays 0-d, or the result would gain a dim.
    if isinstance(lhs_val, TRTTensor) and isinstance(rhs_val, (float, int, bool)):
        dtype = _scalar_wrap_dtype(lhs_dtype, rhs_val)
        rhs_val = (
            get_trt_tensor(ctx, rhs_val, f"{name}_rhs", dtype, min_rank=0)
            if len(lhs_val.shape) == 0
            else to_torch(rhs_val, dtype=dtype)
        )
    if isinstance(rhs_val, TRTTensor) and isinstance(lhs_val, (float, int, bool)):
        dtype = _scalar_wrap_dtype(rhs_dtype, lhs_val)
        lhs_val = (
            get_trt_tensor(ctx, lhs_val, f"{name}_lhs", dtype, min_rank=0)
            if len(rhs_val.shape) == 0
            else to_torch(lhs_val, dtype=dtype)
        )
    lhs_val = get_trt_tensor(ctx, lhs_val, f"{name}_lhs", lhs_dtype)
    rhs_val = get_trt_tensor(ctx, rhs_val, f"{name}_rhs", rhs_dtype)
    lhs_val, rhs_val = python_ints_as_0d(ctx, target, source_ir, name, lhs_val, rhs_val)

    # Match PyTorch's actual elementwise dtype rules, which use the weak
    # ZeroDim promotion rule (0-dim fp32 * Nd fp16 -> fp16, not fp32).
    # torch.promote_types is the strong rule and gives the wrong answer
    # whenever one operand is a 0-dim tensor of a higher-precision dtype.
    lhs_torch_dtype = _enums.dtype._from(lhs_val.dtype).to(torch.dtype)
    rhs_torch_dtype = _enums.dtype._from(rhs_val.dtype).to(torch.dtype)
    promoted_type = _enums.dtype._from(
        torch.result_type(
            torch.empty([1] * len(lhs_val.shape), dtype=lhs_torch_dtype),
            torch.empty([1] * len(rhs_val.shape), dtype=rhs_torch_dtype),
        )
    )
    trt_promoted_type = promoted_type.to(trt.DataType)

    # PyTorch keeps these results bool, so True + True is True, not 2. They compute in
    # int32 below and are cast back.
    bool_result = trt_promoted_type == trt.DataType.BOOL and op_type in (
        trt.ElementWiseOperation.SUM,
        trt.ElementWiseOperation.PROD,
        trt.ElementWiseOperation.MAX,
        trt.ElementWiseOperation.MIN,
    )
    # TensorRT's elementwise layer only accepts bool operands for genuine
    # boolean logic ops (AND/OR/XOR). Two bool operands (e.g. mask * mask)
    # correctly promote to bool by PyTorch's own rules, but every other op
    # (PROD, SUM, comparisons, ...) rejects bool inputs outright -- fall
    # back to a numeric type first, matching how PyTorch eager already
    # treats e.g. bool_tensor * bool_tensor as numeric under the hood.
    if trt_promoted_type == trt.DataType.BOOL and op_type not in (
        trt.ElementWiseOperation.AND,
        trt.ElementWiseOperation.OR,
        trt.ElementWiseOperation.XOR,
    ):
        trt_promoted_type = _enums.dtype._from(torch.int32).to(trt.DataType)

    # PyTorch computes a 16-bit float tensor with a Python float in float32 and rounds only
    # the result. Do the same for a value the graph computes as a Python float, such as a
    # quotient of dynamic sizes, so one above the float16 range still gives finite values.
    # Comparisons are the exception: PyTorch compares in the tensor's type.
    compute_type = trt_promoted_type
    if (
        trt_promoted_type in (trt.DataType.HALF, trt.DataType.BF16)
        and op_type
        not in (
            trt.ElementWiseOperation.EQUAL,
            trt.ElementWiseOperation.GREATER,
            trt.ElementWiseOperation.LESS,
        )
        and (lhs_val in ctx.python_floats or rhs_val in ctx.python_floats)
    ):
        compute_type = trt.DataType.FLOAT

    if compute_type != lhs_val.dtype:
        lhs_val = cast_trt_tensor(
            ctx, lhs_val, compute_type, f"{name}_cast_lhs_val", target, source_ir
        )
    if compute_type != rhs_val.dtype:
        rhs_val = cast_trt_tensor(
            ctx, rhs_val, compute_type, f"{name}_cast_rhs_val", target, source_ir
        )

    if len(lhs_val.shape) == len(rhs_val.shape) and all(
        a == b or a == 1 or b == 1 for a, b in zip(lhs_val.shape, rhs_val.shape)
    ):
        logger.info(f"skip broadcast for {name}")
    elif has_dynamic_shape(lhs_val.shape) or has_dynamic_shape(rhs_val.shape):
        lhs_val, rhs_val = broadcast(
            ctx, lhs_val, rhs_val, f"{name}_broadcast_lhs", f"{name}_broadcast_rhs"
        )
    else:
        lhs_val, rhs_val = broadcast_to_same_shape(
            ctx, target, source_ir, f"{name}_broadcast_to_same_shape", lhs_val, rhs_val
        )

    layer = ctx.net.add_elementwise(lhs_val, rhs_val, op_type)
    set_layer_name(layer, target, name, source_ir)
    output = layer.get_output(0)
    if output.dtype == compute_type != trt_promoted_type:
        output = cast_trt_tensor(
            ctx, output, trt_promoted_type, f"{name}_cast_output", target, source_ir
        )
    if bool_result:
        output = cast_trt_tensor(
            ctx, output, trt.bool, f"{name}_cast_bool", target, source_ir
        )
    kind: str = str(target.__name__) if callable(target) else target
    output.name = output.name + "_" + kind
    return output
