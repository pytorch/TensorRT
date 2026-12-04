# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Optional, Union

import numpy as np
import tensorrt as trt
import torch
import torch_tensorrt.dynamo.conversion.impl as impl
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt import _enums
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    broadcast,
    cast_int_or_float_to_bool,
    cast_trt_tensor,
    get_trt_tensor,
    has_dynamic_shape,
    set_layer_name,
)
from torch_tensorrt.dynamo.conversion.impl.elementwise.base import (
    convert_binary_elementwise,
    python_ints_as_0d,
)
from torch_tensorrt.dynamo.conversion.impl.unary import atan, sign
from torch_tensorrt.dynamo.conversion.impl.unary.base import convert_unary

_LOGGER = logging.getLogger(__name__)


def _input_made_by(
    node: Optional[torch.fx.Node], target: Target
) -> Optional[torch.fx.Node]:
    """The first input of ``node``, if an op ``target`` makes it."""
    arg = node.args[0] if node is not None and node.args else None
    return arg if isinstance(arg, torch.fx.Node) and arg.target == target else None


def _is_low_precision_norm(node: Optional[torch.fx.Node]) -> bool:
    """Whether the first input of ``node`` is sum(pow(x.to(dtype), 2)) with ``x``
    float16 or bfloat16. PyTorch computes the vector norm of such a tensor as the power
    of 0.5 of this sum, with dtype float32."""
    total = _input_made_by(node, torch.ops.aten.sum.dim_IntList)
    square = _input_made_by(total, torch.ops.aten.pow.Tensor_Scalar)
    cast = _input_made_by(square, torch.ops.aten._to_copy.default)
    if square is None or cast is None or square.args[1] != 2:
        return False
    source = cast.args[0]
    value = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
    return isinstance(value, torch.Tensor) and value.dtype in (
        torch.float16,
        torch.bfloat16,
    )


def trunc_div(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    output_dtype: Optional[torch.dtype] = None,
    divisor_is_cpu_scalar: bool = False,
) -> TRTTensor:
    """
    Perform trunc divide on Tensor, result of divide will be round toward zero.
    This means for positive number, it will be floor round; for negative number,
    it will be ceil round. Example: [2.1, 0.8, -3.2] -> [2, 0, -3].

    Args:
        ctx: ConversionContext.
        target: node target
        source_ir (SourceIR): Source IR calling the function.
        name: namespace for the op
        input: dividend.
        other: divisor.
        output_dtype: the graph's dtype of an integer result, which can be int64
            while the engine holds an operand in int32. Defaults to the promoted
            dtype.
        divisor_is_cpu_scalar: whether the divisor is a 0-d tensor on the CPU,
            which PyTorch divides by as by a number.

    Returns:
        A TensorRT tensor represent the result of trunc divide.
    """
    result_dtype = _result_dtype(ctx, input, other)
    # A number the graph computes, such as a dynamic size, comes as a tensor. PyTorch
    # also divides by a 0-d tensor on the CPU, such as torch.tensor(7.0) made in
    # forward, as by a number, also when it is an engine input.
    other_is_number = (
        isinstance(other, (int, float))
        or (
            isinstance(other, TRTTensor)
            and (other in ctx.python_ints or other in ctx.python_floats)
        )
        or divisor_is_cpu_scalar
    )
    input, other = python_ints_as_0d(ctx, target, source_ir, name, input, other)
    half_dtype = None
    if result_dtype is not None and result_dtype.is_floating_point:
        if (
            result_dtype == torch.float64
            and not ctx.compilation_settings.truncate_double
        ):
            raise ValueError(
                "TensorRT does not support float64 (double) precision. To resolve this, please set truncate_double=True in your compilation settings and re-run the model."
            )
        # PyTorch divides in the promoted float dtype. A float16 or bfloat16 tensor
        # divided by a number is computed in float32 and only the result is rounded, so
        # 3590 / 7 is 512 and not 513.
        calc_dtype = torch.float32
        if result_dtype in (torch.float16, torch.bfloat16):
            if other_is_number:
                half_dtype = result_dtype
            else:
                calc_dtype = result_dtype
        input = _as_dtype(ctx, input, calc_dtype, f"{name}_input_float")
        other = _as_dtype(ctx, other, calc_dtype, f"{name}_other_float")
    elif result_dtype is not None:
        # PyTorch divides a bool tensor as an integer of the promoted dtype: int64 next
        # to a number, so a quotient times 10**12 does not wrap, and int32 next to an
        # int32 tensor. An int32 engine tensor can hold an int64 argmax, so the graph's
        # dtype comes first.
        int_dtype = output_dtype
        if int_dtype not in (torch.int32, torch.int64):
            int_dtype = torch.int64 if result_dtype == torch.bool else result_dtype
        if int_dtype in (torch.int32, torch.int64):
            # TensorRT's DIV truncates integers toward zero, with no ABS to overflow at
            # the integer minimum. An int32 DIV builds several times slower than an
            # int64 one, which gives the same quotient. Casting to the result dtype
            # first wraps an int64 0-d divisor to int32, as PyTorch does.
            input, other = (
                _as_dtype(
                    ctx,
                    _as_dtype(ctx, value, int_dtype, f"{name}_{label}_result"),
                    torch.int64,
                    f"{name}_{label}_int64",
                )
                for value, label in ((input, "input"), (other, "other"))
            )
            quotient = convert_binary_elementwise(
                ctx,
                target,
                source_ir,
                f"{name}_output",
                trt.ElementWiseOperation.DIV,
                input,
                other,
            )
            if int_dtype == torch.int64:
                return quotient
            return cast_trt_tensor(ctx, quotient, trt.int32, f"{name}_output_int32")

    # The dtype checks below read both operands as ITensors. A scalar is 0-d next to a
    # 0-d tensor, so the result does not gain a dim, and 1-d otherwise, so a size of
    # shape (1,) keeps its shape.
    if not isinstance(input, trt.tensorrt.ITensor):
        input = get_trt_tensor(
            ctx, input, f"{name}_input", min_rank=0 if len(other.shape) == 0 else 1
        )
    if not isinstance(other, trt.tensorrt.ITensor):
        other = get_trt_tensor(
            ctx,
            other,
            f"{name}_other",
            dtype=_enums.dtype._from(input.dtype).to(torch.dtype),
            min_rank=0 if len(input.shape) == 0 else 1,
        )

    if not any(
        _enums.dtype._from(value.dtype).to(torch.dtype).is_floating_point
        for value in (input, other)
    ):
        return convert_binary_elementwise(
            ctx,
            target,
            source_ir,
            f"{name}_output",
            trt.ElementWiseOperation.DIV,
            input,
            other,
        )

    # Rounding the quotient itself toward zero keeps its sign, also for a quotient that
    # rounds to -0.0 and for the infinity a 0 divisor gives.
    quotient = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_quotient",
        trt.ElementWiseOperation.DIV,
        input,
        other,
    )
    floor = convert_unary(
        ctx, target, source_ir, f"{name}_floor", trt.UnaryOperation.FLOOR, quotient
    )
    ceil = convert_unary(
        ctx, target, source_ir, f"{name}_ceil", trt.UnaryOperation.CEIL, quotient
    )
    negative = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_negative",
        trt.ElementWiseOperation.LESS,
        quotient,
        0,
    )
    layer = ctx.net.add_select(negative, ceil, floor)
    set_layer_name(layer, target, f"{name}_output", source_ir)
    if half_dtype is not None:
        return cast_trt_tensor(
            ctx, layer.get_output(0), half_dtype, f"{name}_output_half"
        )
    return layer.get_output(0)


def rsqrt(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
) -> TRTTensor:
    if (isinstance(input, TRTTensor)) and (
        input.dtype in (trt.bool, trt.int8, trt.int32, trt.int64)
    ):
        input = cast_trt_tensor(ctx, input, trt.float32, f"{name}_cast")
    sqrt_trt_output = convert_unary(
        ctx,
        target,
        source_ir,
        f"{name}_sqrt",
        trt.UnaryOperation.SQRT,
        input,
    )

    output = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_output",
        trt.ElementWiseOperation.DIV,
        1,
        sqrt_trt_output,
    )

    return output


def fmod(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    output_dtype: Optional[torch.dtype] = None,
    divisor_is_cpu_scalar: bool = False,
) -> TRTTensor:
    """fmod as input - trunc(input / other) * other.

    For floats this is not exact like PyTorch's fmod: float32 rounds the quotient past
    2**24, and TensorRT may round the product before the subtraction, so the result can
    be off by the rounding of trunc(input / other) * other. fmod(825730212560896, 0.7)
    gives -26203216 instead of 0.454. output_dtype and divisor_is_cpu_scalar are as in
    trunc_div.
    """
    result_dtype = _result_dtype(ctx, input, other)
    input, other = python_ints_as_0d(ctx, target, source_ir, name, input, other)
    if result_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return _fmod(
            ctx,
            target,
            source_ir,
            name,
            input,
            other,
            output_dtype,
            divisor_is_cpu_scalar,
        )
    # PyTorch casts both operands to the promoted float dtype, so a float16 divisor of
    # 0.7 is rounded first, and computes float16 and bfloat16 in float32 and rounds only
    # the result.
    input, other = (
        _as_dtype(
            ctx,
            _as_dtype(ctx, value, result_dtype, f"{name}_{label}"),
            torch.float32,
            f"{name}_{label}_float32",
        )
        for value, label in ((input, "input"), (other, "other"))
    )
    output = _fmod(
        ctx,
        target,
        source_ir,
        name,
        input,
        other,
        output_dtype,
        divisor_is_cpu_scalar,
    )
    if result_dtype == torch.float32:
        return output
    return cast_trt_tensor(
        ctx,
        output,
        _enums.dtype._from(result_dtype).to(trt.DataType),
        f"{name}_output_half",
    )


def _fmod(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    output_dtype: Optional[torch.dtype],
    divisor_is_cpu_scalar: bool,
) -> TRTTensor:
    # NOTE: TRT doesnt currently implement fmod so we need multiple operations to perform it
    trunc_div_value = trunc_div(
        ctx,
        target,
        source_ir,
        name + "_trunc_div",
        input,
        other,
        output_dtype,
        divisor_is_cpu_scalar,
    )
    prod_value = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        name + "_prod",
        trt.ElementWiseOperation.PROD,
        trunc_div_value,
        other,
    )
    sub_value = convert_binary_elementwise(
        ctx,
        target,
        SourceIR.ACC,
        name + "_sub",
        trt.ElementWiseOperation.SUB,
        input,
        prod_value,
    )
    if sub_value.dtype not in (trt.float32, trt.float16, trt.bfloat16):
        return sub_value

    # trunc_div rounds input / other before truncating it, so a quotient just below a
    # whole number comes out one too large and the result takes the sign opposite to
    # input: fmod(4.2, 1.4) gave -1.2e-07 instead of 1.4. Add |other| back in that case.
    dtype = _enums.dtype._from(sub_value.dtype).to(torch.dtype)
    input = get_trt_tensor(ctx, input, f"{name}_input_tensor", dtype=dtype, min_rank=0)
    other = get_trt_tensor(ctx, other, f"{name}_other_tensor", dtype=dtype, min_rank=0)
    input_sign = sign(ctx, target, source_ir, f"{name}_input_sign", input)
    sub_sign = sign(ctx, target, source_ir, f"{name}_sub_sign", sub_value)
    signs = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_signs",
        trt.ElementWiseOperation.PROD,
        input_sign,
        sub_sign,
    )
    overshoot = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_overshoot",
        trt.ElementWiseOperation.LESS,
        signs,
        0,
    )
    abs_other = convert_unary(
        ctx, target, source_ir, f"{name}_abs_other", trt.UnaryOperation.ABS, other
    )
    step = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_step",
        trt.ElementWiseOperation.PROD,
        input_sign,
        abs_other,
    )
    corrected = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_corrected",
        trt.ElementWiseOperation.SUM,
        sub_value,
        step,
    )
    output = impl.condition.where(
        ctx, target, source_ir, f"{name}_where", corrected, sub_value, overshoot
    )
    # x / inf truncates to 0 and 0 * inf is NaN, but fmod(x, inf) is x. For a finite
    # other a quotient of 0 gives input anyway.
    output = impl.condition.where(
        ctx,
        target,
        source_ir,
        f"{name}_infinite_other",
        input,
        output,
        eq(ctx, target, source_ir, f"{name}_quotient_zero", trunc_div_value, 0),
    )
    # A zero result takes the sign of input, as in PyTorch: fmod(-4.0, 2.0) is -0.0,
    # while input - quotient * other gives +0.0.
    zero = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_zero",
        trt.ElementWiseOperation.EQUAL,
        output,
        0,
    )
    signed_zero = convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        f"{name}_signed_zero",
        trt.ElementWiseOperation.PROD,
        input,
        0,
    )
    return impl.condition.where(
        ctx, target, source_ir, f"{name}_zero_sign", signed_zero, output, zero
    )


def remainder(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
    output_dtype: Optional[torch.dtype] = None,
    divisor_is_cpu_scalar: bool = False,
) -> TRTTensor:
    """remainder as fmod with the sign of other.

    Like fmod, it is not exact past quotients of 2**24. It stays between 0 and other up
    to quotients of about 2**48 in float32. output_dtype and divisor_is_cpu_scalar are
    as in trunc_div.
    """
    input, other = python_ints_as_0d(ctx, target, source_ir, name, input, other)
    mod = fmod(
        ctx,
        target,
        source_ir,
        f"{name}_fmod",
        input,
        other,
        output_dtype,
        divisor_is_cpu_scalar,
    )
    other = cast_trt_tensor(
        ctx,
        get_trt_tensor(
            ctx,
            other,
            f"{name}_other_tensor",
            dtype=_enums.dtype._from(mod.dtype).to(torch.dtype),
            min_rank=0,
        ),
        mod.dtype,
        f"{name}_other_cast",
    )
    if mod.dtype in (trt.float32, trt.float16, trt.bfloat16):
        # Past quotients of 2**24 fmod is not exact and can give more than |other|.
        # There fmod of mod + other brings it back below |other|, with the sign of a zero
        # result taken from input.
        input = get_trt_tensor(
            ctx,
            input,
            f"{name}_input_tensor",
            dtype=_enums.dtype._from(mod.dtype).to(torch.dtype),
            min_rank=0,
        )
        again = fmod(
            ctx,
            target,
            source_ir,
            f"{name}_fmod_again",
            add(ctx, target, source_ir, f"{name}_add_again", mod, other),
            other,
            output_dtype,
            divisor_is_cpu_scalar,
        )
        again = impl.condition.where(
            ctx,
            target,
            source_ir,
            f"{name}_again_zero_sign",
            mul(
                ctx,
                target,
                source_ir,
                f"{name}_signed_zero",
                cast_trt_tensor(ctx, input, mod.dtype, f"{name}_input_cast"),
                0.0,
            ),
            again,
            eq(ctx, target, source_ir, f"{name}_again_zero", again, 0),
        )
        mod = impl.condition.where(
            ctx,
            target,
            source_ir,
            f"{name}_reduced",
            again,
            mod,
            ge(
                ctx,
                target,
                source_ir,
                f"{name}_big",
                impl.unary.abs(
                    ctx,
                    target,
                    source_ir,
                    f"{name}_quotient_abs",
                    div(
                        ctx,
                        target,
                        source_ir,
                        f"{name}_quotient",
                        cast_trt_tensor(ctx, input, trt.float32, f"{name}_input_f32"),
                        cast_trt_tensor(ctx, other, trt.float32, f"{name}_other_f32"),
                    ),
                ),
                2.0**24,
            ),
        )
    # As in PyTorch, add other once to a nonzero fmod whose sign differs from it. Taking
    # fmod of that sum instead turns -1e-30 % 0.7 into 0 and not 0.7.
    signs_differ = logical_xor(
        ctx,
        target,
        source_ir,
        f"{name}_signs_differ",
        lt(ctx, target, source_ir, f"{name}_mod_negative", mod, 0),
        lt(ctx, target, source_ir, f"{name}_other_negative", other, 0),
    )
    step = logical_and(
        ctx,
        target,
        source_ir,
        f"{name}_step",
        signs_differ,
        ne(ctx, target, source_ir, f"{name}_mod_nonzero", mod, 0),
    )
    return impl.condition.where(
        ctx,
        target,
        source_ir,
        f"{name}_where",
        add(ctx, target, source_ir, f"{name}_add", mod, other),
        mod,
        step,
    )


def _result_dtype(
    ctx: ConversionContext,
    input: Union[TRTTensor, torch.Tensor, np.ndarray, int, float],
    other: Union[TRTTensor, torch.Tensor, np.ndarray, int, float],
) -> Optional[torch.dtype]:
    """The dtype PyTorch's type promotion gives ``input`` and ``other``, or None if
    neither is a tensor."""

    def promotes_like(
        value: Union[TRTTensor, torch.Tensor, np.ndarray, int, float],
    ) -> Union[torch.Tensor, int, float]:
        if isinstance(value, TRTTensor):
            # A number the graph computes, such as a dynamic size or a size divided by
            # 7, promotes as a number, also next to a 0-d tensor.
            if value in ctx.python_ints:
                return 0
            if value in ctx.python_floats:
                return 0.0
            dtype = _enums.dtype._from(value.dtype).to(torch.dtype)
            return torch.empty((1,) * len(value.shape), dtype=dtype)
        if isinstance(value, (torch.Tensor, np.ndarray)):
            value = torch.as_tensor(value)
            return torch.empty((1,) * value.ndim, dtype=value.dtype)
        return value

    operands = (promotes_like(input), promotes_like(other))
    if not any(isinstance(operand, torch.Tensor) for operand in operands):
        return None
    return torch.result_type(*operands)


def _as_dtype(
    ctx: ConversionContext,
    value: Union[TRTTensor, torch.Tensor, np.ndarray, int, float],
    dtype: torch.dtype,
    name: str,
) -> TRTTensor:
    return cast_trt_tensor(
        ctx,
        get_trt_tensor(ctx, value, name, dtype=dtype, min_rank=0),
        _enums.dtype._from(dtype).to(trt.DataType),
        f"{name}_cast",
    )


def atan2(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    other: TRTTensor,
) -> TRTTensor:
    """
    Perform atan2 operation on Tensor, calculating the arctangent of the quotient of input tensors.
    atan2(x,y) = atan(x/y) if y > 0,
            = atan(x/y) + π if x ≥ 0 and y < 0,
            = atan(x/y) - π if x < 0 and y < 0,
            = π/2 if x > 0 and y = 0,
            = -π/2 if x < 0 and y = 0,
            = 0 if x = 0 and y = 0

    Args:
        ctx: ConversionContext.
        target: node target
        source_ir (SourceIR): Source IR calling the function.
        name: namespace for the op
        input: Tensor or constant representing the dividend.
        other: Tensor or constant representing the divisor.

    Returns:
        A TensorRT tensor representing the result of the atan2 operation.
    """
    pi_value = 3.141592653589793

    promoted_type = _enums.dtype._from(
        torch.promote_types(
            _enums.dtype._from(input.dtype).to(torch.dtype),
            _enums.dtype._from(other.dtype).to(torch.dtype),
        )
    )
    # atan2's output is always float, so we promote any integer types to float32
    # This mirrors PyTorch's behavior where atan2(int, int) -> float.
    if not promoted_type.to(torch.dtype).is_floating_point:
        promoted_type = _enums.dtype.float32

    trt_promoted_type = promoted_type.to(trt.DataType)

    # A 0-d pi broadcasts to an input of any rank, and keeps a 0-d input 0-d.
    pi_tensor = get_trt_tensor(
        ctx, pi_value, f"{name}_pi", dtype=trt_promoted_type, min_rank=0
    )

    if input.dtype != trt_promoted_type:
        input = cast_trt_tensor(ctx, input, trt_promoted_type, f"{name}_input_casted")
    if other.dtype != trt_promoted_type:
        other = cast_trt_tensor(ctx, other, trt_promoted_type, f"{name}_other_casted")

    input, other = broadcast(ctx, input, other, f"{name}_input", f"{name}_other")

    # Calculate x_zero, y_zero (whether inputs are zero)
    x_zero = eq(ctx, target, source_ir, f"{name}_x_zero", input, 0)
    y_zero = eq(ctx, target, source_ir, f"{name}_y_zero", other, 0)

    # Get sign of inputs
    x_positive = gt(ctx, target, source_ir, f"{name}_x_positive", input, 0)
    x_zero_positive = ge(ctx, target, source_ir, f"{name}_x_zero_positive", input, 0)
    x_negative = lt(ctx, target, source_ir, f"{name}_x_negative", input, 0)
    y_positive = gt(ctx, target, source_ir, f"{name}_y_positive", other, 0)
    y_negative = lt(ctx, target, source_ir, f"{name}_y_negative", other, 0)

    # Calculate atan(x/y)
    input_div_other = div(
        ctx, target, source_ir, f"{name}_input_div_other", input, other
    )
    atan_val = atan(ctx, target, source_ir, f"{name}_atan", input_div_other)

    # atan(x/y)+π if x≥0 and y<0,
    atan_add_pi = add(
        ctx, target, source_ir, f"{name}_atan_add_pi", atan_val, pi_tensor
    )

    # atan(x/y)-π if x<0 and y<0,
    atan_sub_pi = sub(
        ctx, target, source_ir, f"{name}_atan_sub_pi", atan_val, pi_tensor
    )

    # atan(x/y)+π if x≥0 and y<0,
    atan_corrected = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_atan_corrected",
        atan_add_pi,
        atan_val,
        logical_and(
            ctx,
            target,
            source_ir,
            f"{name}_x_zero_positive_and_y_negative",
            x_zero_positive,
            y_negative,
        ),
    )

    # atan(x/y)-π if x<0 and y<0,
    atan_corrected_2 = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_atan_corrected_2",
        atan_sub_pi,
        atan_corrected,
        logical_and(
            ctx,
            target,
            source_ir,
            f"{name}_x_negative_and_y_negative",
            x_negative,
            y_negative,
        ),
    )

    # atan(x/y) if y>0
    atan_output = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_atan_output",
        atan_val,
        atan_corrected_2,
        y_positive,
    )

    # Create constant tensors for boundary conditions (x=0 or y=0)
    # Use impl.full which handles both dynamic and static shapes efficiently.
    if has_dynamic_shape(input.shape):
        shape_layer = ctx.net.add_shape(input)
        set_layer_name(shape_layer, target, f"{name}_shape", source_ir)
        shape = shape_layer.get_output(0)
    else:
        shape = list(input.shape)

    pi_over_2_tensor = impl.full.full(
        ctx,
        target,
        source_ir,
        f"{name}_pi_over_2_tensor",
        shape,
        pi_value / 2,
        dtype=trt_promoted_type,
    )

    minus_pi_over_2_tensor = impl.full.full(
        ctx,
        target,
        source_ir,
        f"{name}_minus_pi_over_2_tensor",
        shape,
        -pi_value / 2,
        dtype=trt_promoted_type,
    )
    zero_tensor = impl.full.full(
        ctx,
        target,
        source_ir,
        f"{name}_zero_tensor",
        shape,
        0.0,
        dtype=trt_promoted_type,
    )

    # π/2 if x>0 and y=0,
    pi_over_2_output = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_pi_over_2_output",
        pi_over_2_tensor,
        atan_output,
        logical_and(
            ctx, target, source_ir, f"{name}_x_zero_and_y_positive", x_positive, y_zero
        ),
    )

    # -π/2 if x<0 and y=0,
    minus_pi_over_2_output = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_minus_pi_over_2_output",
        minus_pi_over_2_tensor,
        pi_over_2_output,
        logical_and(
            ctx, target, source_ir, f"{name}_x_zero_and_y_negative", x_negative, y_zero
        ),
    )

    # 0 if x=0 and y=0,
    zero_output = impl.condition.select(
        ctx,
        target,
        source_ir,
        f"{name}_zero_output",
        zero_tensor,
        minus_pi_over_2_output,
        logical_and(
            ctx, target, source_ir, f"{name}_x_zero_and_y_zero", y_zero, x_zero
        ),
    )

    return zero_output


def clamp(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    min_val: Optional[Union[int, float, TRTTensor]] = None,
    max_val: Optional[Union[int, float, TRTTensor]] = None,
) -> TRTTensor:
    clamped_val = input_val
    if min_val is not None:
        clamped_val = impl.elementwise.max(
            ctx, target, source_ir, f"{name}_max", clamped_val, min_val
        )

    if max_val is not None:
        clamped_val = impl.elementwise.min(
            ctx, target, source_ir, f"{name}_min", clamped_val, max_val
        )

    return clamped_val


def add(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.SUM, lhs_val, rhs_val
    )


def mul(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        name,
        trt.ElementWiseOperation.PROD,
        lhs_val,
        rhs_val,
    )


def max(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.MAX, lhs_val, rhs_val
    )


def min(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.MIN, lhs_val, rhs_val
    )


def sub(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.SUB, lhs_val, rhs_val
    )


def _is_float(value: Union[TRTTensor, torch.Tensor, int, float]) -> bool:
    if isinstance(value, TRTTensor):
        return value.dtype in (trt.float16, trt.bfloat16, trt.float32)
    if isinstance(value, torch.Tensor):
        return bool(value.is_floating_point())
    return isinstance(value, float)


def div(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    lhs_val, rhs_val = python_ints_as_0d(ctx, target, source_ir, name, lhs_val, rhs_val)
    # True division of integers gives float32, as in PyTorch. With a float operand,
    # the binary elementwise promotion already picks its float type. A Python int
    # becomes a float too, since one outside the int32 range has no int32 constant.
    if not (_is_float(lhs_val) or _is_float(rhs_val)):
        if isinstance(lhs_val, TRTTensor):
            lhs_val = cast_trt_tensor(ctx, lhs_val, trt.float32, f"{name}_lhs_float")
        elif isinstance(lhs_val, int):
            lhs_val = float(lhs_val)
        if isinstance(rhs_val, TRTTensor):
            rhs_val = cast_trt_tensor(ctx, rhs_val, trt.float32, f"{name}_rhs_float")
        elif isinstance(rhs_val, int):
            rhs_val = float(rhs_val)

    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.DIV, lhs_val, rhs_val
    )


def prims_div(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    """prims.div divides floats and truncates integers, keeping them integer."""
    # TensorRT's DIV does both: it truncates integers toward zero.
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.DIV, lhs_val, rhs_val
    )


def pow(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
) -> TRTTensor:
    if isinstance(lhs_val, (int, float)) and isinstance(rhs_val, (int, float)):
        raise ValueError(
            "Both lhs_val and rhs_val are int or float, at least one of them should be a tensor"
        )
    # Keep each operand's own dtype; the binary elementwise path promotes the pair as
    # PyTorch does, so a float exponent of an integer tensor gives a float.
    if isinstance(lhs_val, torch.Tensor):
        lhs_val = get_trt_tensor(ctx, lhs_val, name + "_lhs_val")
    if isinstance(rhs_val, torch.Tensor):
        rhs_val = get_trt_tensor(ctx, rhs_val, name + "_rhs_val")
    # TensorRT fuses x * x into a reduction that reads it, but not x ** 2, so a sum of
    # squares (as in a vector norm) would write every square to memory first.
    if (
        isinstance(lhs_val, TRTTensor)
        and isinstance(rhs_val, (int, float))
        and rhs_val == 2
        and lhs_val.dtype in (trt.float32, trt.float16, trt.bfloat16)
    ):
        return convert_binary_elementwise(
            ctx,
            target,
            source_ir,
            name,
            trt.ElementWiseOperation.PROD,
            lhs_val,
            lhs_val,
        )
    # PyTorch computes pow(x, 0.5) with sqrt, so a SQRT matches it for -inf and -0.0,
    # where a general POW does not. It is also faster. The root of the vector norm of a
    # float16 or bfloat16 tensor, which PyTorch sums in float32, keeps the POW: its sum
    # never sees -inf or -0.0, and TensorRT 11.4 can plan more memory for such roots as
    # a SQRT.
    if (
        isinstance(lhs_val, TRTTensor)
        and isinstance(rhs_val, (int, float))
        and rhs_val == 0.5
        and lhs_val.dtype in (trt.float32, trt.float16, trt.bfloat16)
        and not _is_low_precision_norm(ctx.current_node)
    ):
        return convert_unary(
            ctx, target, source_ir, name, trt.UnaryOperation.SQRT, lhs_val
        )
    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.POW, lhs_val, rhs_val
    )


def floor_divide(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float],
    rhs_val: Union[TRTTensor, int, float],
    output_dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    """output_dtype is as in trunc_div."""
    integers = (torch.int32, torch.int64)
    promoted_dtype = _result_dtype(ctx, lhs_val, rhs_val)
    result_dtype = promoted_dtype
    if promoted_dtype in integers and output_dtype in integers:
        result_dtype = output_dtype
    native = result_dtype not in integers or is_tensorrt_version_supported("10.14")
    if native and result_dtype == promoted_dtype:
        return convert_binary_elementwise(
            ctx,
            target,
            source_ir,
            name,
            trt.ElementWiseOperation.FLOOR_DIV,
            lhs_val,
            rhs_val,
        )
    lhs_val, rhs_val = python_ints_as_0d(ctx, target, source_ir, name, lhs_val, rhs_val)
    # Casting to the result dtype first wraps an int64 0-d divisor to int32, as
    # PyTorch does.
    lhs, rhs = (
        _as_dtype(ctx, value, result_dtype, f"{name}_{label}_result")
        for value, label in ((lhs_val, "lhs"), (rhs_val, "rhs"))
    )
    if native:
        return convert_binary_elementwise(
            ctx,
            target,
            source_ir,
            name,
            trt.ElementWiseOperation.FLOOR_DIV,
            lhs,
            rhs,
        )
    # Before 10.14, TensorRT's FLOOR_DIV is wrong for integers past 2**24, while its DIV
    # truncates exactly. The floor is one less where the truncated quotient leaves a
    # remainder of the other sign than the divisor.
    lhs, rhs = (
        _as_dtype(ctx, value, torch.int64, f"{name}_{label}_int64")
        for value, label in ((lhs, "lhs"), (rhs, "rhs"))
    )
    quotient = convert_binary_elementwise(
        ctx, target, source_ir, f"{name}_trunc", trt.ElementWiseOperation.DIV, lhs, rhs
    )
    product = mul(ctx, target, source_ir, f"{name}_product", quotient, rhs)
    remainder = sub(ctx, target, source_ir, f"{name}_remainder", lhs, product)
    other_sign = logical_xor(
        ctx,
        target,
        source_ir,
        f"{name}_other_sign",
        lt(ctx, target, source_ir, f"{name}_remainder_negative", remainder, 0),
        lt(ctx, target, source_ir, f"{name}_divisor_negative", rhs, 0),
    )
    rounded_up = logical_and(
        ctx,
        target,
        source_ir,
        f"{name}_rounded_up",
        ne(ctx, target, source_ir, f"{name}_inexact", remainder, 0),
        other_sign,
    )
    floor = sub(
        ctx,
        target,
        source_ir,
        f"{name}_floor",
        quotient,
        cast_trt_tensor(ctx, rounded_up, trt.int64, f"{name}_correction"),
    )
    if result_dtype == torch.int32:
        floor = cast_trt_tensor(ctx, floor, trt.int32, f"{name}_int32")
    return floor


def logical_and(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, bool],
    rhs_val: Union[TRTTensor, int, float, bool],
) -> TRTTensor:
    if isinstance(lhs_val, TRTTensor):
        lhs_val = cast_int_or_float_to_bool(ctx, name, lhs_val)

    if isinstance(rhs_val, TRTTensor):
        rhs_val = cast_int_or_float_to_bool(ctx, name, rhs_val)

    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.AND, lhs_val, rhs_val
    )


def logical_or(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, bool],
    rhs_val: Union[TRTTensor, int, float, bool],
) -> TRTTensor:
    if isinstance(lhs_val, TRTTensor):
        lhs_val = cast_int_or_float_to_bool(ctx, name, lhs_val)

    if isinstance(rhs_val, TRTTensor):
        rhs_val = cast_int_or_float_to_bool(ctx, name, rhs_val)

    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.OR, lhs_val, rhs_val
    )


def logical_xor(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, bool],
    rhs_val: Union[TRTTensor, int, float, bool],
) -> TRTTensor:
    if isinstance(lhs_val, TRTTensor):
        lhs_val = cast_int_or_float_to_bool(ctx, name, lhs_val)

    if isinstance(rhs_val, TRTTensor):
        rhs_val = cast_int_or_float_to_bool(ctx, name, rhs_val)

    return convert_binary_elementwise(
        ctx, target, source_ir, name, trt.ElementWiseOperation.XOR, lhs_val, rhs_val
    )


def bitwise_and(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
    rhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
) -> TRTTensor:
    return logical_and(ctx, target, source_ir, f"{name}_logical_and", lhs_val, rhs_val)


def bitwise_or(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
    rhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
) -> TRTTensor:
    return logical_or(ctx, target, source_ir, f"{name}_logical_or", lhs_val, rhs_val)


def bitwise_xor(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
    rhs_val: Union[TRTTensor, int, float, torch.Tensor, bool],
) -> TRTTensor:
    return logical_xor(ctx, target, source_ir, f"{name}_logical_xor", lhs_val, rhs_val)


def eq(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        name,
        trt.ElementWiseOperation.EQUAL,
        lhs_val,
        rhs_val,
    )


def ne(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return impl.unary.logical_not(
        ctx,
        target,
        source_ir,
        f"{name}_logical_not",
        eq(ctx, target, source_ir, f"{name}_eq", lhs_val, rhs_val),
    )


def gt(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        name,
        trt.ElementWiseOperation.GREATER,
        lhs_val,
        rhs_val,
    )


def ge(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return logical_or(
        ctx,
        target,
        source_ir,
        name,
        gt(ctx, target, source_ir, f"{name}_gt", lhs_val, rhs_val),
        eq(ctx, target, source_ir, f"{name}_eq", lhs_val, rhs_val),
    )


def lt(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return convert_binary_elementwise(
        ctx,
        target,
        source_ir,
        name,
        trt.ElementWiseOperation.LESS,
        lhs_val,
        rhs_val,
    )


def le(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: Union[TRTTensor, int, float, torch.Tensor],
) -> TRTTensor:
    return logical_or(
        ctx,
        target,
        source_ir,
        name,
        lt(ctx, target, source_ir, f"{name}_lt", lhs_val, rhs_val),
        eq(ctx, target, source_ir, f"{name}_eq", lhs_val, rhs_val),
    )
