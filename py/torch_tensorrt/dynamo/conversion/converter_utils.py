# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import collections
import functools
import logging
import operator
import weakref
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

import numpy as np
import tensorrt as trt
import torch
import torch_tensorrt.dynamo.conversion.impl as impl
from torch.fx.experimental.proxy_tensor import unset_fake_temporarily
from torch.fx.node import Argument, Target
from torch.fx.passes.shape_prop import TensorMetadata
from torch.fx.passes.tools_common import CALLABLE_NODE_OPS
from torch.utils._pytree import tree_flatten
from torch_tensorrt import _enums
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS,
    ConverterRegistry,
    DynamoConverterImplSignature,
)

from ..types import Shape, TRTDataType, TRTLayer, TRTTensor

_LOGGER: logging.Logger = logging.getLogger(__name__)


def get_node_name(node: torch.fx.Node) -> str:
    # nn_module_stack preserves the call stack of pytorch nn.modules
    # The call stack contains a detailed name of the module
    # which shows exactly where the module is located in the
    # network architecture.
    stack_item = node.meta.get("nn_module_stack", None)
    # The current node is the last item in the stack
    # Read without popping: mutating node.meta would drop the innermost module from the stack
    mod_stack = next(reversed(stack_item.items())) if stack_item else ""
    node_name = str(node)
    if mod_stack:
        mod_name = mod_stack[1][0]
        node_name = mod_name + "/" + node_name
    else:
        # Try an alternative way to get the module info
        # like the node.meta['source_fn'] attr
        pass

    return node_name


def get_node_io(
    node: torch.fx.Node, constant_mapping: Dict[str, Tuple[Sequence[int], str]]
) -> str:
    """Gets a string representing the node inputs and outputs including tensor shapes and dtypes"""

    def format_tensor_metadata(metadata: Union[Any, Sequence[Any]]) -> str:
        """Formats the metadata for a single node"""
        # If the provided data is a simple TensorMetadata object, parse it
        if isinstance(metadata, TensorMetadata) or issubclass(
            type(metadata), torch.Tensor
        ):
            return f"{tuple(metadata.shape)}@{metadata.dtype}"  # type: ignore
        # If the provided data is a scalar, return it as is
        elif isinstance(metadata, (int, float, bool)):
            return f"{metadata}@Python-{type(metadata)}"
        # If the provided data is a SymInt, return it as is
        elif isinstance(metadata, (torch.SymInt)):
            return f"{metadata}@SymInt"
        # If the provided data is a sequence, recursively parse it
        elif isinstance(metadata, collections.abc.Sequence):
            formatted_str = "("
            for meta in metadata:
                formatted_str += format_tensor_metadata(meta) + ", "

            return formatted_str[:-2] + ")"
        else:
            _LOGGER.warning(
                f"Detected unparsable type in node formatting: {type(metadata)}"
            )
            return ""

    # Format input tensors
    metadata_string = "Inputs: ("

    # For each input argument, format it accordingly
    for arg in node.args:
        if isinstance(arg, torch.fx.Node):
            if arg.op == "get_attr":
                mapped = constant_mapping.get(str(arg))
                arg_repr = (
                    f"{mapped[0]}@{mapped[1]}"
                    if mapped is not None
                    else f"attr:{arg.target}"
                )
            elif arg.meta.get("tensor_meta") is not None:
                arg_repr = format_tensor_metadata(arg.meta["tensor_meta"])
            elif arg.meta.get("val") is not None:
                arg_repr = format_tensor_metadata(arg.meta["val"])
            else:
                arg_repr = ""

            metadata_string += f"{arg}: {arg_repr}, "
        else:
            metadata_string += f"{arg}, "

    metadata_string = (
        metadata_string[:-2] if metadata_string[-1] != "(" else metadata_string
    ) + ")"

    # Format output tensors and arguments
    metadata_string += " | Outputs: ("
    if node.op == "get_attr":
        mapped = constant_mapping.get(str(node))
        node_repr = (
            f"{mapped[0]}@{mapped[1]}" if mapped is not None else f"attr:{node.target}"
        )
    elif node.meta.get("tensor_meta") is not None:
        node_repr = format_tensor_metadata(node.meta["tensor_meta"])
    elif node.meta.get("val") is not None:
        node_repr = format_tensor_metadata(node.meta["val"])
    else:
        node_repr = ""
    metadata_string += f"{node}: {node_repr}, "
    metadata_string = metadata_string[:-2] + ")"

    return metadata_string


def is_only_operator_on_placeholder(
    node: torch.fx.Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Detects whether a call_function node is the only operator on a placeholder"""
    # Returns true if the node operates on a placeholder and is a direct output
    return (
        node.op == "call_function"
        and any(
            arg.op == "placeholder"
            for arg in node.args
            if isinstance(arg, torch.fx.Node)
        )
        and any(user.op == "output" for user in list(node.users.keys()))
    )


# Ops that only move data. TensorRT has no uint8 layers for them, so the interpreter widens a
# uint8 input to int32 first, the whole input even when the op keeps only part of it. The
# values are the same, and nothing computes on them.
UINT8_DATA_MOVEMENT_OPS = {
    torch.ops.aten.permute.default,
    torch.ops.aten._reshape_copy.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.expand.default,
    torch.ops.aten.select.int,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.cat.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.split_with_sizes.default,
    torch.ops.aten.flip.default,
    torch.ops.aten.roll.default,
    torch.ops.aten.repeat.default,
    torch.ops.aten.constant_pad_nd.default,
    torch.ops.aten.index_select.default,
}

# When the result type of a comparison is uint8, PyTorch converts the other integer operand to
# uint8 first, so -1 equals 255. The interpreter does the same on the widened int32 tensor.
UINT8_COMPARISONS = {
    torch.ops.aten.eq.Scalar,
    torch.ops.aten.eq.Tensor,
    torch.ops.aten.ne.Scalar,
    torch.ops.aten.ne.Tensor,
    torch.ops.aten.lt.Scalar,
    torch.ops.aten.lt.Tensor,
    torch.ops.aten.le.Scalar,
    torch.ops.aten.le.Tensor,
    torch.ops.aten.gt.Scalar,
    torch.ops.aten.gt.Tensor,
    torch.ops.aten.ge.Scalar,
    torch.ops.aten.ge.Tensor,
}


def makes_uint8_tensor(node: torch.fx.Node) -> bool:
    """Return True if the node would make a uint8 tensor inside a TensorRT engine.

    TensorRT allows uint8 only at engine inputs and outputs, so a layer that makes
    one, such as an add of uint8 values, fails the build. A clone, and a
    slice_scatter that overwrites the whole tensor with a uint8 source, can hand an
    engine input through as it is, the where converter widens uint8 values first,
    and the interpreter widens the uint8 input of an op that only moves data, so
    they are left to their converters. A cast to uint8 is left to its converter too:
    the validator accepts it only from a source the converter turns into the widened
    int32 value. The quantize_decomposed converters keep their integer results in
    float32. A get_attr is not refused: uint8 weights are packed FP4 that the
    quantization converters read themselves.
    """
    if node.op not in CALLABLE_NODE_OPS:
        return False
    if node.target in (torch.ops.aten.clone.default, torch.ops.aten.where.self):
        return False
    if (
        node.target == torch.ops.aten._to_copy.default
        and node.kwargs.get("dtype") == torch.uint8
    ):
        return False
    if node.target in impl.quantize.QUANTIZED_DECOMPOSED_QUANTIZE_OPS:
        return False
    if node.target in UINT8_DATA_MOVEMENT_OPS or (
        node.target is operator.getitem
        and getattr(node.args[0], "target", None) in UINT8_DATA_MOVEMENT_OPS
    ):
        return False
    if node.target == torch.ops.aten.slice_scatter.default:
        destination = getattr(node.args[0], "meta", {}).get("val")
        source = getattr(node.args[1], "meta", {}).get("val")
        if (
            destination is not None
            and source is not None
            and source.dtype == destination.dtype
        ):
            args = node.args
            *_, status = impl.slice_scatter.resolve_slice_scatter_write(
                tuple(destination.shape),
                args[2] if len(args) > 2 else 0,
                args[3] if len(args) > 3 else None,
                args[4] if len(args) > 4 else None,
                args[5] if len(args) > 5 else None,
            )
            if status is impl.slice_scatter.KVWriteStatus.FULL_OVERWRITE:
                return False
    if "val" not in node.meta:
        # Shape propagation gives no val, and a TensorMetadata or a tuple of them.
        meta = node.meta.get("tensor_meta")
        metas = [meta] if isinstance(meta, TensorMetadata) else meta or []
        return any(getattr(m, "dtype", None) == torch.uint8 for m in metas)
    leaves, _ = tree_flatten(node.meta.get("val"))
    return any(
        isinstance(leaf, torch.Tensor) and leaf.dtype == torch.uint8 for leaf in leaves
    )


def node_meta(arg: Any) -> Any:
    """The tensor metadata of a graph value: the val export records, else the
    tensor_meta shape propagation records. Either has a shape and a dtype."""
    if not isinstance(arg, torch.fx.Node):
        return None
    for key in ("val", "tensor_meta"):
        value = arg.meta.get(key)
        if isinstance(getattr(value, "dtype", None), torch.dtype):
            return value
    return None


def node_dtype(arg: Any) -> Optional[torch.dtype]:
    """The dtype of a graph value from node_meta, else from its dtype argument."""
    value = node_meta(arg)
    if value is not None:
        return value.dtype
    dtype = arg.kwargs.get("dtype") if isinstance(arg, torch.fx.Node) else None
    return dtype if isinstance(dtype, torch.dtype) else None


def is_cpu_scalar(arg: Any) -> bool:
    """Whether a graph value or constant is a 0-d tensor on the CPU, which PyTorch
    divides by as by a number."""
    value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else arg
    return (
        isinstance(value, torch.Tensor)
        and value.dim() == 0
        and value.device.type == "cpu"
    )


def _is_int8_or_int16(node: torch.fx.Node) -> bool:
    value = node.meta.get("val", node.meta.get("tensor_meta"))
    # A split gives a tuple, and its items are read through getitem. TensorMetadata is
    # itself a tuple.
    if isinstance(value, (list, tuple)) and not hasattr(value, "dtype"):
        dtypes = [getattr(item, "dtype", None) for item in value]
    else:
        dtypes = [node_dtype(node)]
    return any(dtype in (torch.int8, torch.int16) for dtype in dtypes)


def _int8_or_int16_from_sum(arg: Any, cache: Dict[torch.fx.Node, bool]) -> bool:
    """Whether ``arg`` is an int8 or int16 sum or product that TensorRT refuses, or is
    computed from one in the same dtype. An int8 or int16 result of a torch.cond that
    TensorRT refuses counts as one, since its branches can hold a sum the guard does
    not look into.

    ``cache`` keeps the answer for each node, so a partitioner that asks for every node
    of a long int8 chain walks it once."""
    sources = (
        torch.ops.aten.sum.default,
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.prod.default,
        torch.ops.aten.prod.dim_int,
    )
    pending = [arg] if isinstance(arg, torch.fx.Node) else []
    while pending:
        node = pending[-1]
        if node in cache:
            pending.pop()
        elif not _is_int8_or_int16(node) or (
            (node.target in sources or node.target is torch.ops.higher_order.cond)
            and node not in DYNAMO_CONVERTERS
        ):
            cache[node] = _is_int8_or_int16(node)
            pending.pop()
        else:
            inputs = [i for i in node.all_input_nodes if i not in cache]
            if inputs:
                pending.extend(inputs)
            else:
                cache[node] = any(cache[i] for i in node.all_input_nodes)
                pending.pop()
    return isinstance(arg, torch.fx.Node) and cache[arg]


def reads_int8_or_int16_sum(
    node: torch.fx.Node, cache: Optional[Dict[torch.fx.Node, bool]] = None
) -> bool:
    """Return True if the node reads an int8 or int16 sum or product, which
    sum_prod_validator keeps in PyTorch, or a value computed from one in that dtype.

    The engine has no int8 or int16 math to wrap like PyTorch, and an int8 or int16
    engine input fails the build, so the ops that read such a value stay in PyTorch
    too, up to the cast that widens it. A getitem stays with the op that made its
    tuple, such as a torch.cond over an int8 sum, since a tuple cannot be an engine
    input.
    """
    cache = {} if cache is None else cache
    if node.op not in CALLABLE_NODE_OPS:
        return False
    if node.target is operator.getitem and reads_int8_or_int16_sum(node.args[0], cache):
        return True
    return any(_int8_or_int16_from_sum(input, cache) for input in node.all_input_nodes)


def cast_trt_tensor(
    ctx: ConversionContext,
    input_val: TRTTensor,
    dtype: Union[TRTDataType, torch.dtype, np.dtype, _enums.dtype],
    name: str,
    target: Target = "",
    source_ir: Optional[SourceIR] = None,
) -> TRTTensor:
    """Given a TRT Tensor, convert that Tensor to the specified dtype

    Adds a Cast layer to the network to convert the input tensor to the specified dtype.
    If the input tensor already has the desired dtype, it is returned unchanged.
    Otherwise, a Cast layer is added to perform the conversion

    Args:
        ctx (ConversionContext): A ConversionContext containing the TensorRT network
        input_val (TRTTensor): A TRT Tensor to cast to a new data type
        dtype (TRTDataType, torch.dtype, np.dtype): The data type to cast the input Tensor to
        name (str): Name of the calling layer
        target (Target): Target of calling node
        source_ir (SourceIR): SourceIR of calling converter
    Returns:
        A TensorRT ITensor which has been casted to the specified dtype
    """
    trt_dtype = _enums.dtype._from(dtype).to(trt.DataType)

    if input_val.dtype != trt_dtype:
        source_ir = source_ir if source_ir is not None else SourceIR.UNKNOWN
        target_str = ConverterRegistry.qualified_name_or_str(target)
        target_name = f"{source_ir}_ops{('.' + target_str) if target_str else ''}"

        cast_layer = ctx.net.add_cast(input_val, trt_dtype)
        cast_layer.name = f"Cast ITensor {input_val.name} from {input_val.dtype} to {trt_dtype} - [{target_name}]-[{name}]"
        return cast_layer.get_output(0)
    else:
        return input_val


def widen_uint8(
    ctx: ConversionContext,
    value: Any,
    name: str,
) -> Any:
    """Cast a uint8 tensor or constant to int32, and return any other value as is.

    TensorRT allows uint8 only at engine inputs and outputs, so ops that only move
    data, and ``where``, run on int32 instead; the values are the same.
    """
    if isinstance(value, TRTTensor) and value.dtype == trt.uint8:
        return cast_trt_tensor(ctx, value, trt.int32, name)
    # get_trt_tensor converts the constant outside the fake mode of torch.compile.
    if (isinstance(value, torch.Tensor) and value.dtype == torch.uint8) or (
        isinstance(value, np.ndarray) and value.dtype == np.uint8
    ):
        return get_trt_tensor(ctx, value, name, dtype=torch.int32)
    return value


def wrap_to_uint8(
    ctx: ConversionContext,
    target: Target,
    value: Any,
    name: str,
) -> Any:
    """Return an integer value modulo 256, which is how PyTorch converts it to uint8."""
    if isinstance(value, TRTTensor):
        # value - floor(value / 256) * 256 is between 0 and 255, also for a negative
        # value.
        quotient = impl.elementwise.floor_divide(
            ctx, target, SourceIR.ATEN, f"{name}_floor_div", value, 256
        )
        multiple = impl.elementwise.mul(
            ctx, target, SourceIR.ATEN, f"{name}_mul", quotient, 256
        )
        return impl.elementwise.sub(
            ctx, target, SourceIR.ATEN, f"{name}_sub", value, multiple
        )
    with unset_fake_temporarily():
        # 256 does not fit in an int8 constant.
        if isinstance(value, torch.Tensor):
            value = value.to(torch.int64)
        return value % 256


def broadcastable(
    a: Union[TRTTensor, np.ndarray], b: Union[TRTTensor, np.ndarray]
) -> bool:
    "Check if two tensors are broadcastable according to torch rules"
    a_shape = tuple(a.shape)
    b_shape = tuple(b.shape)

    # check from the trailing
    diff = len(a_shape) - len(b_shape)

    # Validate tensors have same rank and shape
    if diff == 0 and all(a_shape[i] == b_shape[i] for i in range(len(a_shape))):
        return True

    # Left-pad the shorter dimension with ones
    if diff > 0:
        b_shape = (1,) * abs(diff) + b_shape
    else:
        a_shape = (1,) * abs(diff) + a_shape

    # Validate one of the following conditions for broadcastability per-dimension
    # 1. Equal number of dimensions or 2. Dimension has shape 1
    for i in range(len(a_shape)):
        if not (a_shape[i] == b_shape[i] or a_shape[i] == 1 or b_shape[i] == 1):
            return False
    return True


def broadcast_to_same_shape(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    lhs_val: TRTTensor,
    rhs_val: TRTTensor,
) -> Tuple[TRTTensor, TRTTensor]:
    """Broadcast ITensors `lhs_val` and `rhs_val` to the same shape. If the shapes are already the same, return the
    original tensors. If the shapes are different, broadcast the tensors to the same shape.

    Unlike rank-only broadcasting, this expands both tensors to their common shape.
    For example, shapes (2, 3) and (2, 2, 1, 3) both become (2, 2, 2, 3).

    Args:
        lhs_val (TRTTensor): A TensorRT ITensor.
        rhs_val (TRTTensor): A TensorRT ITensor.

    Returns:
        Tuple[TRTTensor, TRTTensor]: Two TensorRT ITensors that are broadcasted to the same shape

    """
    lhs_val, rhs_val = broadcast(ctx, lhs_val, rhs_val, f"{name}_lhs", f"{name}_rhs")

    lhs_val_shape = lhs_val.shape
    rhs_val_shape = rhs_val.shape

    if tuple(lhs_val_shape) != tuple(rhs_val_shape):
        rank = len(lhs_val_shape)
        expanded_dims = [-1] * len(lhs_val_shape)

        for dim in range(rank):
            sizes = (lhs_val_shape[dim], rhs_val_shape[dim])
            # A size of 0 broadcasts against 1 to 0, where max() gives 1.
            expanded_dims[dim] = 0 if 0 in sizes else max(sizes)

        expanded_shape = tuple(expanded_dims)

        if lhs_val_shape != expanded_shape:
            lhs_val = impl.slice.expand(
                ctx,
                target,
                source_ir,
                f"{name}_expand_lhs_val",
                lhs_val,
                expanded_shape,
            )

        if rhs_val_shape != expanded_shape:
            rhs_val = impl.slice.expand(
                ctx,
                target,
                source_ir,
                f"{name}_expand_rhs_val",
                rhs_val,
                expanded_shape,
            )

    return lhs_val, rhs_val


def extend_attr_to_tuple(
    val: Any,
    num_elem: int,
) -> Tuple[Any, ...]:
    """
    If `val` is not a tuple or a list, then we make a tuple of size `num_elem` by
    replicating `val` `num_elem` times.

    Args:
        val (Any): Value that we want to process.

    Returns:
        A tuple.
    """
    if not isinstance(val, (tuple, list)):
        val = (val,) * num_elem
    elif len(val) == 1:
        val = (val[0],) * num_elem

    if isinstance(val, list):
        val = tuple(val)

    if isinstance(val, tuple):
        return val
    else:
        raise AssertionError(f"Object {val} could not be extended to tuple")


def cast_int_or_float_to_bool(
    ctx: ConversionContext, name: str, tensor: TRTTensor
) -> TRTTensor:
    if tensor.dtype != trt.bool:
        return cast_trt_tensor(ctx, tensor, trt.bool, name)

    return tensor


def to_trt_weights(
    ctx: ConversionContext,
    value: torch.Tensor,
    name: str,
    layer_type_name: Literal["CONVOLUTION", "DECONVOLUTION", "CONSTANT", "SCALE"],
    weight_type_name: Literal["KERNEL", "BIAS", "CONSTANT", "SCALE", "SHIFT", "POWER"],
    target: Optional[Union[Target, str]] = None,
    source_ir: Optional[SourceIR] = None,
    target_quantized_type: Optional[trt.DataType] = None,
    dtype: Optional[trt.DataType] = None,
    count: Optional[int] = None,
) -> trt.Weights:
    """
    Convert a PyTorch tensor to TensorRT weights.

    Args:
        value (Union[torch.Tensor, np.ndarray]): The tensor or array to convert to TRT weights

    Returns:
        trt.Weights: TensorRT weights object with appropriate data type

    Note:
        - Input tensors are made contiguous before conversion
        - Data type is preserved from the original tensor/array
    """
    if not isinstance(value, torch.Tensor):
        raise AssertionError(
            f"to_trt_weights can only be called on torch.Tensor, got an object of type: {type(value)}"
        )

    # Weight Recording
    supported_layer_types = ["CONVOLUTION", "DECONVOLUTION", "CONSTANT", "SCALE"]
    supported_weight_types = ["KERNEL", "BIAS", "CONSTANT", "SCALE", "SHIFT", "POWER"]
    assert (
        layer_type_name in supported_layer_types
    ), f"Encountered unsupported layer type: {layer_type_name}. Supported types are: {supported_layer_types}. Manually calling to_trt_weights with a custom layer type is not intended for general use."
    assert (
        weight_type_name in supported_weight_types
    ), f"Encountered unsupported weight type: {weight_type_name}. Supported types are: {supported_weight_types}. Manually calling to_trt_weights with a custom weight type is not intended for general use."

    if weight_type_name == "CONSTANT" and layer_type_name == "CONSTANT":
        weight_name = f"{name} CONSTANT"
        ctx.record_weight(weight_name, value)

    else:
        assert (
            target is not None
        ), "target must be provided if the weight type and layer type is not CONSTANT"
        source_ir = source_ir if source_ir is not None else SourceIR.UNKNOWN
        target_name = (
            f"{source_ir}_ops.{target}"
            if isinstance(target, str)
            else f"{source_ir}_ops.{target.__name__}"
        )

        weight_name = f"[{layer_type_name}]-[{target_name}]-[{name}] {weight_type_name}"
        ctx.record_weight(weight_name, value)

    # TRT Weights Creation

    # Tensor must be contiguous before conversion
    value = value.contiguous()
    if dtype is None:
        dtype = _enums.dtype._from(value.dtype).to(trt.DataType)

    if count is None:
        count = value.nelement()

    return trt.Weights(dtype, value.data_ptr(), count)


def create_constant(
    ctx: ConversionContext,
    value: Union[int, float, bool, np.ndarray, torch.Tensor],
    name: str,
    dtype: Optional[Union[torch.dtype, np.dtype, TRTDataType, _enums.dtype]],
    min_rank: Optional[int] = 1,
    target_quantized_type: Optional[TRTDataType] = None,
) -> TRTTensor:
    """
    Add a TensorRT constant layer whose value is `value` to `ctx.net`.
    Args:
        ctx (ConversionContext): A TensorRT ConversionContext to which we want to add
            a constant layer.
        value (Union[int, float, bool, np.ndarray, torch.Tensor]): A literal value, Numpy array,
            or a PyTorch tensor that will be used as value of the added TensorRT Constant layer.
        name (str): Name of the added TensorRT Constant layer.
        dtype (Optional[Union[torch.dtype, np.dtype, TRTDataType]]):
            If a dtype is given, we will convert the type of the given `value` to this dtype.
            int8 is stored as int32, unless target_quantized_type is trt.DataType.INT8.
        min_rank (int): minimum rank of the constant tensor.
        target_quantized_type (Optional[TRTDataType]): If a quantized type is given, we will convert the type of the given `value` to this dtype.
            int8 values become int32 unless this is trt.DataType.INT8, because TensorRT
            accepts an INT8 constant only in front of a dequantize layer or a plugin.
    Returns:
        A TensorRT ITensor that represents the given value.
    """
    with unset_fake_temporarily():

        torch_value = to_torch(value, dtype)
        if torch_value is None:
            raise ValueError(
                f"Cannot convert tensor '{name}' to a TensorRT constant because its value is None."
            )
        if torch_value.dtype == torch.float64:
            raise ValueError(
                "TensorRT does not support float64 (double) precision. To resolve this, please set truncate_double=True in your compilation settings and re-run the model."
            )
        # TensorRT reads an INT8 constant as quantized data, which only a dequantize
        # layer or a plugin may take. int32 holds every int8 value.
        if (
            torch_value.dtype == torch.int8
            and target_quantized_type != trt.DataType.INT8
        ):
            torch_value = torch_value.to(torch.int32)
        # Rank 0 constant is required in IFillLayer inputs.
        if min_rank == 0 and isinstance(value, (int, float, bool)):
            shape = trt.Dims()
        elif list(torch_value.shape) == []:
            shape = trt.Dims()
        else:
            shape = list(torch_value.shape)

        if torch_value.dtype == torch.uint8:
            if is_tensorrt_version_supported("10.8.0"):
                if (
                    target_quantized_type is None
                    or target_quantized_type != trt.DataType.FP4
                ):
                    # Iconstant layer does not support Uint8, it only support that FP4 data packed in uint8
                    raise ValueError(
                        "Currently supported target_quantized_type for uint8 is FP4, got {target_quantized_type=}"
                    )
                shape[-1] = shape[-1] * 2
                weights = to_trt_weights(
                    ctx,
                    torch_value,
                    name,
                    "CONSTANT",
                    "CONSTANT",
                    dtype=trt.DataType.FP4,
                    count=torch_value.numel() * 2,
                )
                constant = ctx.net.add_constant(
                    shape,
                    weights,
                )
                constant.name = name
                return constant.get_output(0)
            else:
                raise ValueError(
                    "Currently FP4 is only supported in TensorRT 10.8.0 and above"
                )
        # Record the weight in ctx for refit and cpu memory reference
        # TensorRT's add_constant doesn't support 0-element tensors,
        # but TRT does support empty tensors at runtime.
        # For empty constants, we create a larger constant and slice it to empty.
        if torch_value.numel() == 0:
            empty_shape = list(torch_value.shape)

            # Create a placeholder shape where each dim is max(1, target_dim)
            # This ensures we can slice to the target empty shape
            # e.g., target [0, 4] -> placeholder [1, 4] -> slice to [0, 4]
            placeholder_shape = [max(1, d) for d in empty_shape]
            placeholder_numel = 1
            for d in placeholder_shape:
                placeholder_numel *= d

            # Create placeholder constant with the required number of elements
            placeholder_value = torch.zeros(placeholder_numel, dtype=torch_value.dtype)
            placeholder_weights = to_trt_weights(
                ctx, placeholder_value, f"{name}_placeholder", "CONSTANT", "CONSTANT"
            )
            placeholder_constant = ctx.net.add_constant(
                tuple(placeholder_shape), placeholder_weights
            )
            placeholder_constant.name = f"{name}_placeholder"

            # Slice to get the empty shape (at least one dimension is 0)
            start = [0] * len(empty_shape)
            stride = [1] * len(empty_shape)
            slice_layer = ctx.net.add_slice(
                placeholder_constant.get_output(0),
                start=start,
                shape=empty_shape,
                stride=stride,
            )
            slice_layer.name = f"{name}_empty_slice"

            return slice_layer.get_output(0)

        # Convert the torch.Tensor to a trt.Weights object
        trt_weights = to_trt_weights(ctx, torch_value, name, "CONSTANT", "CONSTANT")
        constant = ctx.net.add_constant(
            shape,
            trt_weights,
        )
        constant.name = name

        return constant.get_output(0)


def get_trt_tensor(
    ctx: ConversionContext,
    input_val: Any,
    name: str,
    dtype: Optional[Union[torch.dtype, np.dtype, TRTDataType, _enums.dtype]] = None,
    min_rank: int = 1,
    target_quantized_type: Optional[TRTDataType] = None,
) -> TRTTensor:
    """
    Given a value of random type, we try to convert it to a TensorRT ITensor.
    An runtime error is raised if we're not able to do that.
    With the deduplicate_weights setting, a tensor or array is added to the network
    once: converting the same memory, viewed the same way, to the same dtype again,
    while the first value is still alive, returns the same ITensor, so all the layers
    that read a weight share one constant.
    Args:
        ctx (ConversionContext): A TensorRT ConversionContext. If we want to
            add a TensorRT Constant layer, we will add it to this network.
        input_val (Any): An value that we want to convert to a TensorRT ITensor.
        name (str): The name of the created TensorRT Constant layer if there's
            one.
        dtype (Optional[Union[torch.dtype, np.dtype, TRTDataType]]):
            If dtype is provided, the given value will be converted to this dtype.
            int8 is stored as int32, unless target_quantized_type is trt.DataType.INT8.
        min_rank (int): minimum rank of the constant tensor.
        target_quantized_type (Optional[TRTDataType]): If a quantized type is given, we will convert the type of the given `value` to this dtype.
            int8 values become int32 unless this is trt.DataType.INT8, because TensorRT
            accepts an INT8 constant only in front of a dequantize layer or a plugin.
    Returns:
        A TensorRT ITensor that represents the given value.
    """
    key = (
        _constant_key(input_val, dtype, target_quantized_type)
        if ctx.compilation_settings.deduplicate_weights
        else None
    )
    cached = ctx.constant_cache.get(key)
    # Once its source is freed, an entry's memory may hold another value.
    if cached is not None and cached[0]() is not None:
        return cached[1]
    source = input_val

    # If the input is 64-bit, cast it to 32-bit for TRT freezing
    if isinstance(input_val, torch.Tensor) and ctx.compilation_settings.truncate_double:
        if input_val.dtype == torch.float64:
            with unset_fake_temporarily():
                input_val = input_val.to(torch.float32)
    elif isinstance(input_val, np.ndarray) and ctx.compilation_settings.truncate_double:
        if input_val.dtype == np.float64:
            input_val = input_val.astype(np.float32)

    if isinstance(input_val, (torch.Tensor, np.ndarray, int, float, bool)):
        constant = create_constant(
            ctx, input_val, name, dtype, min_rank, target_quantized_type
        )
        if key is not None:
            ctx.constant_cache[key] = (weakref.ref(source), constant)
        return constant
    elif isinstance(input_val, TRTTensor):
        return input_val
    else:
        raise AssertionError(f"Cannot convert {input_val} to TRT constant")


def get_transposed_trt_tensor(
    ctx: ConversionContext,
    value: Union[torch.Tensor, np.ndarray],
    name: str,
    rank: int = 2,
) -> TRTTensor:
    """
    Convert a matrix, such as the weight of a linear layer, to a TensorRT ITensor
    holding its transpose, with leading dimensions of size 1 up to ``rank``. With the
    deduplicate_weights setting, the result is added to the network once and shared,
    like the constant itself (see ``get_trt_tensor``), because TensorRT can keep a
    host copy of a constant for every layer that transposes it. In an engine that is
    not refittable, or built with refit_identical_engine_weights, keep the default
    rank and reshape the result separately for each matrix multiply that reads it.
    That keeps TensorRT from merging identical attention on one input, which can
    crash the TensorRT 10.15 to 11.5 builder when two attention layers then read one
    bfloat16 query (https://github.com/NVIDIA/TensorRT/issues/4963). Other
    refittable builds were not seen to crash, and TensorRT can keep a host copy for
    every reshape there, so they ask for the rank of the matrix multiply and read
    the result as it is, one shared copy per rank.
    Args:
        ctx (ConversionContext): A TensorRT ConversionContext
        value (Union[torch.Tensor, np.ndarray]): A 2-D tensor or array
        name (str): The name of the constant layer, if one is added
        rank (int): The rank of the result, reached with leading dimensions of size 1
    Returns:
        A TensorRT ITensor holding the transpose of ``value``.
    """
    constant = get_trt_tensor(ctx, value, name)
    if (constant, rank) not in ctx.transposed_constants:
        layer = ctx.net.add_shuffle(constant)
        layer.zero_is_placeholder = False
        layer.first_transpose = (1, 0)
        layer.reshape_dims = (1,) * (rank - 2) + tuple(constant.shape)[::-1]
        layer.name = f"{name}_transpose"
        ctx.transposed_constants[constant, rank] = layer.get_output(0)
    return ctx.transposed_constants[constant, rank]


def _constant_key(
    value: Any,
    dtype: Optional[Union[torch.dtype, np.dtype, TRTDataType, _enums.dtype]],
    target_quantized_type: Optional[TRTDataType],
) -> Optional[Hashable]:
    """Identify a tensor or array by the memory it views, how it views it, and the
    dtype it is converted to. Other values return None and are not cached."""
    if isinstance(value, np.ndarray):
        view: Tuple[Any, ...] = (
            value.ctypes.data,
            value.shape,
            value.strides,
            value.dtype,
        )
    # Not isinstance: a tensor subclass need not own the memory it reports, and
    # wrapper subclasses all report address 0.
    elif type(value) in (torch.Tensor, torch.nn.Parameter):
        view = (
            value.data_ptr(),
            tuple(value.shape),
            value.stride(),
            value.dtype,
            value.device,
        )
    else:
        return None
    return view, dtype, target_quantized_type


@overload
def get_positive_dim(
    dim: Union[int, torch.SymInt], dim_size: Union[int, torch.SymInt]
) -> Union[int, torch.SymInt]: ...


@overload
def get_positive_dim(
    dim: Sequence[Union[int, torch.SymInt]], dim_size: Union[int, torch.SymInt]
) -> Tuple[Union[int, torch.SymInt], ...]: ...


def get_positive_dim(
    dim: Union[int, torch.SymInt, Sequence[Union[int, torch.SymInt]]],
    dim_size: Union[int, torch.SymInt],
) -> Union[int, torch.SymInt, Tuple[Union[int, torch.SymInt], ...]]:
    """
    Given an integer/SymInt number or tuple that represents dimension(s) in the array,
    transform it to a positive integer dim if it's negative.
    Otherwise, truncate it to the dimension size

    Args:
        dim (Union[int, torch.SymInt, Sequence[Union[int, torch.SymInt]]]):
            A integer/SymInt or Sequence of integer/SymInt values that represent
            dimension(s) in an array.
        dim_size (Union[int, torch.SymInt]): The size of the dimension in the array.

    Returns:
        A positive integer/SymInt or tuple of integer/SymInt values that represent
        the same dimension as the given dim.
    """

    def positive_dim(d: Union[int, torch.SymInt]) -> Union[int, torch.SymInt]:
        if isinstance(d, torch.SymInt) or isinstance(dim_size, torch.SymInt):
            return torch.sym_ite(d < 0, d % dim_size, torch.sym_min(d, dim_size))
        else:
            if d < 0:
                return d % dim_size
            else:
                return min(d, dim_size)

    return (
        positive_dim(dim)
        if isinstance(dim, (int, torch.SymInt))
        else tuple(positive_dim(d) for d in dim)
    )


def enforce_tensor_types(
    type_dictionary: Dict[Union[int, str], Tuple[Union[TRTTensor, np.ndarray], ...]],
    promote: bool = True,
) -> Callable[[DynamoConverterImplSignature], DynamoConverterImplSignature]:
    """Decorator to enforce tensor types for input arguments to converters

    Keys in the type dictionary must be integers if they refer to a positional
    argument in args, or strings if they refer to a keyword argument in kwargs

    Values must be tuples of data types denoting the approved data types for a given position
    The approved types are TRTTensor, np.ndarray, and torch.Tensor.

    Note: torch.Tensor cannot be present without np.ndarray

    The promote argument controls whether tensors will be promoted if they are of the
    incorrect format
    """
    assert all(
        isinstance(key, (int, str)) for key in type_dictionary
    ), "Invalid key for type enforcement"
    assert all(
        (
            isinstance(val, tuple)
            and not (torch.Tensor in val and np.ndarray not in val)
            and all((dtype in (TRTTensor, np.ndarray, torch.Tensor)) for dtype in val)
        )
        for val in type_dictionary.values()
    ), (
        "Invalid value(s) specified in type enforcement."
        "Note that torch.Tensor cannot be present as a type without np.ndarray."
    )

    def wrapper(func: DynamoConverterImplSignature) -> DynamoConverterImplSignature:
        @functools.wraps(func)
        def convert_with_type_enforcement(
            ctx: ConversionContext,
            target: Target,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
            name: str,
        ) -> Union[TRTTensor, Sequence[TRTTensor]]:
            new_args = args
            new_kwargs = {**kwargs}
            new_value = None

            # Go through type dictionary and promote types accordingly
            for index, approved_dtypes in type_dictionary.items():
                # Referencing an arg
                if isinstance(index, int):
                    candidate = args[index]
                # Referencing a kwarg
                elif isinstance(index, str):
                    candidate = kwargs[index]

                # If the candidate Tensor is already an approved type, do nothing
                if isinstance(candidate, approved_dtypes):
                    continue
                # If the candidate Tensor is not an approved type, but promotion is disabled, error
                elif not promote:
                    raise AssertionError(
                        f"Detected argument at index {index} had type {type(candidate)} "
                        f"which is not one of the approved types {approved_dtypes}"
                    )

                promoted = False

                # Type-promotion preference order depends on tuple order
                for dtype in approved_dtypes:
                    # Currently, we do not cast to Torch tensor, due to issues with such casts
                    # in FakeTensor contexts
                    if dtype == np.ndarray and not isinstance(candidate, TRTTensor):
                        new_value = to_numpy(candidate)
                        promoted = True
                        break
                    # As a fallback, freeze tensors to IConstantLayers if they cannot be handled as Numpy arrays
                    elif dtype == TRTTensor:
                        _LOGGER.debug(
                            f"Freezing tensor {name}_constant_{index} to TRT IConstantLayer"
                        )
                        # If the candidate is a scalar Numpy array, handle it accordingly
                        if isinstance(candidate, np.ndarray) and candidate.shape == ():
                            _LOGGER.debug(
                                f"Scalar numpy detected at {name}_constant_{index}, adding rank (1,)"
                            )
                            # Convert the scalar to a 1D array (with a single element)
                            candidate = np.expand_dims(candidate, axis=0)
                        new_value = get_trt_tensor(
                            ctx, candidate, name + f"_constant_{index}"
                        )
                        promoted = True
                        break

                if not promoted:
                    raise AssertionError(
                        f"Argument {candidate} at index {index} was not able to be "
                        f"converted to one of the following types: {approved_dtypes}"
                    )

                # Reassemble args or kwargs if the value was modified
                if isinstance(index, int):
                    new_args = new_args[:index] + (new_value,) + new_args[index + 1 :]
                elif isinstance(index, str):
                    new_kwargs[index] = new_value

            return func(ctx, target, new_args, new_kwargs, name)

        return convert_with_type_enforcement

    return wrapper


def to_numpy(
    value: Optional[Union[torch.Tensor, np.ndarray, int, float, bool]],
    dtype: Optional[Union[torch.dtype, np.dtype, TRTDataType, _enums.dtype]] = None,
) -> Optional[np.ndarray]:
    """
    Convert a PyTorch Tensor, Numpy array, or scalar to a Numpy Array. If the tensor is
    quantized it will be dequantized first.
    Args:
        value (Optional[Union[torch.Tensor, np.ndarray, int, float, bool]]):
            A PyTorch tensor, Numpy array, int, float, or bool
        dtype (Optional[Union[torch.dtype, np.dtype, TRTDataType]]):
            If a dtype is given, we will convert the type of the given `value` to this dtype.
    Returns:
        A Numpy array or None, if the input was None.
    """
    with unset_fake_temporarily():
        output = None

        if value is None or isinstance(value, np.ndarray):
            output = value

        elif isinstance(value, torch.Tensor):
            if value.is_quantized:
                value = value.dequantize()
            elif value.dtype == torch.bfloat16:
                # TODO: Remove when numpy has a BF16 type
                _LOGGER.warning(
                    "Requested a conversion of bfloat16 tensor from torch to numpy which isn't supported. Casting this tensor to FP32 precision currently. Please use to_torch() API for better data representation",
                )
                value = value.to(torch.float)

            output = value.cpu().detach().contiguous().numpy()

        elif isinstance(value, int):
            output = np.array([value], dtype=np.int32)

        elif isinstance(value, float):
            output = np.array([value], dtype=np.float32)

        elif isinstance(value, bool):
            output = np.array([value], dtype=np.bool_)

        if isinstance(output, np.ndarray) or output is None:
            return (
                output
                if (dtype is None or output is None)
                else output.astype(
                    _enums.dtype._from(dtype).to(np.dtype, use_default=True)
                )
            )
        else:
            raise AssertionError(
                f"to_numpy can only be called on None, bool, int, float, np.ndarray, or torch.Tensor, got: {value}"
            )


def to_torch(
    value: Optional[Union[torch.Tensor, np.ndarray, int, float, bool]],
    dtype: Optional[Union[torch.dtype, np.dtype, TRTDataType, _enums.dtype]] = None,
) -> Optional[torch.Tensor]:
    """
    Convert a Numpy array, or scalar to a PyTorch tensor and move it to CPU
    Args:
        value (Optional[Union[torch.Tensor, np.ndarray, int, float, bool]]):
            A PyTorch tensor, Numpy array, int, float, or bool
        dtype (Optional[Union[torch.dtype, np.dtype, TRTDataType]]):
            If a dtype is given, we will convert the type of the given `value` to this dtype.
    Returns:
        A PyTorch tensor or None, if the input was None.
    """

    cpu_device = torch.device("cpu")
    torch_dtype = (
        _enums.dtype._from(dtype).to(torch.dtype, use_default=True) if dtype else None
    )

    with unset_fake_temporarily():
        if value is None:
            return None

        elif isinstance(value, torch.Tensor):
            output = value.to(cpu_device).contiguous()

        elif isinstance(value, np.ndarray):
            output = torch.from_numpy(value).to(cpu_device).contiguous()

        elif isinstance(value, int):
            output = torch.tensor([value], device=cpu_device, dtype=torch.int32)

        elif isinstance(value, float):
            output = torch.tensor([value], device=cpu_device, dtype=torch.float32)

        elif isinstance(value, bool):
            output = torch.tensor([value], device=cpu_device, dtype=torch.bool)

        else:
            raise AssertionError(
                f"to_torch can only be called on None, bool, int, float, np.ndarray, or torch.Tensor, got an object of type: {type(value)}"
            )

        return output.to(torch_dtype) if torch_dtype else output


def flatten_dims(
    input: Sequence[Union[TRTTensor, torch.Tensor, np.ndarray]],
    start_dim: int,
    end_dim: int,
) -> Tuple[int, ...]:
    """
    Given an input, start and end indices of dimension,
    this function will return a flattened new shape.

    Args:
        input (Sequence[Union[TRTTensor, torch.Tensor, np.ndarray]]):
            an input value waiting to be flattened
        start_dim (int): the first dim to flatten
        end_dim (int): the last dim to flatten (this dim is included)

    Returns:
        Tuple[int]: new_shape
    """
    shape = input.shape
    dim_size = len(shape)
    # As in torch.flatten, a 0-d input becomes one element.
    if dim_size == 0:
        return (1,)
    start_dim = get_positive_dim(start_dim, dim_size)
    end_dim = get_positive_dim(end_dim, dim_size)

    num_elements = 1
    for i in range(start_dim, end_dim + 1):
        num_elements *= shape[i]

    new_shape = tuple(shape[:start_dim]) + (num_elements,) + tuple(shape[end_dim + 1 :])

    return new_shape


def append(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    original_tensor: TRTTensor,
    new_value: Union[TRTTensor, int, float, torch.Tensor, np.ndarray],
    dim: int = 0,
) -> TRTTensor:
    """
    Append a new value to the last of the original tensor along the specified dimension (default 0).
    For example, if the original tensor is [1, 2, 3], the new value is 4, and the dim is 0,
    the new tensor will be [1, 2, 3, 4].

    Args:
        ctx (ConversionContext): A ConversionContext containing the TensorRT network
        target (Target): Target of calling node
        source_ir (Optional[SourceIR]): SourceIR of calling converter
        name (str): Name of the calling layer
        original_tensor (TRTTensor): A TRTTensor to append the new value to
        new_value (Union[TRTTensor, int, float, torch.Tensor, np.ndarray]): A new value to append
        dim (int, optional): Dimension to append the new value. Defaults to 0.

    Returns:
        TRTTensor: A new TRTTensor that is the result of appending the new value to the original tensor
    """
    if isinstance(new_value, (int, float)):
        new_value = np.array([new_value])
    new_value = get_trt_tensor(ctx, new_value, name, original_tensor.dtype)

    return impl.cat.cat(
        ctx,
        target,
        source_ir,
        f"{name}_concat",
        [original_tensor, new_value],
        get_positive_dim(dim, len(original_tensor.shape)),
    )


def set_item(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    original_tensor: TRTTensor,
    index: int,
    new_value: Union[TRTTensor, int, float, torch.Tensor, np.ndarray],
) -> TRTTensor:
    """
    Set a new value to the original tensor at the specified index. For example,
    if the original tensor is [1, 2, 3], the new value is 4, and the index is 1,
    the new tensor will be [1, 4, 3].
    If the index is out of bound, the new value will be appended to the end.

    Args:
        ctx (ConversionContext): A ConversionContext containing the TensorRT network
        target (Target): Target of calling node
        source_ir (Optional[SourceIR]): SourceIR of calling converter
        name (str): Name of the calling layer
        original_tensor (TRTTensor): A TRTTensor to set the new value to
        index (int): The index to set the new value
        new_value (Union[TRTTensor, int, float, torch.Tensor, np.ndarray]): A new value to set

    Returns:
        TRTTensor: A new TRTTensor that is the result of setting the new value to the original tensor
    """
    if isinstance(new_value, (int, float)):
        new_value = np.array([new_value])
    new_value = get_trt_tensor(ctx, new_value, name, original_tensor.dtype)

    len_original_tensor = original_tensor.shape[0]
    index = get_positive_dim(index, len_original_tensor)

    front_tensor = impl.slice.slice_op(
        ctx,
        target,
        source_ir,
        f"{name}_slice_front",
        original_tensor,
        dim=0,
        start=0,
        stop=index,
        step=1,
    )
    rear_tensor = impl.slice.slice_op(
        ctx,
        target,
        source_ir,
        f"{name}_slice_rear",
        original_tensor,
        dim=0,
        start=index + 1,
        stop=len_original_tensor,
        step=1,
    )

    ans = impl.cat.cat(
        ctx,
        target,
        source_ir,
        f"{name}_concat",
        [front_tensor, new_value, rear_tensor],
        0,
    )
    return ans


def calculate_strides(shape: Sequence[int]) -> Sequence[int]:
    """
    Calculate the strides for a given shape of a multi-dimensional array.

    The output stride for each dimension indicates the number of elements to skip in
    memory to move to the next element along that dimension. The last dimension always
    has a stride of 1 because elements are stored contiguously along this dimension.

    Example:
        For a 3-dimensional array with shape [2, 3, 4]:
        - shape = [2, 3, 4]
        - The function will calculate the strides as follows:
            1. Initialize strides: [1, 1, 1]
            2. Calculate strides for each dimension from right to left:
               - For i = 1: strides[1] = strides[2] * shape[2] = 1 * 4 = 4
               - For i = 0: strides[0] = strides[1] * shape[1] = 4 * 3 = 12
            - Final strides: [12, 4, 1]

        Therefore, the output will be [12, 4, 1].

        This means:
        - To move along the first dimension, skip 12 elements.
        - To move along the second dimension, skip 4 elements.
        - To move along the third dimension, skip 1 element.
    """
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def broadcast(
    ctx: ConversionContext,
    a: TRTTensor,
    b: TRTTensor,
    a_name: str,
    b_name: str,
    preset_diff: int = 0,
) -> Tuple[TRTTensor, TRTTensor]:
    """
    Broadcast two TensorRT tensors to the same number of dimensions by
    prepending 1s to the tensor with less number of dimensions.

    Args:
        ctx (ConversionContext): A ConversionContext containing the TensorRT network
        a (TRTTensor): A TensorRT ITensor.
        b (TRTTensor): A TensorRT ITensor.
        a_name (str): Name of tensor a.
        b_name (str): Name of tensor b.
        preset_diff (int): The difference of number of dimensions after broadcast.
            A positive number means after broadcast, tensor `a` would have `preset_diff`
            more dimensions than `b`. This is used in matmul, since we need to broadcast
            tensors but not always to the same number of dimension. The reason is that
            matmul supports Matrix x Vector and in this case broadcasted vector should
            have 1 less number of dimensions than the matrix tensor.

    Returns:
        Two TensorRT ITensors that are broadcasted to the same number of dimensions.
    """
    a_shape = tuple(a.shape)
    b_shape = tuple(b.shape)

    diff = len(a_shape) - len(b_shape) - preset_diff
    if diff > 0:
        b = prepend_ones(ctx, b, f"{b_name}_broadcast", diff)
    elif diff < 0:
        a = prepend_ones(ctx, a, f"{a_name}_broadcast", -diff)

    return a, b


def get_axes_for_reduce_op(
    dim: Union[int, Sequence[int]],
) -> int:
    """
    TensorRT reduce layer relies on the binary representation of axes to
    determine which dims to reduce. For example, if we want to reduce on
    dim 1 and 2 then axes should be 6(110).

    Args:
        dim (Union[int, Sequence[int]]): An integer or a sequence of integers
            that will be used to generate axes for TensorRT.

    Returns:
        An integer which binary form can be used as axes for TensorRT reduce
        layer.
    """
    if isinstance(dim, int):
        dim = (dim,)

    axes = 0
    for d in dim:
        axes |= 1 << d

    return axes


def has_dynamic_shape(shape: Shape) -> bool:
    """
    Determine if the given shape has dynamic dim. i.e. if there're -1 in shape.

    Args:
        shape (Shape): Shape of a tensor. Essentially is a sequence of integers.

    Returns:
        A boolean value indicates whether there's dynamic dim in the shape.
    """
    count = 0
    for s in shape:
        count += 1 if s == -1 else 0
    return count > 0


def prepend_ones(
    ctx: ConversionContext,
    tensor: TRTTensor,
    name: str,
    num_prepend_ones: int,
) -> TRTTensor:
    """
    Prepend 1s to the shape of TensorRT ITensor `tensor`.

    Args:
        ctx (ConversionContext): A ConversionContext containing the TensorRT network
        tensor (TRTTensor): A TensorRT tensor.
        name (str): Name of the TensorRT Shuffle layer which is used to prepend
            1s.
        num_prepend_ones (int): Number of 1s that will be prepend.

    Returns:
        A Tensorrt ITensor which contains the same value as `tensor` but with
        more 1s prepended to the beginning of `tensor` shape.
    """
    layer = ctx.net.add_shuffle(tensor)
    # The new shape is the old one shifted right, so a 0 is a size, not a copy.
    layer.zero_is_placeholder = False

    # If there're dynamic dim in tensor's shape, we need to use shape layer to
    # compute the final shape.
    if has_dynamic_shape(tensor.shape):
        tensor_shape_layer = ctx.net.add_shape(tensor)
        tensor_shape = tensor_shape_layer.get_output(0)
        tensor_shape = cast_trt_tensor(
            ctx, tensor_shape, trt.int32, name + "shape_casted", "shape"
        )
        tensor_shape_layer.name = f"{name}_broadcast_orig_shape"
        prepend_shape_layer = ctx.net.add_constant(
            (num_prepend_ones,), np.ones((num_prepend_ones,), dtype=np.int32)
        )
        prepend_shape_layer.name = f"{name}_broadcast_prepend_ones"
        reshape_dim_layer = ctx.net.add_concatenation(
            [prepend_shape_layer.get_output(0), tensor_shape]
        )
        reshape_dim_layer.axis = 0
        reshape_dim_layer.name = f"{name}_broadcast_final_shape"
        layer.set_input(1, reshape_dim_layer.get_output(0))
    else:
        layer.reshape_dims = (1,) * num_prepend_ones + tuple(tensor.shape)

    layer.name = name
    return layer.get_output(0)


def set_layer_name(
    layer: TRTLayer,
    target: Union[Target, torch.nn.Module, str],
    name: str,
    source_ir: Optional[SourceIR] = None,
) -> None:
    """
    Set the TensorRT layer name to "[TensorRT Layer Type]_[Original Op Name]_[FX Node Name with Suffix]"

    Args:
        layer (TRTLayer): A TensorRT layer of which we want to set the name.
        target (Target): A fx node.target or submodule. For call_function node, it's the function that
            the node represents.
        name (str): Consists of fx node.name with optional suffix.
        source_ir: (Optional[SourceIR]): The IR producing the op.
    """

    source_ir = source_ir if source_ir is not None else SourceIR.UNKNOWN

    target_name = (
        f"{source_ir}_ops.{target}"
        if isinstance(target, str)
        else f"{source_ir}_ops.{target.__name__}"
    )
    layer.name = f"[{layer.type.name}]-[{target_name}]-[{name}]"


def args_bounds_check(
    args: Tuple[Argument, ...], i: int, replacement: Optional[Any] = None
) -> Any:
    return args[i] if len(args) > i and args[i] is not None else replacement


def promote_trt_tensors_to_same_dtype(
    ctx: ConversionContext, lhs: TRTTensor, rhs: TRTTensor, name_prefix: str
) -> tuple[TRTTensor, TRTTensor]:
    """
    Promotes two TensorRT tensors to a common data type to ensure type compatibility
    during operations (e.g., select, where, etc.), following simplified PyTorch promotion rules.

    Args:
        ctx: Conversion context containing the TRT network definition.
        lhs: The left-hand-side TensorRT tensor.
        rhs: The right-hand-side TensorRT tensor.
        name_prefix: A prefix string used to name any cast operations.

    Returns:
        A tuple of (lhs_cast, rhs_cast) TensorRT tensors, both cast to the promoted dtype.
    """

    # bfloat16 must be treated as float; omitting it sends bf16 pairs to int32.
    float_types = {trt.float16, trt.bfloat16, trt.float32}

    lhs_is_float = lhs.dtype in float_types
    rhs_is_float = rhs.dtype in float_types

    # Case 1: If either tensor is a float, promote to the wider float type
    if lhs_is_float or rhs_is_float:
        # Prefer float32 if either tensor is float32
        if lhs.dtype == trt.float32 or rhs.dtype == trt.float32:
            promoted_dtype = trt.float32
        elif lhs_is_float and rhs_is_float and lhs.dtype != rhs.dtype:
            # float16/bfloat16: neither contains the other; widen like torch.
            promoted_dtype = trt.float32
        else:
            # Same float dtype, or float vs int: keep the float.
            promoted_dtype = lhs.dtype if lhs_is_float else rhs.dtype
    elif lhs.dtype == trt.bool and rhs.dtype == trt.bool:
        # Case 2: If both tensors are bool types, preserve bool
        promoted_dtype = trt.bool
    elif trt.int64 in (lhs.dtype, rhs.dtype):
        # Case 3: int64 with another integer or bool stays int64 instead of narrowing
        promoted_dtype = trt.int64
    else:
        # Case 4: Other integer or bool pairs promote to int32
        promoted_dtype = trt.int32

    # Cast both tensors to the promoted dtype
    lhs_cast = cast_trt_tensor(ctx, lhs, promoted_dtype, f"{name_prefix}lhs_cast")
    rhs_cast = cast_trt_tensor(ctx, rhs, promoted_dtype, f"{name_prefix}rhs_cast")

    return lhs_cast, rhs_cast
