# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# mypy: disallow-untyped-decorators=False

import functools
import importlib.util
import logging
import math
import operator
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np
import torch
from packaging.version import Version
from tensorrt import ITensor as TRTTensor
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.symbolic_shapes import is_concrete_int, statically_known_true
from torch.fx.node import Argument, Node, Target
from torch_tensorrt import ENABLED_FEATURES, _enums
from torch_tensorrt._utils import (
    is_tensorrt_rtx_version_supported,
    is_tensorrt_version_supported,
    trt_rtx_targets_turing,
)
from torch_tensorrt.dynamo import _defaults
from torch_tensorrt.dynamo._defaults import GROUPED_MM_DENSE_MAX_MACS
from torch_tensorrt.dynamo._meta_keys import NUM_SORT_KEY_VALUES, key_chain
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_ATEN_CONVERTERS,
    DYNAMO_CONVERTERS,
    ConverterPriority,
    dynamo_tensorrt_converter,
    has_static_shapes_in_args,
    node_has_dynamic_shapes,
    validator_state,
)
from torch_tensorrt.dynamo.conversion.converter_utils import (
    UINT8_DATA_MOVEMENT_OPS,
    args_bounds_check,
    cast_trt_tensor,
    enforce_tensor_types,
    extend_attr_to_tuple,
    get_positive_dim,
    is_cpu_scalar,
    is_only_operator_on_placeholder,
    node_dtype,
    node_meta,
)
from torch_tensorrt.dynamo.partitioning._global_partitioner import (
    TorchTensorRTOperatorSupport,
)
from torch_tensorrt.dynamo.utils import DYNAMIC_DIM, extract_var_range_info

_LOGGER: logging.Logger = logging.getLogger(__name__)


def get_ir(target: Target) -> SourceIR:
    target_module = getattr(target, "__module__", "None")
    if any(
        target_module.startswith(prefix)
        for prefix in ("torch.ops.aten", "torch._ops.aten")
    ):
        return SourceIR.ATEN
    elif any(
        target_module.startswith(prefix)
        for prefix in ("torch.ops.prims", "torch._ops.prims")
    ):
        return SourceIR.PRIM
    elif target_module.startswith("torch.nn"):
        return SourceIR.NN

    return SourceIR.UNKNOWN


def one_user_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # Validate only one user, which is a getitem node that accesses the first element in the list
    return (
        len(node.users) == 1
        and list(node.users)[0].target == operator.getitem
        and list(node.users)[0].args[1] == 0
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.native_batch_norm.default,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.batch_norm.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(torch.ops.aten.batch_norm, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_batch_norm(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.batch_norm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        weight=args[1],
        bias=args[2],
        running_mean=args[3],
        running_var=args[4],
        training=args[5],
        momentum=args[6],
        eps=args[7],
        cudnn_enabled=args_bounds_check(args, 8, True),
        return_mean_rstd=(target == torch.ops.aten.native_batch_norm.default),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._native_batch_norm_legit_no_training.default,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_batch_norm_legit_no_training(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.batch_norm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        weight=args[1],
        bias=args[2],
        running_mean=args[3],
        running_var=args[4],
        training=False,
        momentum=args[5],
        eps=args[6],
        cudnn_enabled=False,
        return_mean_rstd=(
            target == torch.ops.aten._native_batch_norm_legit_no_training.default
        ),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._native_batch_norm_legit.no_stats,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_batch_norm_legit_no_stats(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.batch_norm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        weight=args[1],
        bias=args[2],
        training=args[3],
        momentum=args[4],
        eps=args[5],
        return_mean_rstd=True,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.native_layer_norm.default,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_native_layer_norm(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.native_layer_norm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        normalized_shape=args[1],
        weight=args_bounds_check(args, 2),
        bias=args_bounds_check(args, 3),
        eps=args[4],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.native_group_norm.default,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_native_group_norm(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.native_group_norm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        weight=args_bounds_check(args, 1),
        bias=args_bounds_check(args, 2),
        N=args[3],
        C=args[4],
        HxW=args[5],
        group=args[6],
        eps=args[7],
    )


def parse_cat_args(
    args: Tuple[Argument, ...], kwargs: Dict[str, Any]
) -> Tuple[List[Any], int]:
    """
    Process inputs for torch.ops.aten.cat.default.

    Handles these valid patterns:
      1. args = ((t1, t2, ...), dim)
      2. args = ((t1, t2, ...),), kwargs = {dim: X} with optional dim in kwargs

    Returns:
        (input_tensors, dim)
        input_tensors: tuple of tensor arguments
        dim: integer concatenation dimension (default 0)
    """

    if len(args) > 1 and isinstance(args[0], (list, tuple)):
        input_tensors = list(args[0])
        dim = args_bounds_check(args, 1, 0)

    else:
        # If single arg is itself a tuple/list, unwrap it
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            input_tensors = list(args[0])
        else:
            input_tensors = list(args)

        dim = kwargs.get("dim", 0)

    return input_tensors, dim


def _is_rank1_empty_shape(shape: Sequence[int]) -> bool:
    """Is this the shape of a rank-1 empty tensor, as torch.tensor([]) produces?"""
    return len(shape) == 1 and statically_known_true(shape[0] == 0)


def _is_rank1_empty(value: Any) -> bool:
    """Is this operand a rank-1 empty tensor, as torch.tensor([]) produces?"""
    shape = getattr(value, "shape", None)
    return shape is not None and _is_rank1_empty_shape(shape)


def _promoted_dtype(operands: Sequence[Any]) -> Optional[_enums.dtype]:
    """The dtype torch.cat would produce over these operands.

    A rank-1 empty operand contributes nothing to the shape but still takes part in
    dtype promotion, so this has to run over the operands before any are dropped.
    Returns None when they already agree, leaving the existing behaviour alone.
    """
    dtypes = []
    for operand in operands:
        dtype = getattr(operand, "dtype", None)
        if dtype is None:
            return None
        dtypes.append(_enums.dtype._from(dtype).to(torch.dtype))
    if not dtypes or all(dtype == dtypes[0] for dtype in dtypes):
        return None
    return _enums.dtype._from(functools.reduce(torch.promote_types, dtypes))


def cat_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    """
    Validator for torch.cat operation with empty tensor handling.

    PyTorch allows torch.tensor([]) (shape (0,)) to be concatenated with higher-dimensional
    tensors, but TensorRT requires all inputs to have the same rank. A rank-1 empty operand
    holds no elements, so aten_ops_cat leaves it out and the ranks then agree.

    Example valid case: cat([(3, 4), (0,)], dim=0) - the empty operand is dropped
    Example invalid case: cat([(0,), (2, 3), (2, 3, 4)], dim=0) - the operands that hold
    elements still disagree on rank after the empty one is dropped
    """
    # Use parse_cat_args to properly extract inputs (handles both args and kwargs patterns)
    inputs, _ = parse_cat_args(node.args, node.kwargs)

    if len(inputs) < 2:
        return True

    # Collect metadata for all inputs
    input_metas = []
    input_dtypes = []
    for inp in inputs:
        if isinstance(inp, TRTTensor):
            # TRTTensor has shape directly
            input_metas.append(inp.shape)
            input_dtypes.append(inp.dtype)
        else:
            # For nodes, get metadata
            meta = getattr(inp, "meta", {})
            meta_data = meta.get("val", meta.get("tensor_meta"))
            if meta_data is None:
                # Can't validate without metadata, allow it
                return True
            shape = tuple(meta_data.shape)
            input_metas.append(shape)
            input_dtypes.append(meta_data.dtype)

    # Dropping an empty operand also drops it from dtype promotion, so aten_ops_cat works
    # the promoted dtype out over every operand and passes it through. TensorRT has no
    # float64, so if the promotion lands there and truncate_double is not set, the build
    # fails on a graph that used to fall back. Refuse it here instead.
    if any(_is_rank1_empty_shape(tuple(shape)) for shape in input_metas):
        try:
            promoted = functools.reduce(torch.promote_types, input_dtypes)
        except TypeError:
            promoted = None
        if promoted == torch.float64 and not (
            settings is not None and settings.truncate_double
        ):
            _LOGGER.debug(
                "Concatenation rejected by TRT, dropping the empty operand promotes to "
                "float64, which needs truncate_double. Falling back to PyTorch"
            )
            return False

    # Check for the specific problematic case:
    # 1D empty tensor (0,) being concatenated with higher-dimensional tensors
    ranks = [len(shape) for shape in input_metas]
    # If all ranks are the same, it's fine (PyTorch and TensorRT both handle this)
    if len(set(ranks)) == 1:
        return True
    # A rank-1 empty operand holds no elements, so leaving it out of the
    # concatenation gives the same result. Accept the node when the operands that
    # do hold elements agree on rank; aten_ops_cat drops the empty ones before
    # building the layer.
    non_empty = [shape for shape in input_metas if not _is_rank1_empty_shape(shape)]
    if len({len(shape) for shape in non_empty}) == 1:
        return True
    # Reaching here means the operands that survive still disagree on rank, which
    # TensorRT cannot concatenate, so name those rather than the empty one.
    _LOGGER.debug(
        f"Concatenation rejected by TRT, operands {non_empty} do not all have the same "
        f"rank. TensorRT requires every operand to have the same rank. Falling back to PyTorch"
    )
    return False


@dynamo_tensorrt_converter(
    torch.ops.aten.cat.default,
    capability_validator=cat_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_cat(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    inputs, dim = parse_cat_args(args, kwargs)
    # TensorRT requires every operand to have the same rank, so a rank-1 empty operand
    # has to go. It holds no elements, so leaving it out does not change the result,
    # but torch.cat still counts it when it promotes the output dtype: concatenating
    # torch.tensor([]), which is float32, onto a float16 tensor produces float32. Work
    # the promoted dtype out over every operand and pass it through, or the engine
    # builds the concatenation in the survivors' narrower type and overflows.
    non_empty = [operand for operand in inputs if not _is_rank1_empty(operand)]
    cast_dtype = None
    if non_empty and len(non_empty) != len(inputs):
        cast_dtype = _promoted_dtype(inputs)
        # TensorRT has no float64. The validator only lets float64 reach here when
        # truncate_double is set, which means the caller accepts float32, so map it.
        if cast_dtype is not None and cast_dtype.to(torch.dtype) == torch.float64:
            cast_dtype = _enums.dtype._from(torch.float32)
        inputs = non_empty
    return impl.cat.cat(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=inputs,
        dim=dim,
        cast_dtype=cast_dtype,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.embedding.default,
    supports_dynamic_shapes=True,
)
def aten_ops_embedding(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.embedding.embedding(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[1],
        weight=args[0],
    )


def embedding_bag_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # Embedding bag op is not refitable
    if settings and not settings.immutable_weights:
        return False

    if not one_user_validator(node):
        return False
    meta = node.args[1].meta
    indices = meta.get("tensor_meta")
    if indices is None:
        indices = meta.get("val")
    if indices is None:
        return False
    return len(indices.shape) == 1  # currently only support 1D indices


@dynamo_tensorrt_converter(
    torch.ops.aten.embedding_bag.default,
    capability_validator=embedding_bag_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._embedding_bag.default,
    capability_validator=embedding_bag_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (TRTTensor,),
    }
)
def aten_ops_embedding_bag(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.embedding.embedding_bag(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        weight=args[0],
        indices=args[1],
        offsets=args[2],
        mode=args_bounds_check(args, 4, 0),
        per_sample_weights=args_bounds_check(args, 6, None),
        include_last_offset=args_bounds_check(args, 7, False),
    )


@dynamo_tensorrt_converter(operator.mod, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.fmod.Scalar, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.fmod.Tensor, supports_dynamic_shapes=True)
def aten_ops_fmod(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.fmod(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        output_dtype=node_dtype(ctx.current_node),
    )


@dynamo_tensorrt_converter(torch.ops.aten.grid_sampler, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.grid_sampler_2d, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(
    torch.ops.aten.grid_sampler.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.grid_sampler_2d.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (TRTTensor,),
    }
)
def aten_ops_grid(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.grid.grid(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        grid=args[1],
        interpolation_mode=args[2],
        padding_mode=args[3],
        align_corners=args[4],
    )


@dynamo_tensorrt_converter(torch.ops.aten.relu.default, supports_dynamic_shapes=True)
def aten_ops_relu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.relu(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.hardtanh.default, supports_dynamic_shapes=True
)
def aten_ops_hardtanh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.hardtanh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, -1.0),
        args_bounds_check(args, 2, 1.0),
    )


def _get_glu_dim(args: Tuple[Argument, ...], kwargs: Mapping[str, Argument]) -> int:
    return cast(int, kwargs.get("dim", args_bounds_check(args, 1, -1)))


def glu_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    input_meta = node.args[0].meta
    input_val = input_meta.get("tensor_meta")
    if input_val is None:
        input_val = input_meta.get("val")
    if input_val is None:
        _LOGGER.warning(
            "Meta information of input is missing. Unable to validate GLU's "
            "split dimension, falling back to PyTorch operation."
        )
        return False

    input_shape = input_val.shape
    dim = get_positive_dim(_get_glu_dim(node.args, node.kwargs), len(input_shape))
    split_dim_size = input_shape[dim]

    return (
        isinstance(split_dim_size, int)
        and split_dim_size > 0
        and split_dim_size % 2 == 0
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.glu.default,
    capability_validator=glu_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_glu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    input_val = args[0]
    dim = get_positive_dim(_get_glu_dim(args, kwargs), len(input_val.shape))
    split_size = input_val.shape[dim] // 2
    first, second = impl.split.split(
        ctx, target, SourceIR.ATEN, f"{name}_split", input_val, split_size, dim
    )
    gated = impl.activation.sigmoid(
        ctx, target, SourceIR.ATEN, f"{name}_sigmoid", second
    )
    return impl.elementwise.mul(ctx, target, SourceIR.ATEN, f"{name}_mul", first, gated)


@dynamo_tensorrt_converter(torch.ops.aten.sigmoid.default, supports_dynamic_shapes=True)
def aten_ops_sigmoid(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.sigmoid(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
@dynamo_tensorrt_converter(torch.ops.aten.sym_size.int, supports_dynamic_shapes=True)
def aten_ops_symsize_int(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shape.shape(ctx, target, SourceIR.ATEN, name, args[0], args[1])


@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
@dynamo_tensorrt_converter(
    torch.ops.aten.sym_numel.default, supports_dynamic_shapes=True
)
def aten_ops_sym_numel(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shape.numel(ctx, target, SourceIR.ATEN, name, args[0])


def index_dtype_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    index = node.args[1]
    for ind in index:
        if ind is not None:
            val = ind.meta.get("val")
            if val is not None and val.dtype not in (
                torch.int32,
                torch.int64,
                torch.bool,
            ):
                return False
    return True


def index_nonbool_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # for thor and tensorrt_rtx, we don't support boolean indices, due to nonzero op not supported
    if ENABLED_FEATURES.tensorrt_rtx:
        index = node.args[1]
        for ind in index:
            if ind is not None:
                val = ind.meta.get("val")
                if val is not None and val.dtype == torch.bool:
                    return False
    return True


def index_has_bool_indices(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Returns True if any index tensor is boolean."""
    index = node.args[1]
    for ind in index:
        if ind is not None:
            val = ind.meta.get("val")
            if val is None and ind.op == "get_attr":
                # fx.symbolic_trace embeds constant tensors as get_attr nodes
                # without meta["val"]; fetch the actual tensor from the module.
                try:
                    attr = ind.graph.owning_module
                    for part in ind.target.split("."):
                        attr = getattr(attr, part)
                    val = attr
                except AttributeError:
                    pass
            if val is not None and val.dtype == torch.bool:
                return True
    return False


# Integer indexing: output shape is deterministic (depends on index tensor
# shape, not values), so no output allocator is needed. This is the common
# case and is checked first via HIGH priority.
@dynamo_tensorrt_converter(
    torch.ops.aten.index.Tensor,
    capability_validator=lambda node, settings: (
        index_dtype_validator(node, settings)
        and not index_has_bool_indices(node, settings)
    ),
    priority=ConverterPriority.HIGH,
    supports_dynamic_shapes=True,
    requires_output_allocator=False,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_index(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


# Boolean indexing: internally uses nonzero() which produces data-dependent
# output shapes, so an output allocator is required.
@dynamo_tensorrt_converter(
    torch.ops.aten.index.Tensor,
    capability_validator=lambda node, settings: (
        index_dtype_validator(node, settings)
        and index_nonbool_validator(node, settings)
        and index_has_bool_indices(node, settings)
    ),
    supports_dynamic_shapes=True,
    requires_output_allocator=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_index_bool(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.tanh.default, supports_dynamic_shapes=True)
def aten_ops_tanh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.tanh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.leaky_relu.default, supports_dynamic_shapes=True
)
def aten_ops_leaky_relu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.leaky_relu(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, 0.01),
    )


@dynamo_tensorrt_converter(torch.ops.aten.elu.default, supports_dynamic_shapes=True)
def aten_ops_elu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.elu(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        alpha=args_bounds_check(args, 1, 1.0),
        beta=args_bounds_check(args, 2, None),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.softplus.default, supports_dynamic_shapes=True
)
def aten_ops_softplus(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.softplus(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        beta=args_bounds_check(args, 1, 1),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.hardsigmoid.default, supports_dynamic_shapes=True
)
def aten_ops_hard_sigmoid(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.hard_sigmoid(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        alpha=args_bounds_check(args, 1, 1 / 6),
        beta=args_bounds_check(args, 2, 1 / 2),
    )


@dynamo_tensorrt_converter(torch.ops.aten.gelu.default, supports_dynamic_shapes=True)
def aten_ops_gelu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.activation.gelu(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        kwargs.get("approximate", "none"),
    )


def gemm_capability_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject FP32 GEMMs on TensorRT-RTX when Turing (SM 7.5) is a build target.

    Only operand dtype matters, so fp16 GEMMs accumulating in fp32 (``use_fp32_acc``)
    keep running on TensorRT.
    """
    if not trt_rtx_targets_turing(settings):
        return True

    def is_fp32(operand: Argument) -> bool:
        val = operand.meta.get("val") if hasattr(operand, "meta") else None
        return bool(getattr(val, "dtype", None) == torch.float32)

    if any(map(is_fp32, node.args[:2])):
        _LOGGER.debug(
            "FP32 GEMM '%s' is not supported on TensorRT-RTX for Turing "
            "(SM 7.5). Falling back to PyTorch.",
            node.name,
        )
        return False

    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.matmul,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.matmul.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.dot.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.mm.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.mv.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bmm.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_matmul(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.matmul.matrix_multiply(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def cross_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    # The cross-product formula only makes sense along an axis of size
    # exactly 3. torch.cross/torch.linalg.cross already enforce this at the
    # aten level, but the axis size may be unknown for a dynamic dim, so
    # reject those rather than emitting a converter that could silently
    # select out-of-bounds components.
    dim = node.kwargs.get("dim", args_bounds_check(node.args, 2, -1))
    for arg in node.args[:2]:
        if "val" in arg.meta:
            shape = arg.meta["val"].shape
        elif "tensor_meta" in arg.meta:
            shape = arg.meta["tensor_meta"].shape
        else:
            _LOGGER.debug(
                f"linalg_cross node {node.name} has no shape metadata for "
                f"{arg.name}; falling back to PyTorch."
            )
            return False
        size = shape[dim]
        if not isinstance(size, int) or size != 3:
            _LOGGER.debug(
                f"linalg_cross node {node.name} has a non-static or non-3 "
                f"sized dim {dim} (size={size}); falling back to PyTorch."
            )
            return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.linalg_cross.default,
    capability_validator=cross_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (TRTTensor,),
    }
)
def aten_ops_linalg_cross(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.linalg.cross(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        kwargs.get("dim", args_bounds_check(args, 2, -1)),
    )


@dynamo_tensorrt_converter(torch.ops.aten.rsqrt.default, supports_dynamic_shapes=True)
def aten_ops_rsqrt(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.rsqrt(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(operator.neg, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.neg.default, supports_dynamic_shapes=True)
def aten_ops_neg(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.neg(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


def _get_attr_value(arg: Argument) -> Argument:
    if isinstance(arg, Node) and arg.op == "get_attr":
        return operator.attrgetter(str(arg.target))(arg.graph.owning_module)
    return arg


def quantize_op_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # The converter reads these arguments by position.
    if len(node.args) < 4:
        _LOGGER.debug("%s runs in PyTorch: keyword arguments", node.name)
        return False
    if (node.args[2], node.args[3]) in ((8, 0), (8, 4)):
        return True
    if (node.args[2], node.args[3]) != (4, 0):
        _LOGGER.debug("%s runs in PyTorch: unsupported precision", node.name)
        return False
    # TensorRT-RTX cannot dequantize INT4 into a matmul on Turing (SM 7.5).
    if trt_rtx_targets_turing(settings):
        _LOGGER.debug("%s runs in PyTorch: INT4 on TensorRT-RTX for Turing", node.name)
        return False
    weight = _get_attr_value(node.args[0])
    amax = _get_attr_value(node.args[1])
    unsigned = node.kwargs.get("unsigned", args_bounds_check(node.args, 4, False))
    # TensorRT keeps INT4 only for a constant weight, and its INT4 is signed.
    if not isinstance(weight, torch.Tensor):
        _LOGGER.debug("%s runs in PyTorch: INT4 weight is not a constant", node.name)
        return False
    if unsigned:
        _LOGGER.debug("%s runs in PyTorch: unsigned INT4", node.name)
        return False
    shape = impl.quantize.int4_weight_shape(node, weight, amax)
    if shape is None:
        _LOGGER.debug("%s runs in PyTorch: no INT4 layout for this weight", node.name)
        return False
    # The converter output has the weight's type, and its scale is a constant. A row
    # of the INT4 constant holds more than one block only in the matmul weight's
    # layout. TensorRT-RTX does not fuse a dequantize with one block in a row.
    if shape[-1] > weight.shape[-1] and (
        impl.quantize.tensorrt_rtx_cannot_run_int4_dequantize(
            weight.dtype, constant_scale=True
        )
    ):
        _LOGGER.debug(
            "%s runs in PyTorch: INT4 into float32 on TensorRT-RTX", node.name
        )
        return False
    return True


def aten_ops_quantize_op(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.quantize.quantize(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
        args[3],
        narrow_range=kwargs.get("narrow_range", args_bounds_check(args, 5, True)),
    )


def aten_ops_dynamic_block_quantize_op(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.dynamic_block_quantize.quantize(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        args[5],
        args[6],
    )


def register_modelopt_converters() -> None:
    """Register available quantization ops without importing ModelOpt.

    Called again before compilation to handle ModelOpt imported after Torch-TensorRT.
    """
    converters = [("quantize_op", aten_ops_quantize_op)]
    if is_tensorrt_version_supported("10.8.0"):
        converters.append(
            ("dynamic_block_quantize_op", aten_ops_dynamic_block_quantize_op)
        )
    for op_name, converter in converters:
        packet = getattr(torch.ops.tensorrt, op_name, None)
        if packet is not None:
            op = packet.default
            if op not in DYNAMO_ATEN_CONVERTERS:
                dynamo_tensorrt_converter(
                    op,
                    capability_validator=(
                        quantize_op_validator if op_name == "quantize_op" else None
                    ),
                    supports_dynamic_shapes=True,
                )(converter)


register_modelopt_converters()


def _torchao_dequantize_output_dtype(
    args: Sequence[Argument], kwargs: Dict[str, Argument]
) -> torch.dtype:
    """dequantize_affine(input, block_size, scale, zero_point, input_dtype,
                         quant_min=None, quant_max=None, output_dtype=...)

    torch.export drops output_dtype when it equals the schema default, float32.
    """
    output_dtype = kwargs.get("output_dtype")
    if output_dtype is None:
        output_dtype = args[7] if len(args) > 7 else torch.float32
    return cast(torch.dtype, output_dtype)


def _depends_on_graph_input(arg: Argument) -> bool:
    """True when a graph input is among the nodes that compute arg.

    TensorRT gets such a value at run time. It gets every other value as a constant,
    also one that a call_function node computes from get_attr nodes.
    """
    pending = [arg] if isinstance(arg, Node) else []
    seen: Set[Node] = set()
    while pending:
        node = pending.pop()
        if node.op == "placeholder":
            return True
        if node not in seen:
            seen.add(node)
            pending.extend(node.all_input_nodes)
    return False


def torchao_dequantize_affine_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # The converter reads these arguments by position.
    if len(node.args) < 3:
        _LOGGER.debug("%s runs in PyTorch: keyword arguments", node.name)
        return False
    qdata = _get_attr_value(node.args[0])
    block_size = cast(Sequence[object], node.args[1])
    groupwise_int4 = impl.quantize.is_groupwise_int4(qdata, block_size)
    # TensorRT-RTX cannot dequantize INT4 into a matmul on Turing (SM 7.5).
    if groupwise_int4 and trt_rtx_targets_turing(settings):
        _LOGGER.debug("%s runs in PyTorch: INT4 on TensorRT-RTX for Turing", node.name)
        return False
    if groupwise_int4 and impl.quantize.tensorrt_rtx_cannot_run_int4_dequantize(
        _torchao_dequantize_output_dtype(node.args, node.kwargs),
        constant_scale=not _depends_on_graph_input(node.args[2]),
    ):
        _LOGGER.debug(
            "%s runs in PyTorch: INT4 into float32 on TensorRT-RTX", node.name
        )
        return False
    zero_point = node.kwargs.get("zero_point")
    if zero_point is None and len(node.args) > 3:
        zero_point = node.args[3]
    # TensorRT's INT4 dequantize rejects a nonzero zero-point, and the converter
    # drops it for the others.
    if impl.quantize.zero_point_is_nonzero(_get_attr_value(zero_point)):
        _LOGGER.debug("%s runs in PyTorch: zero-point may be nonzero", node.name)
        return False
    if impl.quantize.is_wide_groupwise_int8(qdata, block_size):
        _LOGGER.debug("%s runs in PyTorch: int8 values outside -8..7", node.name)
        return False
    return True


try:
    import torchao  # noqa: F401

    assert torch.ops.torchao.dequantize_affine.default
except Exception:
    _LOGGER.debug(
        "torchao not available; skipping torchao.dequantize_affine converter. "
        "Install torchao to compile TorchAO weight-only quantized models."
    )
else:

    @dynamo_tensorrt_converter(
        torch.ops.torchao.dequantize_affine.default,
        capability_validator=torchao_dequantize_affine_validator,
        supports_dynamic_shapes=False,
    )
    def aten_ops_torchao_dequantize_affine(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        output_dtype = _torchao_dequantize_output_dtype(args, kwargs)
        input_dtype = args[4] if len(args) > 4 else None
        zero_point = kwargs.get("zero_point")
        if zero_point is None and len(args) > 3:
            zero_point = args[3]
        return impl.quantize.dequantize_affine(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            args[1],
            args[2],
            output_dtype,
            input_dtype=input_dtype,
            zero_point=zero_point,
        )


try:
    from torchao.quantization.quant_primitives import (  # noqa: F401
        _dequantize_affine_float8_non_decomposed,
        _quantize_affine_float8_non_decomposed,
    )

    assert torch.ops.torchao.quantize_affine_float8_non_decomposed.default
    assert torch.ops.torchao.dequantize_affine_float8_non_decomposed.default
except Exception:
    _LOGGER.debug(
        "torchao float8_non_decomposed ops not available; skipping static FP8 "
        "Q/DQ converters. Import torchao quantization primitives to compile "
        "TorchAO static FP8 graphs."
    )
else:

    @dynamo_tensorrt_converter(
        torch.ops.torchao.quantize_affine_float8_non_decomposed.default,
        supports_dynamic_shapes=True,
    )
    def aten_ops_torchao_quantize_affine_float8(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        return impl.quantize.quantize_affine_float8(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            args[1],
        )

    @dynamo_tensorrt_converter(
        torch.ops.torchao.dequantize_affine_float8_non_decomposed.default,
        supports_dynamic_shapes=True,
    )
    def aten_ops_torchao_dequantize_affine_float8(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        # torch.export drops output_dtype when it equals the schema default, float32.
        output_dtype = (
            args[2] if len(args) > 2 else kwargs.get("output_dtype", torch.float32)
        )
        return impl.quantize.dequantize_affine_float8(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            args[1],
            output_dtype,
        )


try:
    from torch_tensorrt.dynamo.conversion import nvfp4_custom_op  # noqa: F401

    assert torch.ops.torchao_trt.dequantize_nvfp4.default
except Exception:
    _LOGGER.debug(
        "torchao NVFP4 custom op not available; skipping "
        "torchao_trt.dequantize_nvfp4 converter. Install torchao with "
        "prototype.mx_formats to compile TorchAO NVFP4 weight-only models."
    )
else:

    @dynamo_tensorrt_converter(
        torch.ops.torchao_trt.dequantize_nvfp4.default,
        supports_dynamic_shapes=False,
    )
    def aten_ops_torchao_dequantize_nvfp4(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        return impl.quantize.dequantize_nvfp4(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )


try:
    from torch_tensorrt.dynamo.conversion import mxfp4_custom_op  # noqa: F401

    assert torch.ops.torchao_trt.dequantize_mxfp4.default
except Exception:
    _LOGGER.debug(
        "torchao MXFP4 custom op not available; skipping "
        "torchao_trt.dequantize_mxfp4 converter. Install torchao with "
        "prototype.mx_formats to compile TorchAO MXFP4 models."
    )
else:

    @dynamo_tensorrt_converter(
        torch.ops.torchao_trt.dequantize_mxfp4.default,
        supports_dynamic_shapes=False,
    )
    def aten_ops_torchao_dequantize_mxfp4(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        return impl.quantize.dequantize_mxfp4(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )


def _quantized_decomposed_args(
    node_args: Tuple[Argument, ...], kwargs: Mapping[str, Argument], target: Target
) -> Tuple[Argument, Argument, Argument, Optional[int], int, int, Any, Any]:
    """Return (input, scale, zero_point, axis, quant_min, quant_max, dtype, out_dtype)."""
    if target in impl.quantize.QUANTIZED_DECOMPOSED_PER_CHANNEL_OPS:
        input, scale, zero_point, axis, quant_min, quant_max, dtype = node_args[:7]
    else:
        input, scale, zero_point, quant_min, quant_max, dtype = node_args[:6]
        axis = None
    return (
        input,
        scale,
        zero_point,
        cast(Optional[int], axis),
        cast(int, quant_min),
        cast(int, quant_max),
        dtype,
        kwargs.get("out_dtype"),
    )


def quantized_decomposed_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    quantize = node.target in impl.quantize.QUANTIZED_DECOMPOSED_QUANTIZE_OPS
    per_channel = node.target in impl.quantize.QUANTIZED_DECOMPOSED_PER_CHANNEL_OPS
    # The converters read these arguments by position.
    if len(node.args) < (7 if per_channel else 6):
        return False
    input, scale, zero_point, axis, quant_min, quant_max, dtype, out_dtype = (
        _quantized_decomposed_args(node.args, node.kwargs, node.target)
    )

    def meta_val(arg: Argument) -> Any:
        if not isinstance(arg, Node):
            return None
        return arg.meta.get("val", arg.meta.get("tensor_meta"))

    def meta_dtype(arg: Argument) -> Optional[torch.dtype]:
        return getattr(meta_val(arg), "dtype", None)

    # Only int8 and uint8 are converted and tested. int16 also has no TensorRT type for a
    # value that crosses an engine boundary.
    if dtype not in (torch.int8, torch.uint8):
        return False
    # The converters fold the scale and zero point into constants, so both must be known
    # when the engine is built.
    if any(
        isinstance(qparam, Node) and qparam.op != "get_attr"
        for qparam in (scale, zero_point)
    ):
        return False
    # PyTorch raises for a range beyond the dtype, so that stays in PyTorch to raise there.
    # quant_min above quant_max stays in PyTorch too: a quantize then gives quant_max, which
    # only PyTorch's final cast wraps into the dtype. The per-channel dequantize ignores its
    # range but shares the check, for simplicity; the per-tensor dequantize skips it. A
    # range computed in the graph is not known when the engine is built.
    if (quantize or per_channel) and not (
        isinstance(quant_min, int)
        and isinstance(quant_max, int)
        and torch.iinfo(dtype).min <= quant_min <= quant_max <= torch.iinfo(dtype).max
    ):
        return False
    if quantize and zero_point is None:
        return False
    if per_channel:
        rank = len(getattr(meta_val(input), "shape", ()))
        if not isinstance(axis, int) or not -rank <= axis < rank:
            return False
    # dequantize_per_channel subtracts a narrower integer zero point with wraparound, and a
    # quantize drops the fraction of a float one in its final cast. float32 math matches
    # neither, so these zero points stay in PyTorch for every op.
    if isinstance(zero_point, Node) and meta_dtype(zero_point) not in (
        torch.int32,
        torch.int64,
    ):
        return False
    # dequantize_per_channel multiplies in the dtype of its scales, so only float32 scales
    # keep it in float32. The per-channel quantize shares the check.
    if per_channel and meta_dtype(scale) != torch.float32:
        return False
    # convert_pt2e gives one scale per channel along axis. Other shapes stay in PyTorch,
    # also the few that PyTorch broadcasts.
    if per_channel and not (
        len(meta_val(scale).shape) == 1
        and statically_known_true(
            meta_val(input).shape[axis] == meta_val(scale).shape[0]
        )
    ):
        return False
    # PyTorch views the zero points to the length of the scales and raises when they differ.
    if (
        per_channel
        and isinstance(zero_point, Node)
        and meta_val(zero_point).shape.numel() != meta_val(scale).shape.numel()
    ):
        return False
    if quantize:
        # The float32 values stand in for the integers only where a dequantize reads them or
        # an engine output casts them back to the op's dtype. The torch.cond check refuses a
        # quantize that is a branch output, because that is not an engine output.
        return meta_dtype(input) in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ) and all(
            user.op == "output"
            or user.target in impl.quantize.QUANTIZED_DECOMPOSED_DEQUANTIZE_OPS
            for user in node.users
        )
    # The converter reads int8 values that enter the engine with an int8 dequantize layer,
    # and TensorRT-RTX has no int8 activations. A converted quantize gives float32 instead.
    # The partitioners keep a quantize with no other user in its dequantize's engine, unless
    # their rank or Turing bfloat16 checks, which its own validator does not make, keep it
    # in PyTorch.
    if (
        ENABLED_FEATURES.tensorrt_rtx
        and isinstance(input, Node)
        and input.op != "get_attr"
        and meta_dtype(input) == torch.int8
        and not (
            input.target in impl.quantize.QUANTIZED_DECOMPOSED_QUANTIZE_OPS
            and len(input.users) == 1
            and input in DYNAMO_CONVERTERS
            and not TorchTensorRTOperatorSupport._exceeds_max_tensor_rank(input)
            and not TorchTensorRTOperatorSupport._has_bf16_on_turing(input, settings)
        )
    ):
        return False
    return meta_dtype(input) == dtype and out_dtype in (
        None,
        torch.float32,
        torch.float16,
        torch.bfloat16,
    )


if impl.quantize.QUANTIZED_DECOMPOSED_QUANTIZE_OPS:

    @functools.lru_cache(maxsize=None)
    def _warn_quantized_decomposed_float32() -> None:
        _LOGGER.warning(
            "PT2E quantize and dequantize ops (quantized_decomposed) run as float32 "
            "math, and int8 weights are folded into floating-point constants, so the "
            "TensorRT engine gets no int8 speed or memory benefit."
        )

    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.quantize_per_tensor.default,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.quantize_per_tensor.tensor,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.quantize_per_channel.default,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    def aten_ops_quantized_decomposed_quantize(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        input, scale, zero_point, axis, quant_min, quant_max, _, _ = (
            _quantized_decomposed_args(args, kwargs, target)
        )
        _warn_quantized_decomposed_float32()
        return impl.quantize.quantize_decomposed(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            input,
            scale,
            zero_point,
            quant_min,
            quant_max,
            axis,
        )

    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.dequantize_per_tensor.tensor,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    @dynamo_tensorrt_converter(
        torch.ops.quantized_decomposed.dequantize_per_channel.default,
        capability_validator=quantized_decomposed_validator,
        supports_dynamic_shapes=True,
    )
    def aten_ops_quantized_decomposed_dequantize(
        ctx: ConversionContext,
        target: Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        name: str,
    ) -> Union[TRTTensor, Sequence[TRTTensor]]:
        input, scale, zero_point, axis, _, _, _, out_dtype = _quantized_decomposed_args(
            args, kwargs, target
        )
        _warn_quantized_decomposed_float32()
        return impl.quantize.dequantize_decomposed(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            input,
            scale,
            zero_point,
            out_dtype,
            axis,
        )


@dynamo_tensorrt_converter(torch.ops.aten.squeeze.dim, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.squeeze.dims, supports_dynamic_shapes=True)
def aten_ops_squeeze(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.squeeze.squeeze(ctx, target, SourceIR.ATEN, name, args[0], args[1])


@dynamo_tensorrt_converter(torch.ops.aten.erf.default, supports_dynamic_shapes=True)
def aten_ops_erf(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.erf(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.unsqueeze.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_unsqueeze(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unsqueeze.unsqueeze(ctx, target, SourceIR.ATEN, name, args[0], args[1])


@dynamo_tensorrt_converter(
    torch.ops.aten._softmax.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_softmax(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.softmax(
        ctx, target, SourceIR.ATEN, name, args[0], args[1], args[2]
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.split.Tensor,
    capability_validator=has_static_shapes_in_args([1]),
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.split.sizes,
    capability_validator=has_static_shapes_in_args([1]),
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.split_with_sizes.default,
    capability_validator=has_static_shapes_in_args([1]),
    supports_dynamic_shapes=True,
)
def aten_ops_split(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.split.split(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        split_size_or_sections=args[1],
        dim=args_bounds_check(args, 2, 0),
    )


@dynamo_tensorrt_converter(torch.ops.aten.where.self, supports_dynamic_shapes=True)
def aten_ops_where(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    output = impl.condition.where(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[1],
        args[2],
        args[0],
    )
    # In PyTorch a 0-dim int64 value does not widen a tensor with dims, so the result can
    # be int32 where the engine promoted to int64. The engine dtype cannot tell, since an
    # int32 engine tensor can hold an int64 argmax. The cast wraps like PyTorch, and an
    # int8 or uint8 result stays in int32 as the engine holds it.
    if _enums.dtype._from(output.dtype) == _enums.dtype.int64 and node_dtype(
        ctx.current_node
    ) in (torch.int8, torch.uint8, torch.int32):
        output = impl.cast.to_copy(
            ctx, target, SourceIR.ATEN, f"{name}_int32", output, torch.int32
        )
    return output


@dynamo_tensorrt_converter(torch.ops.aten.clamp.default, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.clamp.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.clip.default, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.clip.Tensor, supports_dynamic_shapes=True)
def aten_ops_clamp(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.clamp(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input_val=args[0],
        min_val=args_bounds_check(args, 1),
        max_val=args_bounds_check(args, 2),
    )


def gather_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Keep cases the TensorRT gather cannot serve on the PyTorch path.

    Element gather needs the index and the data to have the same rank, so a scalar index
    for data with dims fails the engine build. A 0-d input is reshaped to 1-D for the
    gather, so it also takes a scalar or 1-D index. An empty index gives the engine a
    zero size output binding, which TensorRT refuses to enqueue, and every other output
    of that engine comes back unwritten. A length that comes from the data, such as the
    output of nonzero, can be zero at run time, so only an index known to be non-empty
    converts. An engine built for a float64 input expects float32 and rejects the
    caller's tensor at run time unless truncate_double is set, and a uint8 output fails
    the engine build outright. All of these run correctly in PyTorch.
    """

    def meta_of(arg: Argument) -> Any:
        meta = getattr(arg, "meta", {})
        return meta.get("val", meta.get("tensor_meta"))

    data_meta = meta_of(args_bounds_check(node.args, 0))
    index_meta = meta_of(args_bounds_check(node.args, 2))
    # A plain `size > 0` raises when the size depends on the data; this never guards.
    if index_meta is not None and not all(
        statically_known_true(size > 0) for size in index_meta.shape
    ):
        _LOGGER.debug(
            "gather with an index that may be empty is not supported, falling back"
        )
        return False
    if data_meta is None:
        return True
    # A 0-d input also takes a 1-D index, which repeats its one element.
    if (
        index_meta is not None
        and len(index_meta.shape) != len(data_meta.shape)
        and not (len(data_meta.shape) == 0 and len(index_meta.shape) == 1)
    ):
        _LOGGER.debug(
            "gather needs the index and the data to have the same rank, falling back"
        )
        return False
    if data_meta.dtype == torch.uint8:
        _LOGGER.debug("gather with a uint8 input is not supported, falling back")
        return False
    if data_meta.dtype == torch.float64 and not (
        settings is not None and settings.truncate_double
    ):
        _LOGGER.debug(
            "gather with a float64 input needs truncate_double=True, falling back"
        )
        return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.gather.default,
    capability_validator=gather_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_gather(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.gather(
        ctx, target, SourceIR.ATEN, name, args[0], args[1], args[2]
    )


def _index_copy_kv_eligible(
    node: Node,
    settings: Optional[CompilationSettings] = None,
    *,
    input_node: Optional[Node] = None,
) -> bool:
    """Validator for the KV-cache fast path of aten.index_copy.default.

    Returns True only for the narrow case our IKVCacheUpdateLayer
    emitter can handle without a graph break:

    * Input is an FX placeholder (i.e. a network input — required for
      aliasing).
    * Input has rank 4 and fully static shape [b, d, s_max, h].
    * dim argument is exactly 2.
    * Source tensor has rank 4 with shape[2] == 1 (single-position
      write; matches HF's per-step StaticCache.update call).
    * Batch is 1 (avoids writeIndices broadcasting; trivially extensible
      to larger batches when needed).

    Cases that fail this validator fall through to
    aten_ops_index_copy_fallback.

    input_node overrides which node the input checks are applied to. The
    partitioner never passes it: by the time this runs as a capability validator,
    lowering has settled what the input is. The pre-conversion classifier in
    lowering/_buffer_lifting.py runs before that and passes the node lowering
    will leave behind, which is not always node.args[0].
    """
    # That same classifier marks a write it filed copy-back rather than KV, and its
    # value is a graph output by now. Aliasing it as well would hand the runtime an
    # output it keeps to itself while the graph still reads it.
    if node.meta.get("_trt_no_kv_alias"):
        return False
    if len(node.args) < 4:
        return False
    if input_node is None:
        input_node = node.args[0]
    dim, _index_node, src_node = node.args[1:4]

    if not isinstance(input_node, Node) or input_node.op != "placeholder":
        return False
    input_val = input_node.meta.get("val")
    if input_val is None:
        return False
    input_shape = tuple(input_val.shape)
    if len(input_shape) != 4:
        return False
    if any(not isinstance(s, int) or s < 0 for s in input_shape):
        return False
    if input_shape[0] != 1:
        return False  # batch > 1 deferred; see index_copy.index_copy_kv

    # IKVCacheUpdateLayer scatters along the sequence axis, which is axis 2 in
    # the KV-cache layout it requires: [batch, num_heads, s_max, head_dim].
    # A write on any other axis is not a cache-position update and cannot be
    # expressed by the layer, so it must fall through to the scatter fallback.
    if dim != 2:
        return False

    if not isinstance(src_node, Node):
        return False
    src_val = src_node.meta.get("val")
    if src_val is None:
        return False
    src_shape = tuple(src_val.shape)
    if len(src_shape) != 4 or not isinstance(src_shape[2], int) or src_shape[2] != 1:
        return False

    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.index_copy.default,
    capability_validator=_index_copy_kv_eligible,
    priority=ConverterPriority.HIGH,
    supports_dynamic_shapes=False,
)
@enforce_tensor_types({0: (TRTTensor,), 2: (TRTTensor,), 3: (TRTTensor,)})
def aten_ops_index_copy_kv(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.index_copy.index_copy_kv(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        dim=args[1],
        index=args[2],
        src=args[3],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.index_copy.default,
    supports_dynamic_shapes=False,
)
@enforce_tensor_types({0: (TRTTensor,), 2: (TRTTensor,), 3: (TRTTensor,)})
def aten_ops_index_copy_fallback(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.index_copy.index_copy_fallback(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        dim=args[1],
        index=args[2],
        src=args[3],
    )


def slice_scatter_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject a write on a dynamic dim: with no size to clamp to, no bound resolves,
    concrete ones included (see ``resolve_slice_scatter_write``). These raise in the
    converter, so they run in PyTorch until it gains dynamic bounds.

    Missing metadata is passed, not rejected: the KV-cache classifier in
    ``lowering/_buffer_lifting.py`` reads the same metadata, and vetoing a write it
    classified as engine-aliased fails ``assert_predicted_kv_aliased``.
    """
    input_meta = getattr(node.args[0], "meta", {})
    input_val = input_meta.get("val", input_meta.get("tensor_meta"))
    if input_val is None:
        _LOGGER.debug(
            f"slice_scatter node {node.name} has no shape metadata; leaving its bounds "
            "for the converter to resolve against the TensorRT shape."
        )
        return True

    _start, _end, _step, status = impl.slice_scatter.resolve_slice_scatter_write(
        tuple(input_val.shape),
        args_bounds_check(node.args, 2, 0),
        args_bounds_check(node.args, 3),
        args_bounds_check(node.args, 4),
        args_bounds_check(node.args, 5),
    )
    if status is impl.slice_scatter.KVWriteStatus.DYNAMIC_DIM_SIZE:
        _LOGGER.debug(
            f"slice_scatter node {node.name} needs the size of a dynamic dim to "
            "resolve its bounds; falling back to PyTorch operation."
        )
        return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.slice_scatter.default,
    capability_validator=slice_scatter_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types({0: (TRTTensor,), 1: (TRTTensor,)})
def aten_ops_slice_scatter(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice_scatter.slice_scatter(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        src=args[1],
        dim=args_bounds_check(args, 2, 0),
        start=args_bounds_check(args, 3),
        end=args_bounds_check(args, 4),
        step=args_bounds_check(args, 5),
    )


@dynamo_tensorrt_converter(torch.ops.aten.scatter.src, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.scatter.value, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_scatter(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.scatter(
        ctx, target, SourceIR.ATEN, name, args[0], args[1], args[2], args[3]
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.select.int,
    supports_dynamic_shapes=True,
)
def aten_ops_select(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.select(
        ctx, target, SourceIR.ATEN, name, args[0], args[1], args[2]
    )


def _has_fewer_than_2_31_elements(shape: Sequence[Union[int, torch.SymInt]]) -> bool:
    """Whether a shape stays under 2**31 elements up to the upper bound of each dynamic size.

    A dynamic size with no upper bound in the exported program can grow past it.
    """
    numel = functools.reduce(operator.mul, shape, 1)
    bound = numel if isinstance(numel, int) else extract_var_range_info(numel)["max"]
    return bound is not None and bound < 2**31


def _index_put_scatter_elements_validator(
    node: torch.fx.Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Validator for accumulate=True with one 1-D index, using TensorRT's ScatterElements plugin.

    That plugin runs without PyTorch, so it takes the node only when fallback_pytorch_plugin_ops
    skips ScatterAdd. Without that setting the node goes to ScatterAdd, or to PyTorch when
    ScatterAdd cannot take it, such as with a None before the index.
    """
    import tensorrt as trt

    if not (
        settings is not None
        and settings.fallback_pytorch_plugin_ops
        and index_dtype_validator(node, settings)
        and index_nonbool_validator(node, settings)
        and args_bounds_check(node.args, 3, False)
    ):
        return False
    positions = [d for d, index in enumerate(node.args[1]) if index is not None]
    if len(positions) != 1:
        return False
    (dim,) = positions
    index = node.args[1][dim].meta.get("val")
    data = node.args[0].meta.get("val")
    if index is None or index.dim() != 1 or data is None:
        return False
    # PyTorch rejects a mask whose length is not the dimension's. Once the mask becomes
    # positions, the engine cannot tell, so leave a mask it cannot prove fits to PyTorch.
    if index.dtype == torch.bool and not statically_known_true(
        index.shape[0] == data.shape[dim]
    ):
        return False
    if data.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
    ):
        return False
    # The plugin counts elements with 32-bit integers.
    updates_shape = [*data.shape[:dim], index.shape[0], *data.shape[dim + 1 :]]
    if not all(
        _has_fewer_than_2_31_elements(shape) for shape in (data.shape, updates_shape)
    ):
        return False
    return trt.get_plugin_registry().get_creator("ScatterElements", "2", "") is not None


@dynamo_tensorrt_converter(
    torch.ops.aten.index_put.default,
    capability_validator=_index_put_scatter_elements_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_index_put_scatter_elements(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index_put_scatter_elements(
        ctx, target, SourceIR.ATEN, name, args[0], args[1], args[2]
    )


def _scatter_add_plugin_available() -> bool:
    import tensorrt as trt

    # ScatterAdd plugin is not built for Jetpack (TRT 10.3.x) or TRT-RTX builds
    if trt.__version__.startswith("10.3.") or trt._package_name == "tensorrt_rtx":
        return False
    return (
        trt.get_plugin_registry().get_creator("ScatterAdd", "1", "torch_tensorrt")
        is not None
    )


def _index_put_accumulate_validator(
    node: torch.fx.Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Validator for accumulate=True using the ScatterAdd IPluginV3.

    Requires: dtype/bool checks pass, accumulate=True, and the
    ScatterAdd plugin is present in the TRT plugin registry (registered
    at library init time when torch_tensorrt_runtime is loaded).
    Supports any number of non-None integer index tensors, with no None before them.
    """
    if not (
        index_dtype_validator(node, settings)
        and index_nonbool_validator(node, settings)
    ):
        return False
    if not args_bounds_check(node.args, 3, False):
        return False
    # The plugin hands only the non-None indices to at::index_put, as integers, so a None before
    # an index or a bool mask would select the wrong elements.
    positions = [d for d, index in enumerate(node.args[1]) if index is not None]
    if (
        not positions
        or None in node.args[1][: positions[-1]]
        or index_has_bool_indices(node, settings)
    ):
        return False
    return _scatter_add_plugin_available()


@dynamo_tensorrt_converter(
    torch.ops.aten.index_put.default,
    capability_validator=_index_put_accumulate_validator,
    supports_dynamic_shapes=True,
    requires_pytorch_plugin=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_index_put_accumulate(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index_put_scatter_add_plugin(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
    )


def index_put_0d_mask_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """PyTorch ignores a 0-d mask next to other indices. The converter does not, so
    leave that case to PyTorch."""
    indices = [index for index in node.args[1] if index is not None]
    if len(indices) < 2:
        return True
    for index in indices:
        val = getattr(index, "meta", {}).get("val")
        if val is not None and val.dtype == torch.bool and val.dim() == 0:
            return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.index_put.default,
    capability_validator=lambda node, settings: (
        index_dtype_validator(node, settings)
        and index_nonbool_validator(node, settings)
        and index_put_0d_mask_validator(node, settings)
        and not args_bounds_check(node.args, 3, False)
    ),
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_index_put(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index_put_converter(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
    )


@dynamo_tensorrt_converter(torch.ops.aten.slice.Tensor, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_slice(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    output_shape = None
    if ctx.current_node is not None:
        output_val = ctx.current_node.meta.get("val")
        # Only use export's symbolic metadata, not concrete ShapeProp examples.
        # In particular, never turn a SymInt's example value into a static size.
        if isinstance(output_val, FakeTensor):
            output_shape = tuple(
                size if isinstance(size, int) else DYNAMIC_DIM
                for size in output_val.shape
            )
    return impl.slice.slice_op(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, replacement=0),
        args_bounds_check(args, 2, replacement=None),
        args_bounds_check(args, 3, replacement=None),
        args_bounds_check(args, 4, replacement=1),
        output_shape=output_shape,
    )


# The cumulative layer accepts these and nothing else. A dtype outside the set would abort
# the whole compile from inside the cast, with a message naming neither cumsum nor the dtype.
_CUMSUM_ACCUMULATOR_DTYPES = {
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int64,
}


def cumsum_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    requested_dtype = node.kwargs.get("dtype", None)
    # Below 10.8 there is no cumulative layer, so cumsum runs on the loop path, which has no
    # dtype parameter and accumulates in float32. It cannot honour an explicit dtype, so
    # refuse it and let PyTorch handle the request instead of returning a wrong result.
    if requested_dtype is not None and not is_tensorrt_version_supported("10.8.0"):
        _LOGGER.debug("cumsum dtype= needs the cumulative layer (TensorRT >= 10.8)")
        return False
    if (
        requested_dtype is not None
        and requested_dtype not in _CUMSUM_ACCUMULATOR_DTYPES
    ):
        # float64 is the exception: truncate_double already means the caller accepts
        # float32, and the converter maps it. Everything else has to fall back.
        if not (
            requested_dtype is torch.float64
            and settings is not None
            and settings.truncate_double
        ):
            _LOGGER.debug(
                f"cumsum with dtype={requested_dtype} is not supported by the cumulative "
                "layer, falling back to PyTorch"
            )
            return False

    # TensorRT-RTX before 1.7 cannot build a refittable cumsum when its trip count is a
    # constant. Standard TensorRT and TensorRT-RTX 1.7+ do not have this limitation.
    if (
        is_tensorrt_rtx_version_supported("1.7")
        or settings is None
        or settings.immutable_weights
    ):
        return True

    input_node = node.args[0]
    if not isinstance(input_node, Node):
        return False

    input_meta = input_node.meta.get("val")
    if input_meta is None:
        input_meta = input_node.meta.get("tensor_meta")
    if input_meta is None:
        _LOGGER.debug(
            f"cumsum node {node.name} has no input shape metadata; falling back "
            "to PyTorch on TensorRT-RTX < 1.7 with refit enabled."
        )
        return False

    dim = node.kwargs.get("dim", args_bounds_check(node.args, 1))
    dim = get_positive_dim(dim, len(input_meta.shape))
    axis_size = input_meta.shape[dim]

    # A symbolic dimension is converted to a runtime trip count. DYNAMIC_DIM
    # covers tensor_meta produced by shape propagation instead of export.
    if isinstance(axis_size, torch.SymInt) or axis_size == DYNAMIC_DIM:
        return True

    if isinstance(axis_size, int) and axis_size >= 0:
        _LOGGER.debug(
            f"cumsum node {node.name} has a static axis {dim} of size {axis_size}; "
            "TensorRT-RTX < 1.7 cannot build a refittable cumsum with a constant extent."
        )
        return False

    _LOGGER.debug(
        f"cumsum node {node.name} has an unrecognized axis size {axis_size!r}; "
        "falling back to PyTorch on TensorRT-RTX < 1.7 with refit enabled."
    )
    return False


@dynamo_tensorrt_converter(
    torch.ops.aten.cumsum.default,
    capability_validator=cumsum_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_cumsum(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.cumsum(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        kwargs.get("dtype", None),
    )


@dynamo_tensorrt_converter(torch.ops.aten.tile.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_tile(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.tile(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def repeat_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # aten.repeat may raise the output rank above the input rank: if `repeats`
    # has more entries than the input has dims, the input is treated as if
    # size-1 dims were prepended to it first. TensorRT tensors support at
    # most 8 dims, so reject cases that would exceed that limit and let them
    # fall back to PyTorch instead of failing at engine build time.
    repeats = node.args[1]
    if "val" not in node.args[0].meta:
        # Without input_rank we can't compute the exact output_rank, but
        # output_rank = max(len(repeats), input_rank) is always >= len(repeats),
        # so len(repeats) alone already proves it exceeds 8 here regardless of
        # input_rank.
        if len(repeats) > 8:
            _LOGGER.debug(
                f"aten.repeat node {node.name} has {len(repeats)} repeat dims, "
                "which alone exceeds TensorRT's maximum supported tensor rank "
                "of 8. Falling back to PyTorch for this node."
            )
            return False
        return True

    input_rank = len(node.args[0].meta["val"].shape)
    output_rank = max(len(repeats), input_rank)
    if output_rank > 8:
        _LOGGER.debug(
            f"aten.repeat node {node.name} would produce a rank-{output_rank} "
            "output, which exceeds TensorRT's maximum supported tensor rank "
            "of 8. Falling back to PyTorch for this node."
        )
        return False

    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.repeat.default,
    capability_validator=repeat_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_repeat(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.tile(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def zero_output_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if 0 in node.args[1]:
        _LOGGER.debug(
            f"We do not support output tensor {node.args[1]} tensors with zero-sized dimensions for this operation."
        )
        return False
    else:
        return True


@dynamo_tensorrt_converter(
    torch.ops.aten.as_strided.default,
    capability_validator=zero_output_validator,
)
def aten_ops_as_strided(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.as_strided(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=args[0],
        size=args[1],
        stride=args[2],
        storage_offset=args_bounds_check(args, 3, None),
    )


@dynamo_tensorrt_converter(torch.ops.aten.permute.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_permute(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.permutation.permute(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def _truncatable_float64_copy(node: Node, source: Argument) -> bool:
    """Whether a float64 copy can run as a float32 copy and give PyTorch's result.

    The source has to be a type float32 holds exactly, the same rule impl.cast.to_copy
    applies, and the PyTorch result has to have the contiguous layout a TensorRT copy
    produces. The check does not depend on where the copy sits, because partitioning
    can turn any copy into an engine output and the converter is validated again then.
    """
    input_meta = source.meta.get("val") if isinstance(source, Node) else None
    if (
        not isinstance(input_meta, torch.Tensor)
        or input_meta.dtype not in impl.cast.FLOAT64_TRUNCATABLE_SOURCES
    ):
        return False
    # Alone on a placeholder after partitioning, a dynamic copy must also pass
    # _dynamic_placeholder_copy_supported, which refuses any explicit memory_format.
    if node.kwargs.get("memory_format") is not None and node_has_dynamic_shapes(node):
        return False
    output_meta = node.meta.get("val")
    if not isinstance(output_meta, torch.Tensor):
        return False
    # A data-dependent stride cannot be decided here, so leave the copy to PyTorch.
    try:
        return bool(output_meta.is_contiguous())
    except Exception:
        return False


def _float64_copy_dtype(ctx: ConversionContext, dtype: Any, source: Argument) -> Any:
    """Return float32 for a float64 copy with truncate_double from a graph source that
    float32 holds exactly.

    The graph's source dtype decides, as in _truncatable_float64_copy: an op inside the
    engine that moves uint8 data makes an int32 value, which impl.cast.to_copy would
    not truncate. Without metadata impl.cast.to_copy decides from the engine dtype. The
    placeholder converter keeps the rule in impl.cast.to_copy, since a uint8 engine
    input stays uint8.
    """
    if (
        dtype is torch.float64
        and ctx.compilation_settings.truncate_double
        and node_dtype(source) in impl.cast.FLOAT64_TRUNCATABLE_SOURCES
    ):
        return torch.float32
    return dtype


_INT8_PASS_THROUGH_OPS = UINT8_DATA_MOVEMENT_OPS | {
    torch.ops.aten._to_copy.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.gather.default,
    torch.ops.aten.index.Tensor,
    operator.getitem,
}


def _cast_or_moved_from_int8(value: Argument, inputs_only: bool) -> bool:
    """Whether value is int8, or made from an int8 value only by casts and data moves.

    TensorRT treats an int8 engine input as quantized. TensorRT 11.4 fails to build
    math on such a value even after a cast, and 11.5 only without one, so the check
    does not depend on the version. Partitioning
    can make any int8 value an engine input, for example when the op that makes it runs
    in PyTorch. With inputs_only, only an int8 graph input or one made by an op TensorRT
    does not convert counts.
    """
    stack, seen = [value], set()
    while stack:
        node = stack.pop()
        if not isinstance(node, Node) or node in seen:
            continue
        seen.add(node)
        if node_dtype(node) == torch.int8 and (
            not inputs_only
            or node.op == "placeholder"
            or (node.op == "call_function" and node not in DYNAMO_CONVERTERS)
        ):
            return True
        # Follow only the operand whose values end up in the result.
        if node.target is torch.ops.aten.copy.default:
            stack.append(node.args[1])
        elif node.target in _INT8_PASS_THROUGH_OPS:
            data = node.args[0]
            stack.extend(data if isinstance(data, (list, tuple)) else [data])
    return False


def to_copy_dtype_validator(
    placeholder_only: bool, settings: Optional[CompilationSettings] = None
) -> Callable[[Node, CompilationSettings], bool]:
    """Return validator for to_copy node with placeholder restrictions"""

    def validate_dtype(
        to_copy_node: Node, settings: Optional[CompilationSettings]
    ) -> bool:
        """Returns true if the to_copy node can be converted to TRT

        Based on data type being casted to
        """
        requested_device = to_copy_node.kwargs.get("device")
        if requested_device is not None:
            input_node = to_copy_node.args[0]
            input_meta = (
                input_node.meta.get("val") if isinstance(input_node, Node) else None
            )
            output_meta = to_copy_node.meta.get("val")
            if (
                not isinstance(input_meta, torch.Tensor)
                or not isinstance(output_meta, torch.Tensor)
                or input_meta.device != output_meta.device
            ):
                _LOGGER.debug(
                    "_to_copy converter rejected node %s because TensorRT cannot "
                    "represent a device transfer from %s to %s",
                    to_copy_node,
                    getattr(input_meta, "device", None),
                    getattr(output_meta, "device", requested_device),
                )
                return False

        allowed_casts = {
            torch.float,
            torch.int32,
            torch.int64,
            torch.bool,
            torch.int8,
            torch.uint8,
            torch.float16,
            torch.bfloat16,
        }

        source_dtype = node_dtype(to_copy_node.args[0])
        if to_copy_node.kwargs.get("dtype") == torch.uint8 and (
            source_dtype not in impl.cast.UINT8_CAST_SOURCES
            # An engine output is contiguous, so a copy to another layout stays in
            # PyTorch.
            or to_copy_node.kwargs.get("memory_format")
            not in (None, torch.preserve_format, torch.contiguous_format)
            or _cast_or_moved_from_int8(
                to_copy_node.args[0],
                inputs_only=settings is not None and settings.require_full_compilation,
            )
        ):
            _LOGGER.debug(
                f"_to_copy converter rejected node {to_copy_node}: no cast to uint8 "
                f"from {source_dtype} or from an int8 value"
            )
            return False

        # Validate input node has convertible kwargs
        if "dtype" in to_copy_node.kwargs:
            if to_copy_node.kwargs["dtype"] in allowed_casts:
                return True
            # truncate_double means the caller accepts float32 for float64, and
            # the converter maps it.
            elif (
                to_copy_node.kwargs["dtype"] is torch.float64
                and settings is not None
                and settings.truncate_double
                and _truncatable_float64_copy(to_copy_node, to_copy_node.args[0])
            ):
                return True
            else:
                _LOGGER.debug(
                    f"_to_copy converter rejected node {to_copy_node} with dtype {to_copy_node.kwargs['dtype']}"
                )
                return False
        else:
            _LOGGER.debug(
                f"_to_copy converter rejected node {to_copy_node} with kwargs {to_copy_node.kwargs}"
            )
            return False

    def validator(
        to_copy_node: Node, settings: Optional[CompilationSettings] = None
    ) -> bool:
        """Returns true if the to_copy node can be converted to TRT
        and the placeholder restriction is satisfied
        """
        # The placeholder restriction is satsfied if placeholder_only is the same
        # truth value as is_only_operator_on_placeholder(to_copy_node)
        return validate_dtype(to_copy_node, settings) and (
            (not placeholder_only) ^ is_only_operator_on_placeholder(to_copy_node)
        )

    return validator


@dynamo_tensorrt_converter(
    torch.ops.aten.clone.default,
    capability_validator=lambda node, settings: (
        not is_only_operator_on_placeholder(node, settings)
    ),
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._to_copy.default,
    capability_validator=to_copy_dtype_validator(placeholder_only=False),
    supports_dynamic_shapes=True,
)
def aten_ops_clone_copy_dtype(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    # The validator lets a cast to uint8 through only from impl.cast.UINT8_CAST_SOURCES.
    if kwargs.get("dtype") == torch.uint8:
        return impl.cast.to_uint8(ctx, target, SourceIR.ATEN, name, args[0])
    return impl.cast.to_copy(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        _float64_copy_dtype(
            ctx, kwargs.get("dtype", args[0].dtype), ctx.current_node.args[0]
        ),
        force_layer=False,  # force_layer=False results in better performance
    )


def _dynamic_placeholder_copy_supported(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject the cases this converter cannot serve once it accepts a dynamic input.

    Each of these ran correctly in PyTorch before the placeholder path declared dynamic
    shape support, so they fall back rather than fail:

    A memory_format the copy cannot preserve. The layer produces standard contiguous
    strides, so a channels-last copy would return the right values with the wrong layout,
    silently.

    An input dtype the engine cannot bind. float64 needs truncate_double, and without it
    the binding expects float32 and rejects the caller's tensor at the first call.

    A non-contiguous input with no memory_format. Default clone preserves the input strides,
    so a channels-last or transposed input keeps its layout in eager, but the copy the layer
    builds is contiguous. That returns the right values with the wrong strides, silently.
    """
    # These restrictions only matter on the dynamic-shape path this PR newly enables. With
    # static shapes the placeholder copy compiled before, so keep accepting it unchanged.
    if not node_has_dynamic_shapes(node):
        return True

    if node.kwargs.get("memory_format") is not None:
        _LOGGER.debug(
            f"{node.target} with memory_format={node.kwargs['memory_format']} cannot "
            "preserve strides, falling back"
        )
        return False

    input_node = node.args[0] if node.args else None
    input_meta = input_node.meta.get("val") if isinstance(input_node, Node) else None
    if not isinstance(input_meta, torch.Tensor):
        return True

    # is_contiguous() can force a guard on a data-dependent stride and raise. Validators
    # are not wrapped for that, so an undecidable case falls back to PyTorch rather than
    # aborting the whole compile.
    try:
        is_contiguous = input_meta.is_contiguous()
    except Exception:
        _LOGGER.debug(
            f"{node.target} contiguity is data-dependent and cannot be decided, falling back"
        )
        return False
    if not is_contiguous:
        # No memory_format was given (checked above), so this is a preserve-format copy of a
        # non-contiguous input, which the contiguous layer cannot reproduce.
        _LOGGER.debug(
            f"{node.target} preserves the strides of a non-contiguous input, which the "
            "copy cannot, falling back"
        )
        return False

    if input_meta.dtype == torch.float64 and not (
        settings is not None and settings.truncate_double
    ):
        _LOGGER.debug(
            f"{node.target} with a float64 input needs truncate_double=True, falling back"
        )
        return False

    return True


def _clone_placeholder_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    return is_only_operator_on_placeholder(
        node, settings
    ) and _dynamic_placeholder_copy_supported(node, settings)


def _to_copy_placeholder_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    return to_copy_dtype_validator(placeholder_only=True)(
        node, settings
    ) and _dynamic_placeholder_copy_supported(node, settings)


@dynamo_tensorrt_converter(
    torch.ops.aten.clone.default,
    capability_validator=_clone_placeholder_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._to_copy.default,
    capability_validator=_to_copy_placeholder_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_clone_copy_placeholder(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    if kwargs.get("dtype") == torch.uint8:
        return impl.cast.to_uint8(ctx, target, SourceIR.ATEN, name, args[0])
    # For clone or copy nodes where the input is also the output,
    # we need to force cast to ensure a layer is added to the TRT engine
    # since TRT engine inputs cannot also be TRT engine outputs
    return impl.cast.to_copy(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        kwargs.get("dtype", args[0].dtype),
        force_layer=True,
    )


@dynamo_tensorrt_converter(torch.ops.aten.expand.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_expand(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.expand(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.amax.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_amax(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.reduce.amax(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, replacement=[]),
        args_bounds_check(args, 2, replacement=False),
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(torch.ops.aten.amin.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_amin(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.reduce.amin(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, replacement=[]),
        args_bounds_check(args, 2, replacement=False),
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


def _empty_reduced_dims(dim: Any, shape: Sequence[Any]) -> List[int]:
    """The dims a reduction over dim reduces, if one of them has static size 0, else no
    dims. A dynamic size is a SymInt, or -1 in an engine shape, which is not 0 here."""
    if not any(isinstance(size, int) and size == 0 for size in shape):
        return []
    # dim is one int, a list or tuple, or None or [] for every dim.
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        dim = list(range(len(shape)))
    reduced = get_positive_dim(dim, len(shape))
    reduced = [reduced] if isinstance(reduced, int) else list(reduced)
    if any(isinstance(shape[d], int) and shape[d] == 0 for d in reduced):
        return reduced
    return []


def sum_prod_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Keep a sum or product on the PyTorch path when the engine cannot give its result.

    A uint8 or bool result stays in PyTorch, and the next engine can still take it as
    an input. The engine has no int8 or int16 math, so an int8 or int16 result stays in
    PyTorch with the ops that read it, see reads_int8_or_int16_sum. A float64 result
    runs in TensorRT as float32 also without truncate_double, as before: in PyTorch it
    would become a float64 input of the engine that reads it, which that engine rejects
    without truncate_double. prims.sum runs in TensorRT whatever its result dtype, as
    before.
    """
    if node.target is torch.ops.prims.sum.default:
        return True
    output_dtype = node_dtype(node)
    if output_dtype in (
        None,
        torch.float64,
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
    ):
        return True
    _LOGGER.debug(f"{node.target} to {output_dtype} is not supported, falling back")
    return False


def _sum_prod_dtypes(
    target: Target, input_dtype: torch.dtype, requested: Optional[torch.dtype]
) -> Tuple[torch.dtype, torch.dtype, bool]:
    """The result dtype, the dtype to reduce in, and whether an integer total goes to
    float64, as _sum_prod describes."""
    exact_to_float64 = requested == torch.float64 and not input_dtype.is_floating_point
    result_dtype = requested
    if result_dtype is None:
        result_dtype = input_dtype
        if not result_dtype.is_floating_point and target != torch.ops.prims.sum.default:
            result_dtype = torch.int64
    elif result_dtype == torch.float64:
        result_dtype = torch.float32
    accumulate = (
        result_dtype
        if result_dtype.is_floating_point and not exact_to_float64
        else torch.int64
    )
    return result_dtype, accumulate, exact_to_float64


def _sum_prod(
    ctx: ConversionContext,
    target: Target,
    name: str,
    reduce: Callable[..., TRTTensor],
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
) -> TRTTensor:
    """Reduce like PyTorch: a float result in its own dtype, an integer one in int64.

    The result dtype is the requested dtype, else int64 for a bool or integer input.
    prims.sum gives its output_dtype, else the input dtype. A requested float64 gives
    float32, see sum_prod_validator. An integer total to float64 is reduced exactly in
    int64 first, so it rounds once. When an int64 sum or any product wrapped past 2**63,
    it is 2**63 or more away from the float32 total, which is then used instead. A sum
    of narrower values needs 2**32 or more elements to wrap, which is not checked.
    TensorRT may round an int32 reduction through float32 or wrap it, so an integer
    result is reduced in int64 and then cast, which wraps an int32 result like PyTorch.
    """
    input_val = args[0]
    requested = kwargs.get("dtype")
    if kwargs.get("output_dtype") is not None:
        requested = kwargs["output_dtype"]
    input_dtype = _enums.dtype._from(input_val.dtype).to(torch.dtype)
    result_dtype, accumulate, exact_to_float64 = _sum_prod_dtypes(
        target, input_dtype, requested
    )
    empty_dims = _empty_reduced_dims(
        args_bounds_check(args, 1, replacement=None), input_val.shape
    )
    if empty_dims:
        # TensorRT can fail to build a reduction of an empty tensor, whose sum or
        # product is 0 or 1.
        keepdim = args_bounds_check(args, 2, replacement=False)
        shape: List[Any] = []
        for d, size in enumerate(input_val.shape):
            if d in empty_dims:
                if keepdim:
                    shape.append(1)
            elif size >= 0:
                shape.append(size)
            else:
                shape.append(
                    impl.shape.shape(
                        ctx, target, SourceIR.ATEN, f"{name}_size_{d}", input_val, d
                    )
                )
        return impl.full.full(
            ctx,
            target,
            SourceIR.ATEN,
            f"{name}_empty",
            shape,
            int(reduce is impl.reduce.prod),
            result_dtype,
        )

    def reduced(dtype: torch.dtype, label: str) -> TRTTensor:
        return reduce(
            ctx,
            target,
            get_ir(target),
            f"{name}_{label}",
            impl.cast.to_copy(
                ctx, target, SourceIR.ATEN, f"{name}_{label}_input", input_val, dtype
            ),
            args_bounds_check(args, 1, replacement=None),
            args_bounds_check(args, 2, replacement=False),
        )

    result = reduced(accumulate, "reduce")
    # An int64 sum of 32-bit or narrower values cannot wrap below 2**32 elements.
    if exact_to_float64 and (reduce is impl.reduce.prod or input_dtype == torch.int64):
        rounded = reduced(torch.float32, "float32")
        exact = impl.cast.to_copy(
            ctx, target, SourceIR.ATEN, f"{name}_exact", result, torch.float32
        )
        # A wrapped int64 total is off by a multiple of 2**64, so a gap of 2**63 or
        # more from the float32 total means it wrapped.
        wrapped = impl.elementwise.ge(
            ctx,
            target,
            SourceIR.ATEN,
            f"{name}_wrapped",
            impl.unary.abs(
                ctx,
                target,
                SourceIR.ATEN,
                f"{name}_abs",
                impl.elementwise.sub(
                    ctx, target, SourceIR.ATEN, f"{name}_diff", rounded, exact
                ),
            ),
            2.0**63,
        )
        result = impl.condition.where(
            ctx, target, SourceIR.ATEN, f"{name}_where", rounded, exact, wrapped
        )
    return impl.cast.to_copy(
        ctx, target, SourceIR.ATEN, f"{name}_output", result, result_dtype
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.sum.default,
    capability_validator=sum_prod_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.sum.dim_IntList,
    capability_validator=sum_prod_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.prims.sum.default,
    capability_validator=sum_prod_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_sum(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return _sum_prod(ctx, target, name, impl.reduce.sum, args, kwargs)


@dynamo_tensorrt_converter(
    torch.ops.aten.prod.default,
    capability_validator=sum_prod_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.prod.dim_int,
    capability_validator=sum_prod_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_prod(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return _sum_prod(ctx, target, name, impl.reduce.prod, args, kwargs)


@dynamo_tensorrt_converter(
    torch.ops.aten.max.default,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.max.dim,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_max(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.reduce.max(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        dim=args_bounds_check(args, 1, replacement=None),
        keepdim=args_bounds_check(args, 2, replacement=False),
        return_indices=(target == torch.ops.aten.max.dim),
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.min.default,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.min.dim,
    capability_validator=one_user_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_min(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.reduce.min(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        dim=args_bounds_check(args, 1, replacement=None),
        keepdim=args_bounds_check(args, 2, replacement=False),
        return_indices=(target == torch.ops.aten.min.dim),
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(torch.ops.aten.mean.default, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.mean.dim, supports_dynamic_shapes=True)
def aten_ops_mean(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    input_val = args[0]
    dtype = kwargs.get("dtype")
    if dtype is not None:
        # PyTorch casts the input to dtype first. float64 runs as float32, as in sum.
        input_val = impl.cast.to_copy(
            ctx,
            target,
            SourceIR.ATEN,
            f"{name}_input",
            input_val,
            torch.float32 if dtype == torch.float64 else dtype,
        )
    return impl.reduce.mean(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input_val,
        args_bounds_check(args, 1, replacement=None),
        args_bounds_check(args, 2, replacement=False),
    )


@dynamo_tensorrt_converter(torch.ops.aten.exp.default, supports_dynamic_shapes=True)
def aten_ops_exp(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.exp(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.expm1.default, supports_dynamic_shapes=True)
def aten_ops_expm1(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.expm1(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.log.default, supports_dynamic_shapes=True)
def aten_ops_log(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.log(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.log2.default, supports_dynamic_shapes=True)
def aten_ops_log2(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.log2(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.log10.default, supports_dynamic_shapes=True)
def aten_ops_log10(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.log10(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


def log1p_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    input_node = node.args[0]
    input_meta = input_node.meta.get("tensor_meta")
    if input_meta is None:
        input_meta = input_node.meta.get("val")
    if input_meta is None:
        return True
    # TensorRT treats an int8 input as quantized, so math after the cast fails the build.
    if input_meta.dtype == torch.int8:
        return False
    return input_meta.dtype != torch.float64 or (
        settings is not None and settings.truncate_double
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.log1p.default,
    capability_validator=log1p_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_log1p(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.log1p(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.sqrt.default, supports_dynamic_shapes=True)
def aten_ops_sqrt(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.sqrt(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.reciprocal.default, supports_dynamic_shapes=True
)
def aten_ops_recip(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.recip(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.abs.default, supports_dynamic_shapes=True)
def aten_ops_abs(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.abs(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.sin.default, supports_dynamic_shapes=True)
def aten_ops_sin(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.sin(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.cos.default, supports_dynamic_shapes=True)
def aten_ops_cos(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.cos(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.tan.default, supports_dynamic_shapes=True)
def aten_ops_tan(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.tan(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.sinh.default, supports_dynamic_shapes=True)
def aten_ops_sinh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.sinh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.cosh.default, supports_dynamic_shapes=True)
def aten_ops_cosh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.cosh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.asin.default, supports_dynamic_shapes=True)
def aten_ops_asin(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.asin(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.acos.default, supports_dynamic_shapes=True)
def aten_ops_acos(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.acos(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.atan.default, supports_dynamic_shapes=True)
def aten_ops_atan(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.atan(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.asinh.default, supports_dynamic_shapes=True)
def aten_ops_asinh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.asinh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.acosh.default, supports_dynamic_shapes=True)
def aten_ops_acosh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.acosh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.atanh.default, supports_dynamic_shapes=True)
def aten_ops_atanh(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.atanh(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.atan2.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (TRTTensor,),
    }
)
def aten_ops_atan2(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.atan2(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.atan2.out, supports_dynamic_shapes=True)
def aten_ops_atan2_out(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> TRTTensor:
    input, other = args[0], args[1]
    # out = kwargs.get("out"),

    out_return = impl.elementwise.atan2(ctx, target, SourceIR.ATEN, name, input, other)

    return out_return


@dynamo_tensorrt_converter(torch.ops.aten.ceil.default, supports_dynamic_shapes=True)
def aten_ops_ceil(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.ceil(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(torch.ops.aten.floor.default, supports_dynamic_shapes=True)
def aten_ops_floor(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.floor(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.logical_not.default, supports_dynamic_shapes=True
)
def aten_ops_logical_not(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.logical_not(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.sym_not, supports_dynamic_shapes=True)
def aten_ops_sym_not(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.sym_not(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.sign.default, supports_dynamic_shapes=True)
def aten_ops_sign(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.sign(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.round.default, supports_dynamic_shapes=True)
def aten_ops_round(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.round(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


@dynamo_tensorrt_converter(torch.ops.aten.isinf.default, supports_dynamic_shapes=True)
def aten_ops_isinf(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.isinf(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.isnan.default, supports_dynamic_shapes=True)
def aten_ops_isnan(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.isnan(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(operator.add, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.add.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.add.Scalar, supports_dynamic_shapes=True)
def aten_ops_add(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    input, other = args[0], args[1]
    alpha = kwargs.get("alpha", 1)

    if alpha != 1:
        input, other = impl.elementwise.python_ints_as_0d(
            ctx, target, SourceIR.ATEN, name, input, other
        )
        other = impl.elementwise.mul(
            ctx,
            target,
            SourceIR.ATEN,
            name + "_alpha",
            other,
            alpha,
        )

    return impl.elementwise.add(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input,
        other,
    )


@dynamo_tensorrt_converter(operator.mul, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.mul.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.mul.Scalar, supports_dynamic_shapes=True)
def aten_ops_mul(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.mul(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.maximum.default, supports_dynamic_shapes=True)
def aten_ops_maximum(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.max(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.sym_min, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.minimum.default, supports_dynamic_shapes=True)
def aten_ops_minimum(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.min(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(operator.sub, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.sub.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.sub.Scalar, supports_dynamic_shapes=True)
def aten_ops_sub(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    input, other = args[0], args[1]
    alpha = kwargs.get("alpha", 1)

    if alpha != 1:
        input, other = impl.elementwise.python_ints_as_0d(
            ctx, target, SourceIR.ATEN, name, input, other
        )
        other = impl.elementwise.mul(
            ctx,
            target,
            SourceIR.ATEN,
            name + "_alpha",
            other,
            alpha,
        )

    return impl.elementwise.sub(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input,
        other,
    )


@dynamo_tensorrt_converter(operator.truediv, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.div.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.div.Tensor_mode, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.div.Scalar, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.div.Scalar_mode, supports_dynamic_shapes=True)
def aten_ops_div(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    rounding_mode = kwargs.get("rounding_mode")

    if rounding_mode is None:
        quotient = impl.elementwise.div(
            ctx,
            target,
            get_ir(target),
            name,
            args[0],
            args[1],
        )
        # Dividing sizes gives a Python float, which does not widen the tensors it meets.
        # Sizes are 1-D here, so make the quotient 0-D to get the same type promotion.
        if (
            target is operator.truediv
            and ctx.current_node is not None
            and isinstance(ctx.current_node.meta.get("val"), (float, torch.SymFloat))
            and tuple(quotient.shape) == (1,)
        ):
            quotient = impl.shuffle.reshape(
                ctx, target, get_ir(target), f"{name}_scalar", quotient, ()
            )
        return quotient
    elif rounding_mode == "floor":
        return impl.elementwise.floor_divide(
            ctx,
            target,
            get_ir(target),
            name,
            args[0],
            args[1],
            output_dtype=node_dtype(ctx.current_node),
        )
    elif rounding_mode == "trunc":
        return impl.elementwise.trunc_div(
            ctx,
            target,
            get_ir(target),
            name,
            args[0],
            args[1],
            output_dtype=node_dtype(ctx.current_node),
            divisor_is_cpu_scalar=is_cpu_scalar(ctx.current_node.args[1]),
        )
    else:
        raise RuntimeError(
            f"Target {target} does not support rounding mode {rounding_mode}"
        )


@dynamo_tensorrt_converter(torch.ops.prims.div.default, supports_dynamic_shapes=True)
def aten_ops_prims_div(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.prims_div(
        ctx,
        target,
        get_ir(target),
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(operator.pow, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(
    torch.ops.aten.pow.Tensor_Tensor, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(torch.ops.aten.pow.Scalar, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(
    torch.ops.aten.pow.Tensor_Scalar, supports_dynamic_shapes=True
)
def aten_ops_pow(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.pow(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.floor_divide.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.floor_divide.Scalar, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(operator.floordiv, supports_dynamic_shapes=True)
def aten_ops_floor_div(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.floor_divide(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        output_dtype=node_dtype(ctx.current_node),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.logical_and.default, supports_dynamic_shapes=True
)
def aten_ops_logical_and(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.logical_and(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.logical_or.default, supports_dynamic_shapes=True
)
def aten_ops_logical_or(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.logical_or(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.logical_xor.default, supports_dynamic_shapes=True
)
def aten_ops_logical_xor(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.logical_xor(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


# `x & False` is False whatever x is, and `x | True` is True whatever x is. For
# those two, TensorRT 11.2 folds the layer down to a constant, and it gets that
# wrong when the constant operand is smaller than the output and has to
# broadcast: the build either aborts with an internal error or the engine
# returns garbage. A Python scalar always reaches the network as a rank-0
# constant, so it always has to broadcast, so these two combinations always hit
# it. Nothing else does, including both XOR cases, since XOR has no value that
# fixes its result.
_ABSORBING_BITWISE_SCALAR = {
    torch.ops.aten.bitwise_and.Scalar: False,
    torch.ops.aten.bitwise_and.Scalar_Tensor: False,
    torch.ops.aten.bitwise_or.Scalar: True,
    torch.ops.aten.bitwise_or.Scalar_Tensor: True,
}


def _is_absorbing_bitwise_scalar(target: Target, scalar: Any) -> bool:
    """Would TensorRT evaluate this scalar bitwise op incorrectly (see above)?"""
    if target not in _ABSORBING_BITWISE_SCALAR:
        return False
    # A non-bool scalar is rejected by the dtype check further down anyway, and
    # `1 == True` in Python, so check the type before comparing the value.
    return isinstance(scalar, bool) and scalar == _ABSORBING_BITWISE_SCALAR[target]


def bitwise_type_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    supported_type = [torch.bool, bool]

    tensor_targets = [
        torch.ops.aten.bitwise_and.Tensor,
        torch.ops.aten.bitwise_or.Tensor,
        torch.ops.aten.bitwise_xor.Tensor,
    ]
    scalar_targets = [
        torch.ops.aten.bitwise_and.Scalar,
        torch.ops.aten.bitwise_or.Scalar,
        torch.ops.aten.bitwise_xor.Scalar,
    ]
    scalar_tensor_targets = [
        torch.ops.aten.bitwise_and.Scalar_Tensor,
        torch.ops.aten.bitwise_or.Scalar_Tensor,
        torch.ops.aten.bitwise_xor.Scalar_Tensor,
    ]
    if node.target in tensor_targets:
        lhs_val = node.args[0]
        rhs_val = node.args[1]
        lhs_meta = lhs_val.meta.get("val", lhs_val.meta.get("tensor_meta"))
        rhs_meta = rhs_val.meta.get("val", rhs_val.meta.get("tensor_meta"))
        if lhs_meta is None or rhs_meta is None:
            return False

        # TensorRT produces incorrect results for bitwise AND/OR when the
        # `other` operand is a rank-0 tensor. Let the partitioner keep this
        # operation in PyTorch until the TensorRT issue is resolved.
        if (
            node.target
            in (
                torch.ops.aten.bitwise_and.Tensor,
                torch.ops.aten.bitwise_or.Tensor,
            )
            and len(rhs_meta.shape) == 0
        ):
            return False

        return lhs_meta.dtype in supported_type and rhs_meta.dtype in supported_type

    elif node.target in scalar_targets:
        lhs_val = node.args[0]
        rhs_val = node.args[1]
        lhs_meta = lhs_val.meta.get("val", lhs_val.meta.get("tensor_meta"))
        if lhs_meta is None:
            return False
        if _is_absorbing_bitwise_scalar(node.target, rhs_val):
            return False
        return lhs_meta.dtype in supported_type and isinstance(rhs_val, bool)

    elif node.target in scalar_tensor_targets:
        lhs_val = node.args[0]
        rhs_val = node.args[1]
        rhs_meta = rhs_val.meta.get("val", rhs_val.meta.get("tensor_meta"))
        if rhs_meta is None:
            return False
        if _is_absorbing_bitwise_scalar(node.target, lhs_val):
            return False
        return isinstance(lhs_val, bool) and rhs_meta.dtype in supported_type

    else:
        return False


@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_and.Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_and.Scalar,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_and.Scalar_Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_bitwise_and(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.bitwise_and(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_or.Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_or.Scalar,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_or.Scalar_Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_bitwise_or(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.bitwise_or(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_xor.Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_xor.Scalar,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_xor.Scalar_Tensor,
    capability_validator=bitwise_type_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_bitwise_xor(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.bitwise_xor(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def bitwise_not_type_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    val = node.args[0]
    val_meta = val.meta.get("val", val.meta.get("tensor_meta"))

    if val_meta is None:
        return False

    supported_type = [torch.bool, bool]
    return val_meta.dtype in supported_type


@dynamo_tensorrt_converter(
    torch.ops.aten.bitwise_not.default,
    capability_validator=bitwise_not_type_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_bitwise_not(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.bitwise_not(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(torch.ops.aten.eq.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.eq.Scalar, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(operator.eq, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_eq(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.eq(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.ne.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.ne.Scalar, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_ne(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.ne(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.gt.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.gt.Scalar, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_gt(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.gt(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.ge.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.ge.Scalar, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_ge(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.ge(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.lt.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.lt.Scalar, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_lt(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.lt(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.le.Tensor, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(torch.ops.aten.le.Scalar, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_le(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.le(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


# aten.convolution(input, weight, bias, stride, padding, dilation, transposed,
#                  output_padding, groups)
_CONV_ARG_INPUT = 0
_CONV_ARG_STRIDE = 3
_CONV_ARG_DILATION = 5
_CONV_ARG_TRANSPOSED = 6
_CONV_ARG_GROUPS = 8


def turing_rejects_convolution(
    dtype: Optional[torch.dtype],
    spatial_rank: Optional[int],
    settings: Optional[CompilationSettings] = None,
    *,
    node_name: str,
    transposed: bool,
    groups: int = 1,
) -> bool:
    """Reject FP32 3D convolution and deconvolution on Turing.

    Also reject grouped FP16 forward 3D convolution before TRT-RTX 1.8.
    """
    if spatial_rank != 3 or not trt_rtx_targets_turing(settings):
        return False
    truncate_double = settings is not None and settings.truncate_double
    if dtype == torch.float64 and truncate_double:
        dtype = torch.float32
    is_grouped_fp16_forward = dtype == torch.float16 and groups > 1 and not transposed
    # TensorRT-RTX 1.8 adds an engine for grouped FP16 forward 3D convolution on Turing.
    trt_rtx_runs_grouped_fp16 = is_tensorrt_rtx_version_supported("1.8")
    if dtype == torch.float32 or (
        is_grouped_fp16_forward and not trt_rtx_runs_grouped_fp16
    ):
        _LOGGER.debug(
            "TensorRT-RTX cannot execute 3D convolution '%s' on Turing (SM 7.5) "
            "with dtype=%s, groups=%s, and transposed=%s. Use PyTorch.",
            node_name,
            dtype,
            groups,
            transposed,
        )
        return True
    return False


def convolution_capability_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject convolutions that TRT-RTX cannot execute.

    TRT-RTX does not support transposed convolution with stride > 1 and dilation > 1.
    On Turing, there are more restrictions: see :func:`turing_rejects_convolution`.
    """
    if not ENABLED_FEATURES.tensorrt_rtx:
        return True

    if (
        args_bounds_check(node.args, _CONV_ARG_TRANSPOSED)
        and (stride := args_bounds_check(node.args, _CONV_ARG_STRIDE))
        and (dilation := args_bounds_check(node.args, _CONV_ARG_DILATION))
        and any(s > 1 for s in stride)
        and any(d > 1 for d in dilation)
    ):
        _LOGGER.debug(
            "Strided + dilated deconvolution '%s' is not supported on "
            "TensorRT-RTX. Falling back to PyTorch.",
            node.name,
        )
        return False

    input_node = node.args[_CONV_ARG_INPUT]
    if (val := getattr(input_node, "meta", {}).get("val")) is not None:
        dtype = val.dtype
        spatial_rank = val.ndim - 2
    else:
        dtype = None
        spatial_rank = None
    return not turing_rejects_convolution(
        dtype,
        spatial_rank,
        settings,
        node_name=node.name,
        transposed=args_bounds_check(node.args, _CONV_ARG_TRANSPOSED, False),
        groups=args_bounds_check(node.args, _CONV_ARG_GROUPS, 1),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.convolution.default,
    capability_validator=convolution_capability_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (np.ndarray, torch.Tensor, TRTTensor),
        2: (np.ndarray, torch.Tensor, TRTTensor),
    }
)
def aten_ops_convolution(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    is_transposed = args[6]
    is_conv1d = len(args[0].shape) == 3
    if not is_transposed:
        return impl.conv.convNd(
            ctx,
            target,
            source_ir=SourceIR.ATEN,
            name=name,
            is_conv1d=is_conv1d,
            input=args[0],
            weight=args[1],
            bias=args_bounds_check(args, 2, None),
            stride=args[3],
            padding=args[4],
            dilation=args[5],
            groups=args[8],
        )
    else:
        return impl.deconv.deconvNd(
            ctx,
            target,
            source_ir=SourceIR.ATEN,
            name=name,
            is_deconv1d=is_conv1d,
            input=args[0],
            weight=args[1],
            bias=args_bounds_check(args, 2, None),
            stride=args[3],
            padding=args[4],
            dilation=args[5],
            output_padding=args[7],
            groups=args[8],
        )


# Above this many rows in either operand, the p == 2 path of
# impl.normalization.cdist_forward switches from a broadcast-subtract to a matrix
# multiply. Kept deliberately in sync with the threshold in that converter.
# aten._cdist_forward(x1, x2, p, compute_mode)
_CDIST_ARG_P = 2
_CDIST_ARG_COMPUTE_MODE = 3


def cdist_forward_capability_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject the cdist variants whose converter emits a GEMM, on Turing (SM 7.5).

    The GEMM is emitted *inside* the converter, so the graph holds one
    ``_cdist_forward`` node and no ``mm``/``bmm`` for ``gemm_capability_validator`` to
    reject, and TensorRT-RTX then fails. Which arguments emit one is decided by
    ``cdist_emits_matmul``, the converter's own predicate, so the two cannot drift.
    """
    if not trt_rtx_targets_turing(settings):
        return True

    def operand_rows(operand: Argument) -> Optional[int]:
        val = operand.meta.get("val") if hasattr(operand, "meta") else None
        shape = getattr(val, "shape", None)
        if shape is None or len(shape) < 2:
            return None
        rows = shape[-2]
        return rows if isinstance(rows, int) else None

    operands = node.args[:2]  # x1, x2
    if not impl.normalization.ops.cdist_emits_matmul(
        args_bounds_check(node.args, _CDIST_ARG_P, replacement=2.0),
        args_bounds_check(node.args, _CDIST_ARG_COMPUTE_MODE, replacement=None),
        [operand_rows(operand) for operand in operands],
    ):
        return True

    _LOGGER.debug(
        "cdist '%s' computes p=2 as a matrix multiply, which is not supported on "
        "TensorRT-RTX for Turing (SM 7.5). Falling back to PyTorch.",
        node.name,
    )
    return False


@dynamo_tensorrt_converter(
    torch.ops.aten._cdist_forward.default,
    capability_validator=cdist_forward_capability_validator,
)
def aten_ops_cdist_forward(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.cdist_forward(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        x1=args[0],
        x2=args[1],
        p=args[2],
        compute_mode=args_bounds_check(args, 3, None),
    )


_POOL_SPATIAL_RANK = {
    torch.ops.aten.avg_pool1d.default: 1,
    torch.ops.aten.avg_pool2d.default: 2,
    torch.ops.aten.avg_pool3d.default: 3,
    torch.ops.aten.max_pool1d.default: 1,
    torch.ops.aten.max_pool2d.default: 2,
    torch.ops.aten.max_pool3d.default: 3,
}


def _pool_within_limits(pool_node: Node, ceil_mode: bool) -> bool:
    """TensorRT's limits on the pooling window, stride and padding, which hold in any
    mode. Sizes that are graph values are left to the converter."""
    if pool_node.all_input_nodes != [pool_node.args[0]]:
        return True
    spatial_rank = _POOL_SPATIAL_RANK[pool_node.target]
    kernel_size = extend_attr_to_tuple(pool_node.args[1], spatial_rank)
    # A 1D pool runs as a 2D pool.
    max_window = impl.pool.MAX_POOLING_WINDOW[max(spatial_rank, 2)]
    if math.prod(kernel_size) >= max_window:
        _LOGGER.debug(
            f"This pooling needs a window of fewer than {max_window} elements, got kernel_size={kernel_size}."
        )
        return False
    stride = args_bounds_check(pool_node.args, 2, replacement=[])
    stride = extend_attr_to_tuple(stride, spatial_rank) if stride else kernel_size
    padding = extend_attr_to_tuple(
        args_bounds_check(pool_node.args, 3, replacement=0), spatial_rank
    )
    post_padding = list(padding)
    if ceil_mode:
        extra_padding = impl.pool.ceil_mode_extra_padding(kernel_size, stride, padding)
        post_padding = [p + e for p, e in zip(padding, extra_padding)]
    max_stride = impl.pool.MAX_POOLING_STRIDE_AND_PADDING
    if max(*stride, *post_padding) > max_stride:
        _LOGGER.debug(
            f"This pooling needs a stride and padding of at most {max_stride}, got stride={stride} and post-padding={post_padding}."
        )
        return False
    max_rtx_window = impl.pool.MAX_RTX_POOLING_WINDOW
    if ENABLED_FEATURES.tensorrt_rtx and max(kernel_size) > max_rtx_window:
        _LOGGER.debug(
            f"TensorRT-RTX needs a pooling window of at most {max_rtx_window} in each dimension, got kernel_size={kernel_size}."
        )
        return False
    return True


def _pool_input_supported(
    pool_node: Node, settings: Optional[CompilationSettings], ceil_mode: bool
) -> bool:
    """Whether the pooling converters can take this input. Only ceil_mode pools need the
    input shape and dtype. A 1D pool or a known unbatched input fails to build in any
    mode."""
    import tensorrt as trt

    meta = pool_node.args[0].meta
    val = meta.get("val", meta.get("tensor_meta"))
    spatial_rank = _POOL_SPATIAL_RANK[pool_node.target]
    if spatial_rank == 1:
        _LOGGER.debug("This pooling in 1D converts only after lowering to 2D.")
        return False
    if val is None:
        if ceil_mode:
            _LOGGER.debug("This pooling needs the input shape, which is unknown.")
        return not ceil_mode
    if len(val.shape) != spatial_rank + 2:
        _LOGGER.debug(
            f"This pooling needs a batched input, got shape={tuple(val.shape)}."
        )
        return False
    if not ceil_mode:
        return True
    if pool_node.all_input_nodes != [pool_node.args[0]]:
        _LOGGER.debug(
            "This pooling needs a kernel_size, stride and padding that are not graph values."
        )
        return False
    if not val.dtype.is_floating_point:
        _LOGGER.debug(f"This pooling needs a floating point input, got {val.dtype}.")
        return False
    if val.dtype == torch.float64 and not (
        settings is not None and settings.truncate_double
    ):
        _LOGGER.debug("This pooling of float64 needs truncate_double=True.")
        return False
    # TensorRT 10.3, kept for JetPack, cannot build a strongly typed bfloat16 pool.
    if val.dtype == torch.bfloat16 and trt.__version__.startswith("10.3."):
        _LOGGER.debug("This pooling of bfloat16 does not build on TensorRT 10.3.")
        return False
    return True


def avg_pool_param_validator(
    pool_node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    ceil_mode = args_bounds_check(pool_node.args, 4, False)
    divisor_override = args_bounds_check(pool_node.args, 6)

    if not (
        _pool_input_supported(pool_node, settings, ceil_mode)
        and _pool_within_limits(pool_node, ceil_mode)
    ):
        return False

    if divisor_override is not None:
        _LOGGER.debug(
            f"Currently we don't support divisor_override, got divisor_override={divisor_override}."
        )
        return False

    dtype = node_dtype(pool_node.args[0])
    if dtype is not None and not dtype.is_floating_point:
        # TensorRT averages only floats, and float32 rounds an integer past 2**24.
        _LOGGER.debug(f"Integer pooling runs in PyTorch, got dtype={dtype}.")
        return False

    return True


# Note: AvgPool1d uses avg_pool2d as it converts to 2D first.
@dynamo_tensorrt_converter(
    torch.ops.aten.avg_pool1d.default,
    capability_validator=avg_pool_param_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.avg_pool2d.default,
    capability_validator=avg_pool_param_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.avg_pool3d.default,
    capability_validator=avg_pool_param_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_avg_pool(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pool.avg_poolNd(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=args[0],
        kernel_size=extend_attr_to_tuple(args[1], _POOL_SPATIAL_RANK[target]),
        stride=args_bounds_check(args, 2, replacement=[]),
        padding=args_bounds_check(args, 3, replacement=0),
        ceil_mode=args_bounds_check(args, 4, replacement=False),
        count_include_pad=args_bounds_check(args, 5, replacement=True),
        divisor_override=args_bounds_check(args, 6, replacement=None),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.adaptive_avg_pool1d.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_adaptive_avg_pool1d(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pool.adaptive_avg_pool1d(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=args[0],
        output_size=args[1],
    )


def adaptive_avg_pool_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # A symbolic trace can keep the output size as a graph value. The pooling bins are
    # computed from the sizes when the engine is built, and an empty output has none.
    output_size = node.args[1]
    if not isinstance(output_size, (list, tuple)) or not all(
        isinstance(size, int) and size > 0 for size in output_size
    ):
        return False
    meta = node.args[0].meta
    input_val = meta.get("val", meta.get("tensor_meta"))
    # The converter reads the sizes from the TensorRT tensor, so it needs no metadata.
    if input_val is None:
        return True
    # Without truncate_double, a float64 engine input does not match the graph.
    if input_val.dtype == torch.float64 and not (settings and settings.truncate_double):
        return False
    # TensorRT cannot build a pooling of an empty channel, and an empty or dynamic pooled
    # axis has no bins to compute.
    channels = input_val.shape[-len(output_size) - 1]
    spatial_size = input_val.shape[-len(output_size) :]
    return not (isinstance(channels, int) and channels == 0) and all(
        isinstance(size, int) and size > 0 for size in spatial_size
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.adaptive_avg_pool2d.default,
    capability_validator=adaptive_avg_pool_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._adaptive_avg_pool2d.default,
    capability_validator=adaptive_avg_pool_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.adaptive_avg_pool3d.default,
    capability_validator=adaptive_avg_pool_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._adaptive_avg_pool3d.default,
    capability_validator=adaptive_avg_pool_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_adaptive_avg_poolNd(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pool.adaptive_avg_poolNd(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=args[0],
        output_size=args[1],
    )


def adaptive_max_pool_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # Only the pooled values are converted, so the indices output must be unused.
    if not one_user_validator(node):
        return False
    input_val = node.args[0].meta.get("val")
    if input_val is None:
        return False
    # Without truncate_double, a float64 engine input does not match the graph.
    if input_val.dtype == torch.float64 and not (settings and settings.truncate_double):
        return False
    # The pooling bins are computed from the sizes when the engine is built, and an empty
    # output has none.
    output_size = node.args[1]
    spatial_size = input_val.shape[-len(output_size) :]
    if not all(
        isinstance(size, int) and size > 0 for size in (*spatial_size, *output_size)
    ):
        return False
    # TensorRT-RTX hits an illegal memory access on an output axis larger than its input.
    return not (
        ENABLED_FEATURES.tensorrt_rtx
        and any(out > size for out, size in zip(output_size, spatial_size))
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.adaptive_max_pool2d.default,
    capability_validator=adaptive_max_pool_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.adaptive_max_pool3d.default,
    capability_validator=adaptive_max_pool_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_adaptive_max_poolNd(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    output_size = args[1]
    output = impl.pool.adaptive_max_poolNd(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=impl.shuffle.check_static_size_and_reshape(
            ctx,
            target,
            SourceIR.ATEN,
            name,
            args[0],
            ctx.current_node.args[0].meta["val"].shape[-len(output_size) :],
        ),
        output_size=output_size,
    )
    return output, None


def topk_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    k = node.args[1]
    # For a 0-d input and k=0, PyTorch gives 0-d results, which a TopK layer cannot.
    value = getattr(node.args[0], "meta", {}).get("val")
    if k == 0 and isinstance(value, torch.Tensor) and value.dim() == 0:
        return False
    return topk_sort_validator(k)


def sort_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    meta = node.args[0].meta
    meta_data = meta.get("val", meta.get("tensor_meta"))
    if meta_data is None:
        return False
    shape = meta_data.shape
    if len(shape) == 0:
        # A 0-D (scalar) input has no dim to normalize -- get_positive_dim
        # would compute dim % 0 (ZeroDivisionError). Fall back to PyTorch
        # rather than crash the partitioner; sorting a scalar is a no-op.
        _LOGGER.debug(
            f"[sort validator] Skipping node {node.name} with 0-D (scalar) "
            "input; aten.sort will run in PyTorch."
        )
        return False
    dim = args_bounds_check(node.args, 1, -1)
    dim = get_positive_dim(dim, len(shape))
    k = shape[dim]
    if not isinstance(k, int):
        return False
    return topk_sort_validator(k)


def topk_sort_validator(k: int) -> bool:
    # topk layer supports dynamic k value but we cannot determine supported dynamic topk value at
    # compile time.
    if k == DYNAMIC_DIM or not isinstance(k, int):
        _LOGGER.warning(
            "[top_k validator] It's not expected for k to be a dynamic or data-dependent value. aten::topk will run in PyTorch"
        )
        return False

    if k > 3840:
        _LOGGER.warning(
            f"[top_k validator] Currently only topk values up to 3840 are supported, got k={k}. Therefore, aten::topk will run in PyTorch"
        )
        return False
    return True


def max_pool_param_validator(
    pool_node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    dilation = args_bounds_check(pool_node.args, 4, 1)
    ceil_mode = args_bounds_check(pool_node.args, 5, False)

    # Export and symbolic traces can write the default dilation as a list of ones.
    if isinstance(dilation, (list, tuple)) and all(d == 1 for d in dilation):
        dilation = 1

    if dilation != 1:
        _LOGGER.debug(f"Currently we don't support dilation, got dilation={dilation}.")
        return False

    if not (
        _pool_input_supported(pool_node, settings, ceil_mode)
        and _pool_within_limits(pool_node, ceil_mode)
    ):
        return False

    dtype = node_dtype(pool_node.args[0])
    if dtype is not None and not dtype.is_floating_point and dtype != torch.int8:
        # TensorRT max-pools int8 exactly. Other integers would pool in float32,
        # which rounds past 2**24.
        _LOGGER.debug(f"Integer pooling runs in PyTorch, got dtype={dtype}.")
        return False

    return True


# Note: MaxPool1d uses max_pool2d as it converts to 2D first.
@dynamo_tensorrt_converter(
    torch.ops.aten.max_pool1d.default,
    capability_validator=max_pool_param_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.max_pool2d.default,
    capability_validator=max_pool_param_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.max_pool3d.default,
    capability_validator=max_pool_param_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_max_pool(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pool.max_poolNd(
        ctx,
        target,
        source_ir=SourceIR.ATEN,
        name=name,
        input=args[0],
        kernel_size=extend_attr_to_tuple(args[1], _POOL_SPATIAL_RANK[target]),
        stride=args_bounds_check(args, 2, replacement=[]),
        padding=args_bounds_check(args, 3, replacement=0),
        dilation=args_bounds_check(args, 4, replacement=1),
        ceil_mode=args_bounds_check(args, 5, replacement=False),
    )


@dynamo_tensorrt_converter(torch.ops.aten.reshape.default, supports_dynamic_shapes=True)
@dynamo_tensorrt_converter(
    torch.ops.aten._reshape_copy.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(torch.ops.aten.view.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_reshape(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shuffle.reshape(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        shape=args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.pixel_shuffle.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_pixel_shuffle(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shuffle.pixel_shuffle(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.pixel_unshuffle.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_pixel_unshuffle(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shuffle.pixel_unshuffle(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.resize_.default)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_resize(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.shuffle.resize(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        sizes=args[1],
    )


@enforce_tensor_types({0: (TRTTensor,)})
@dynamo_tensorrt_converter(torch.ops.aten.argmax.default, supports_dynamic_shapes=True)
def aten_ops_argmax(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.topk.argmax(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        dim=args_bounds_check(args, 1),
        keep_dim=args_bounds_check(args, 2, False),
    )


@enforce_tensor_types({0: (TRTTensor,)})
@dynamo_tensorrt_converter(torch.ops.aten.argmin.default, supports_dynamic_shapes=True)
def aten_ops_argmin(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.topk.argmin(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        dim=args_bounds_check(args, 1),
        keep_dim=args_bounds_check(args, 2, False),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.addmm.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (np.ndarray, torch.Tensor, TRTTensor),
        2: (np.ndarray, torch.Tensor, TRTTensor),
    }
)
def aten_ops_addmm(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.addmm.addmm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
        beta=kwargs.get("beta", 1),
        alpha=kwargs.get("alpha", 1),
    )


def addmm_activation_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    input_val, mat1_val, mat2_val = (
        arg.meta.get("val", arg.meta.get("tensor_meta")) for arg in node.args[:3]
    )
    if input_val is None or mat1_val is None or mat2_val is None:
        return False
    # Without truncate_double, a float64 engine input does not match the graph.
    if input_val.dtype == torch.float64 and not (settings and settings.truncate_double):
        return False
    # The addmm helper cannot build an empty product, and with an empty inner dimension
    # PyTorch's CUDA op returns the bias without the activation. A symbolic inner
    # dimension, such as one from a boolean mask, can be 0 at run time.
    if not isinstance(mat1_val.shape[1], int) or any(
        isinstance(size, int) and size == 0
        for size in (*mat1_val.shape, *mat2_val.shape)
    ):
        return False
    return gemm_capability_validator(node, settings)


@dynamo_tensorrt_converter(
    torch.ops.aten._addmm_activation.default,
    capability_validator=addmm_activation_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (np.ndarray, torch.Tensor, TRTTensor),
        2: (np.ndarray, torch.Tensor, TRTTensor),
    }
)
def aten_ops_addmm_activation(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    out = impl.addmm.addmm(
        ctx,
        target,
        SourceIR.ATEN,
        f"{name}_addmm",
        args[0],
        args[1],
        args[2],
        beta=kwargs.get("beta", 1),
        alpha=kwargs.get("alpha", 1),
    )
    if kwargs.get("use_gelu", False):
        # PyTorch's CUDA op applies the tanh approximation of GELU at every beta.
        return impl.activation.gelu(
            ctx, target, SourceIR.ATEN, f"{name}_gelu", out, "tanh"
        )
    return impl.activation.relu(ctx, target, SourceIR.ATEN, f"{name}_relu", out)


@dynamo_tensorrt_converter(
    torch.ops.aten.constant_pad_nd.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_constant_pad(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pad.constant_padNd(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args_bounds_check(args, 2, 0),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.reflection_pad1d.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.reflection_pad2d.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.reflection_pad3d.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_reflection_pad(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pad.reflection_padNd(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.replication_pad1d.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.replication_pad2d.default, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.replication_pad3d.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_replication_pad(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pad.replication_padNd(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._pad_circular.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_circular_pad(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pad.circular_padNd(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(torch.ops.aten.pad.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_pad(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.pad.pad(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        pad=args[1],
        mode=args_bounds_check(args, 2, "constant"),
        value=args_bounds_check(args, 3, None),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_nearest1d.vec, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_nearest2d.vec, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_nearest3d.vec, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_upsample_nearest(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.upsample.upsample(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        size=args_bounds_check(args, 1),
        scale_factor=args_bounds_check(args, 2),
        mode="nearest",
        align_corners=False,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_linear1d.vec, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_bilinear2d.vec, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_trilinear3d.vec, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_upsample_linear(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.upsample.upsample(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        size=args_bounds_check(args, 1),
        scale_factor=args_bounds_check(args, 3),
        mode="linear",
        align_corners=args[2],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.upsample_bicubic2d.vec, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_upsample_bicubic2d(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.upsample.upsample(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        size=args_bounds_check(args, 1),
        scale_factor=args_bounds_check(args, 3),
        mode="bicubic",
        align_corners=args[2],
    )


def _feeds_on_converted_antialiased_resize(
    node: Node, converted: Dict[Node, bool]
) -> bool:
    seen: set[Node] = set()
    pending = list(node.all_input_nodes)
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        if source.target in (
            torch.ops.aten.convolution.default,
            torch.ops.aten.matmul.default,
        ):
            continue
        if source in converted:
            if converted[source]:
                return True
            # A resize kept in PyTorch splits the graph, so nothing before it can fuse.
            continue
        pending.extend(source.all_input_nodes)
    return False


def _depends_on_converted_antialiased_resize(
    node: Node, settings: Optional[CompilationSettings]
) -> bool:
    # Each earlier resize is decided once, in graph order, from the decisions before it.
    # Validating it again from every later resize takes exponential time and recursion.
    converted: Dict[Node, bool] = {}
    for earlier in node.graph.nodes:
        if earlier is node:
            break
        if getattr(earlier.target, "overloadpacket", None) in (
            torch.ops.aten._upsample_bilinear2d_aa,
            torch.ops.aten._upsample_bicubic2d_aa,
        ):
            converted[earlier] = _antialiased_resize_converts_alone(
                earlier, settings
            ) and not _feeds_on_converted_antialiased_resize(earlier, converted)
    return _feeds_on_converted_antialiased_resize(node, converted)


def antialias_default_supported() -> bool:
    """Returns whether convert_antialiased_resize=None can convert here: with TensorRT,
    not TensorRT-RTX, of a major and minor version in
    DEFAULT_ANTIALIAS_TENSORRT_VERSIONS, on a GPU of a compute capability in
    DEFAULT_ANTIALIAS_COMPUTE_CAPABILITIES. Its output was measured to match PyTorch's
    only there.
    """
    import tensorrt as trt

    return (
        not ENABLED_FEATURES.tensorrt_rtx
        and ".".join(trt.__version__.split(".")[:2])
        in impl.upsample.DEFAULT_ANTIALIAS_TENSORRT_VERSIONS
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()
        in impl.upsample.DEFAULT_ANTIALIAS_COMPUTE_CAPABILITIES
    )


@functools.lru_cache(maxsize=None)
def _log_antialias_default_unsupported() -> None:
    import tensorrt as trt

    capability = (
        torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    )
    rtx = "-RTX" if ENABLED_FEATURES.tensorrt_rtx else ""
    _LOGGER.info(
        "convert_antialiased_resize=None keeps antialiased resizes in PyTorch with "
        f"TensorRT{rtx} {trt.__version__} on compute capability {capability}, where "
        "its output was not measured. Set it to True to convert them."
    )


def _antialiased_resize_converts_alone(
    node: Node, settings: Optional[CompilationSettings]
) -> bool:
    convert = None if settings is None else settings.convert_antialiased_resize
    if convert is not None and not convert:
        _LOGGER.debug(
            "antialiased resize runs in PyTorch with convert_antialiased_resize=False"
        )
        return False
    if convert is None and not antialias_default_supported():
        _log_antialias_default_unsupported()
        return False
    # These engines can run on other GPUs or TensorRT versions, and these build settings
    # can pick other kernels, where the default's output was not measured.
    if (
        convert is None
        and settings is not None
        and (
            settings.hardware_compatible
            or settings.version_compatible
            or settings.enable_cross_compile_for_windows
            or settings.optimization_level != _defaults.OPTIMIZATION_LEVEL
            or settings.tiling_optimization_level != _defaults.TILING_OPTIMIZATION_LEVEL
            or settings.l2_limit_for_tiling != _defaults.L2_LIMIT_FOR_TILING
            or settings.build_route != _defaults.BUILD_ROUTE
            or settings.tune_build_routes != _defaults.TUNE_BUILD_ROUTES
            or settings.tune_build_route_file != _defaults.TUNE_BUILD_ROUTE_FILE
        )
    ):
        _LOGGER.debug(
            "antialiased resize runs in PyTorch in hardware-compatible, "
            "version-compatible and Windows engines and with non-default build "
            "settings unless convert_antialiased_resize=True"
        )
        return False
    meta = node.args[0].meta
    input_val = meta.get("val", meta.get("tensor_meta"))
    if input_val is None:
        _LOGGER.debug("antialiased resize needs the input metadata, falling back")
        return False
    # Integer inputs would need ATen's rounding, which the float32 sums do not do.
    if not input_val.dtype.is_floating_point:
        _LOGGER.debug(
            "antialiased resize of an integer input is not supported, falling back"
        )
        return False
    # Half-precision inputs round differently from the kernel, and bicubic stays opt-in.
    if convert is None and (
        node.target != torch.ops.aten._upsample_bilinear2d_aa.default
        or input_val.dtype != torch.float32
    ):
        _LOGGER.debug(
            "antialiased resize other than float32 bilinear runs in PyTorch unless "
            "convert_antialiased_resize=True"
        )
        return False
    if input_val.dtype == torch.float64 and not (
        settings is not None and settings.truncate_double
    ):
        _LOGGER.debug(
            "antialiased resize of a float64 input needs truncate_double=True, "
            "falling back"
        )
        return False
    # The weights come from the spatial sizes, so they must be static.
    if not all(isinstance(s, int) for s in (*input_val.shape[-2:], *node.args[1])):
        _LOGGER.debug(
            "antialiased resize needs a static height, width and output size, "
            "falling back"
        )
        return False
    if convert is None:
        scales = (args_bounds_check(node.args, 3), args_bounds_check(node.args, 4))
        for n, out, scale in zip(input_val.shape[-2:], node.args[1], scales):
            if not impl.upsample.antialias_converts_by_default(
                n, out, node.args[2], scale
            ):
                _LOGGER.debug(
                    "antialiased bilinear upscale, or downscale with more than "
                    f"{impl.upsample.DEFAULT_MAX_ANTIALIAS_TAPS} taps per output pixel, "
                    "runs in PyTorch unless convert_antialiased_resize=True"
                )
                return False
    # TensorRT can fuse the resize into what reads it and round differently, as into a
    # matmul along the width, also through a pointwise op such as relu. So by default
    # each reader, past pointwise ops, must be of a kind measured exact: an output, a
    # resize, a convolution, or, after a permute, a Linear over the channels or a matmul
    # along the height. The check runs again on the engine's own graph, where a reader
    # left in PyTorch is an output, so the permute may feed an output too.
    readers, seen = list(node.users), set()
    while convert is None and readers:
        user = readers.pop()
        if user in seen:
            continue
        seen.add(user)
        if torch.Tag.pointwise in getattr(user.target, "tags", ()):
            readers.extend(user.users)
        elif not (
            user.op == "output"
            or user.target in (node.target, torch.ops.aten.convolution.default)
            or (
                user.target == torch.ops.aten.permute.default
                and (
                    (
                        list(user.args[1]) == [0, 2, 3, 1]
                        and all(
                            u.op == "output"
                            or u.target == torch.ops.aten.linear.default
                            for u in user.users
                        )
                    )
                    or (
                        list(user.args[1]) == [0, 1, 3, 2]
                        and all(
                            u.op == "output"
                            or (
                                u.target == torch.ops.aten.matmul.default
                                and u.args[0] is user
                            )
                            for u in user.users
                        )
                    )
                )
            )
        ):
            _LOGGER.debug(
                "antialiased resize read by an operation not measured to keep its "
                "output exact runs in PyTorch unless convert_antialiased_resize=True"
            )
            return False
    return True


def antialiased_upsample_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if not _antialiased_resize_converts_alone(node, settings):
        return False
    # TensorRT can fuse a resize with an earlier one it depends on into one kernel that
    # builds and runs slowly, also across pointwise operations. Across a convolution or
    # a matrix multiply it does not, so the check does not look past those.
    if (
        settings is None or settings.convert_antialiased_resize is None
    ) and _depends_on_converted_antialiased_resize(node, settings):
        _LOGGER.debug(
            "antialiased resize that depends on another converted antialiased "
            "resize runs in PyTorch unless convert_antialiased_resize=True"
        )
        return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten._upsample_bilinear2d_aa.default,
    capability_validator=antialiased_upsample_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten._upsample_bicubic2d_aa.default,
    capability_validator=antialiased_upsample_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_upsample_antialias(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    meta = ctx.current_node.args[0].meta
    input_val = meta.get("val", meta.get("tensor_meta"))
    return impl.upsample.upsample_antialias(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        impl.shuffle.check_static_size_and_reshape(
            ctx, target, SourceIR.ATEN, name, args[0], input_val.shape[-2:]
        ),
        size=args[1],
        align_corners=args[2],
        scales=(args_bounds_check(args, 3), args_bounds_check(args, 4)),
        mode=(
            "bilinear"
            if target == torch.ops.aten._upsample_bilinear2d_aa.default
            else "bicubic"
        ),
        # A float64 input arrives here truncated to float32, but ATen computes its
        # weights in float64.
        float64_weights=input_val.dtype == torch.float64,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.topk.default,
    capability_validator=topk_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_topk(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.topk.topk(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        k=args[1],
        dim=args_bounds_check(args, 2, -1),
        largest=args_bounds_check(args, 3, True),
        sorted=args_bounds_check(args, 4, True),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.sort.default,
    capability_validator=sort_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_sort(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.topk.sort(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        dim=args_bounds_check(args, 1, -1),
        descending=args_bounds_check(args, 2, False),
    )


# Caps the engine device memory of one sort, which grows with its counts. A dynamic length counts
# at its upper bound. The cap also keeps the int32 flat index into the counts below 2**31.
_MAX_SORT_COUNTS = 2**24
# TensorRT builds the sort's tensors of one value per count as one layer, which needed 6 to 8
# bytes of workspace per count on H100 with TensorRT 11.5. Twice that leaves room for other
# versions and GPUs. TensorRT adds up the workspace of sorts that do not depend on each other.
_SORT_WORKSPACE_PER_COUNT = 16
# Past this many key values the sort was slower than in PyTorch on H100.
_MAX_SORT_KEY_VALUES = 2**13
_SORT_OPT_OUT = (
    'To run the sort in PyTorch, pass torch_executed_ops={"torch.ops.aten.sort.stable"} to '
    "torch_tensorrt.compile. A serialized engine cannot run it in PyTorch."
)


def _sort_counts(node: Node, num_key_values: int) -> Optional[int]:
    """The counts of the sort ``node``: one per key value for each element of the row, padded
    to whole tiles. None when its length has no upper bound."""
    data = node.args[0].meta["val"]
    length = data.shape[get_positive_dim(node.kwargs.get("dim", -1), data.dim())]
    # The device memory of a dynamic length is set by its upper bound.
    if not isinstance(length, int):
        length = extract_var_range_info(length)["max"]
        if length is None:
            return None
    tile: int = impl.topk._COUNTING_SORT_TILE
    counts: int = (length + tile - 1) // tile * tile * num_key_values
    return counts


def _sort_cost(node: Node, num_key_values: int, workspace_size: int) -> Optional[str]:
    """Why sorting the input of ``node`` with this many key values costs too much, else None."""
    if num_key_values > _MAX_SORT_KEY_VALUES:
        return (
            f"its keys take {num_key_values} values, more than {_MAX_SORT_KEY_VALUES}, where "
            "PyTorch sorts them faster"
        )
    counts = _sort_counts(node, num_key_values)
    if counts is None:
        return "its length has no upper bound"
    if counts > _MAX_SORT_COUNTS:
        return (
            f"it needs more than {_MAX_SORT_COUNTS} counts, where the sort would hold too "
            "much device memory"
        )
    # A workspace_size of 0 keeps TensorRT's default, the device's total memory.
    if workspace_size:
        budget = workspace_size // _SORT_WORKSPACE_PER_COUNT
        others = (
            _sort_counts(n, n.meta[NUM_SORT_KEY_VALUES]) or 0
            for n in node.graph.nodes
            if n is not node
            and n.target == torch.ops.aten.sort.stable
            and sort_stable_validator(n)
        )
        # A sort that does not fit alone runs in PyTorch. Sorts in sequence count too.
        counts += sum(c for c in others if c <= budget)
        if counts > budget:
            return (
                f"the sorts in its graph need up to {counts * _SORT_WORKSPACE_PER_COUNT} "
                f"bytes of workspace, more than workspace_size={workspace_size}"
            )
    return None


def sort_converter_unavailable() -> Optional[str]:
    """Why this build converts no stable sort, else None. The annotate_sort_num_keys pass skips
    its work then."""
    # The converter has not been tested on TensorRT-RTX.
    if ENABLED_FEATURES.tensorrt_rtx:
        return "is not converted on TensorRT-RTX"
    # Before 10.8 each cumulative sum in the converter is a loop over the summed dim.
    if not is_tensorrt_version_supported("10.8.0"):
        return "needs TensorRT 10.8 or newer to be converted"
    return None


def sort_stable_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """A stable sort of integer positions in one row, such as expert ids in mixture-of-experts routing.

    It needs the number of key values, which the annotate_sort_num_keys lowering pass records
    when it can prove it. The converter holds one count per key value for every element of the
    sorted dim, padded to whole tiles, and the counts of the sorts that fit alone must fit in
    workspace_size together. A dynamic length needs an upper bound: for an nn.Module the
    max_shape of its Input gives one, and an ExportedProgram needs a bounded dim such as
    torch.export.Dim(max=...). The converter refuses Input shapes outside the exported program's
    ranges, which only convert_exported_program_to_serialized_trt_engine accepts.
    """
    unavailable = sort_converter_unavailable()
    if unavailable is not None:
        _LOGGER.debug(
            f"[sort.stable validator] {node.name} {unavailable}; "
            "aten.sort.stable will run in PyTorch."
        )
        return False
    # The converter reads the sorted tensor at args[0], and a pass can pass it by keyword.
    data = node.args[0].meta.get("val") if node.args else None
    if (
        not isinstance(data, torch.Tensor)
        or data.dim() == 0
        or data.dtype not in (torch.int32, torch.int64)
    ):
        _LOGGER.debug(
            f"[sort.stable validator] {node.name} does not sort int32 or int64 keys of rank 1 "
            "or more; aten.sort.stable will run in PyTorch."
        )
        return False
    dim = get_positive_dim(node.kwargs.get("dim", -1), data.dim())
    # The converter flattens its input into one row, so it cannot sort more than one.
    if not all(
        statically_known_true(size == 1)
        for d, size in enumerate(data.shape)
        if d != dim
    ):
        _LOGGER.debug(
            f"[sort.stable validator] {node.name} may sort more than one row, and the "
            "converter sorts a single row; aten.sort.stable will run in PyTorch."
        )
        return False
    num_key_values = node.meta.get(NUM_SORT_KEY_VALUES)
    if num_key_values is None:
        _LOGGER.debug(
            f"[sort.stable validator] Cannot tell the range of the keys of {node.name}: "
            "annotate_sort_num_keys recorded none (see its debug log). Only positions along a "
            "dim of known size, such as topk indices, are supported; aten.sort.stable will run "
            "in PyTorch."
        )
        return False
    # The range holds for the shapes the keys were made from at compile time. Keys made in
    # PyTorch, or passed into the engine, come from whatever the caller passes, so a wider input
    # would give keys past the range. The partitioners send a sort to PyTorch when they do not
    # put it in the engine that makes its keys, and in that engine the keys are made by its ops.
    if key_chain(node.args[0]) is None:
        _LOGGER.debug(
            f"[sort.stable validator] The keys of {node.name} are not made by a topk, argmax or "
            "argmin in its engine; aten.sort.stable will run in PyTorch."
        )
        return False
    # An empty row gives the converter zero-size tiles, which fail the engine build. A plain
    # comparison raises when the length depends on the data; this never guards.
    length = data.shape[dim]
    if not statically_known_true(length > 0):
        _LOGGER.debug(
            f"[sort.stable validator] {node.name} may sort an empty row; "
            "aten.sort.stable will run in PyTorch."
        )
        return False
    too_costly = _sort_cost(
        node, num_key_values, settings.workspace_size if settings else 0
    )
    if too_costly is not None:
        _LOGGER.debug(
            f"[sort.stable validator] {node.name}: {too_costly}; aten.sort.stable will run in "
            "PyTorch."
        )
        return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.sort.stable,
    capability_validator=sort_stable_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_sort_stable(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    node = ctx.current_node
    assert node is not None
    # The validator checked the shapes of the exported program, which the Input shapes of the
    # serialized-engine API can leave.
    for input_name, sizes, lows, highs in ctx.input_shape_ranges:
        if len(sizes) != len(lows):
            raise RuntimeError(
                f"{name} was checked for the exported program, but the Input shape of "
                f"{input_name} has {len(lows)} dims where the program has {len(sizes)}. Keep "
                "the Input shapes in the program's ranges."
            )
        for d, (size, low, high) in enumerate(zip(sizes, lows, highs)):
            # extract_var_range_info gives the range compile() builds the engine for.
            allowed = (
                {"min": size, "max": size}
                if isinstance(size, int)
                else extract_var_range_info(size)
            )
            if low < allowed["min"] or (
                allowed["max"] is not None and high > allowed["max"]
            ):
                raise RuntimeError(
                    f"{name} was checked for the exported program, but the Input shapes give "
                    f"dim {d} of {input_name} the range [{low}, {high}], and the program allows "
                    f"[{allowed['min']}, {allowed['max']}]. Keep the Input shapes in that range."
                )
    # With the Input shapes in range, only a pass that left an old shape in the meta gives the
    # sorted tensor another rank or static size here.
    checked = node.args[0].meta["val"].shape
    if len(checked) != len(args[0].shape) or any(
        isinstance(m, int) and m != e for m, e in zip(checked, args[0].shape)
    ):
        raise RuntimeError(
            f"{name} was checked for the shape {tuple(checked)} in its meta, but the engine "
            f"gives it {tuple(args[0].shape)}. {_SORT_OPT_OUT}"
        )
    # The keys are positions that the TopK layer in this engine returns, so its size is their
    # range, also when a pass left an old size in the meta.
    num_key_values = impl.topk.index_source_size(ctx, args[0], name)
    # When view(b * s, -1) leaves that size dynamic, the recorded one is used, checked by the engine.
    # TensorRT takes an asserted equality as a fact and stops checking it, but not a bound.
    if isinstance(num_key_values, TRTTensor):
        size, num_key_values = num_key_values, node.meta[NUM_SORT_KEY_VALUES]
        fits = impl.elementwise.lt(
            ctx, target, SourceIR.ATEN, f"{name}_range", size, num_key_values + 1
        )
        ctx.net.add_assertion(
            fits, f"{name}: the TopK size is over {num_key_values}. {_SORT_OPT_OUT}"
        )
    if num_key_values is None:
        raise RuntimeError(
            f"The TopK layer that makes the keys of {name} cannot be found, so the range of the "
            f"keys is not known. {_SORT_OPT_OUT}"
        )
    too_costly = _sort_cost(
        node, num_key_values, ctx.compilation_settings.workspace_size
    )
    if too_costly is not None:
        raise RuntimeError(
            f"{name} was checked with its meta, but in the engine {too_costly}. {_SORT_OPT_OUT}"
        )
    values, indices = impl.topk.counting_sort(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        dim=kwargs.get("dim", -1),
        descending=kwargs.get("descending", False),
        num_key_values=num_key_values,
    )
    # int64 keys from topk, argmax or argmin are int32 in TensorRT, which arithmetic on the
    # sorted values could overflow.
    values = cast_trt_tensor(
        ctx,
        values,
        node.args[0].meta["val"].dtype,
        f"{name}_values_dtype",
        target,
        SourceIR.ATEN,
    )
    return values, indices


def _arg_or_kwarg(
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    index: int,
    key: str,
    default: Any = None,
) -> Any:
    """Read an operand that export may have left positional or keyword."""
    if key in kwargs and kwargs[key] is not None:
        return kwargs[key]
    return args_bounds_check(args, index, default)


def histc_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    bins = _arg_or_kwarg(node.args, node.kwargs, 1, "bins", 100)
    lo = _arg_or_kwarg(node.args, node.kwargs, 2, "min", 0)
    hi = _arg_or_kwarg(node.args, node.kwargs, 3, "max", 0)
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in (bins, lo, hi)
    ):
        return False
    # min == max == 0 asks aten to take the bin edges from the data itself.
    return int(bins) > 0 and float(lo) < float(hi)


@dynamo_tensorrt_converter(
    torch.ops.aten.histc.default, capability_validator=histc_validator
)
@enforce_tensor_types({0: (TRTTensor,)})
def aten_ops_histc(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.moe.histc(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        int(_arg_or_kwarg(args, kwargs, 1, "bins", 100)),
        float(_arg_or_kwarg(args, kwargs, 2, "min", 0)),
        float(_arg_or_kwarg(args, kwargs, 3, "max", 0)),
    )


def grouped_mm_kernel_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    reason = grouped_mm_kernel_decline(node, settings)
    if reason:
        _warn_grouped_mm_kernel_unused(node, reason)
    return reason is None


def grouped_mm_kernel_decline(
    node: Node, settings: Optional[CompilationSettings]
) -> Optional[str]:
    """Why the grouped GEMM kernel does not take the op, or None if it does.

    An empty reason means it declines without a warning. Logs no warning, so the
    engine cache key can use it.
    """
    if settings is None or not settings.grouped_mm_kernel:
        return ""
    rejected = _grouped_mm_kernel_rejects(node)
    if rejected is not None:
        return f"it does not take an op where {rejected}"
    return (
        _grouped_mm_kernel_blocked(settings)
        or _grouped_mm_kernel_unavailable()
        or _grouped_mm_kernel_build_failure(node)
    )


def _grouped_mm_kernel_rejects(node: Node) -> Optional[str]:
    """Which condition of the kernel the op fails, or None.

    The kernel takes the (rows, K) x (groups, K, N) form in bfloat16 or float16 with
    int32 offsets. Only the number of rows may be dynamic: K, N and the number of
    groups are compiled into the kernel.
    """
    if _arg_or_kwarg(node.args, node.kwargs, 3, "bias") is not None:
        return "a bias is passed"
    offs = _arg_or_kwarg(node.args, node.kwargs, 2, "offs")
    if not isinstance(offs, Node):
        return "offs is not a tensor"
    mat1, mat2, offs = (arg.meta.get("val") for arg in (*node.args[:2], offs))
    if not all(isinstance(val, torch.Tensor) for val in (mat1, mat2, offs)):
        return "the shapes are unknown"
    if mat1.dtype not in (torch.bfloat16, torch.float16):
        return f"the matrices are {mat1.dtype}, not bfloat16 or float16"
    if mat2.dtype != mat1.dtype:
        return "the 2 matrices have different dtypes"
    if offs.dtype != torch.int32:
        return f"offs is {offs.dtype}, not int32"
    out_dtype = _arg_or_kwarg(node.args, node.kwargs, 4, "out_dtype")
    if out_dtype not in (None, mat1.dtype):
        return "out_dtype differs from the matrices' dtype"
    if mat1.dim() != 2 or mat2.dim() != 3:
        return "the matrices are not 2D and 3D"
    if not all(is_concrete_int(dim) for dim in (mat1.shape[1], *mat2.shape)):
        return "a dimension other than the row count is dynamic"
    # K and N multiples of 8 keep every row 16-byte aligned, as PyTorch's
    # aten._grouped_mm requires of its matrices' strides.
    if mat2.shape[1] % 8 or mat2.shape[2] % 8:
        return "K or N is not a multiple of 8"
    # The launch grid would be empty.
    if mat2.shape[2] == 0:
        return "N is 0"
    return None


def _grouped_mm_kernel_blocked(
    settings: Optional[CompilationSettings],
) -> Optional[str]:
    """Why these settings rule the kernel out, or None.

    Its PTX targets the GPU and the CUDA driver of the machine that builds the engine.
    """
    if settings is None:
        return None
    if settings.hardware_compatible:
        return "hardware_compatible is set, and the kernel runs only on the GPU it is built for"
    if settings.enable_cross_compile_for_windows:
        return "the engine is cross-compiled for Windows"
    return None


def _grouped_mm_kernel_unsupported() -> Optional[str]:
    """Why this machine rules the kernel out, or None.

    Starts neither Triton's driver nor a kernel compile, so the dense converter's
    warning can use it too.
    """
    if not ENABLED_FEATURES.qdp_plugin:
        return "TensorRT plugins (tensorrt.plugin) are not available"
    if not torch.cuda.is_available():
        return "it needs a CUDA GPU"
    # Triton compiles for the current GPU, which is also the one TensorRT builds on.
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        return "it needs a GPU with compute capability 8.0 or newer"
    from torch_tensorrt.kernels import _triton

    try:
        triton = _triton._triton_import()
    except Exception as exc:
        return f"Triton cannot build it ({exc})"
    # The ptxas that Triton 3.5 and 3.6 ship cannot build code for sm_110.
    if capability == (11, 0) and Version(triton.__version__) < Version("3.7"):
        return f"on sm_110 it needs Triton 3.7 or newer; found {triton.__version__}"
    if not _has_cuda_python():
        return "it needs cuda-python, to read the highest PTX version the CUDA driver loads"
    return None


def _has_cuda_python() -> bool:
    # Other packages, such as cuda-tile and cuda-core, also install the cuda namespace.
    for module in ("cuda.bindings", "cuda.cuda"):
        try:
            if importlib.util.find_spec(module) is not None:
                return True
        except (ImportError, ValueError):
            continue
    return False


def _grouped_mm_kernel_unavailable() -> Optional[str]:
    """Why the kernel cannot be built here, or None."""
    reason = _grouped_mm_kernel_unsupported()
    if reason is not None:
        return reason
    from torch_tensorrt.kernels import _triton

    try:
        _triton._triton_import().runtime.driver.active.get_current_target()
    except Exception as exc:
        return f"Triton cannot build it ({exc})"
    if _triton._driver_max_ptx_version() is None:
        return (
            "the CUDA driver did not report the highest PTX version it loads, so "
            "the engine might not load; the debug log has the error"
        )
    return None


def _grouped_mm_kernel_build_failure(node: Node) -> Optional[str]:
    """Why the kernel does not build for this op, or None.

    Compiles it now, while the op can still fall back, rather than during the build.
    """
    from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

    mat1, mat2 = (arg.meta["val"] for arg in node.args[:2])
    pointer = "*bf16" if mat1.dtype == torch.bfloat16 else "*fp16"
    failed: Dict[Tuple[Any, ...], str] = validator_state(
        node, "grouped_mm_kernel_failed", dict
    )
    kernel = (pointer, *(int(dim) for dim in mat2.shape))
    if kernel not in failed:
        try:
            _grouped_mm_kernel._compile(*kernel)
        except Exception as exc:
            failed[kernel] = str(exc)
    return failed.get(kernel)


# Each compile tries a kernel that does not build once and warns once per reason. The
# next compile tries again, in case the failure was temporary, such as a full disk.
def _warn_grouped_mm_kernel_unused(node: Node, reason: str) -> None:
    warned: Set[str] = validator_state(node, "grouped_mm_kernel_warned", set)
    if reason in warned:
        return
    warned.add(reason)
    _LOGGER.warning(
        "grouped_mm_kernel is set, but the grouped GEMM kernel is not used because %s. "
        "aten._grouped_mm follows the dense lowering's rules instead.",
        reason,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._grouped_mm.default,
    capability_validator=grouped_mm_kernel_validator,
    priority=ConverterPriority.HIGH,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types({0: (TRTTensor,), 1: (TRTTensor,)})
def aten_ops_grouped_mm_kernel(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.moe.grouped_mm_kernel(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        _arg_or_kwarg(args, kwargs, 2, "offs"),
    )


def grouped_mm_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    # Per-group bias would need a gather this lowering does not implement.
    if _arg_or_kwarg(node.args, node.kwargs, 3, "bias") is not None:
        return False
    # Without offsets this is a plain bmm, which already has a converter.
    if _arg_or_kwarg(node.args, node.kwargs, 2, "offs") is None:
        return False
    shapes = []
    for arg in node.args[:2]:
        val = arg.meta.get("val")
        if val is None:
            return False
        # int() of a SymInt that is not a constant would pin it to the example size
        # for the whole graph.
        if not all(is_concrete_int(d) for d in val.shape):
            _warn_grouped_mm_left_to_pytorch(
                node,
                "the dense lowering needs static shapes",
                "",
                settings,
            )
            return False
        shapes.append(tuple(int(d) for d in val.shape))
    # Only the (rows, K) x (experts, K, N) form.
    if len(shapes[0]) != 2 or len(shapes[1]) != 3:
        return False
    (rows, k), (experts, _, n) = shapes
    # impl.moe.grouped_mm multiplies every row by every group's weight, so one group wastes nothing.
    if experts == 1:
        return True
    # A slow engine still beats failing a compile that must run fully in TensorRT.
    if settings is not None and settings.require_full_compilation:
        return True
    max_macs = (
        settings.grouped_mm_dense_max_macs
        if settings is not None
        else GROUPED_MM_DENSE_MAX_MACS
    )
    if max_macs is not None and experts * rows * k * n > max_macs:
        _warn_grouped_mm_left_to_pytorch(
            node,
            f"the dense lowering would multiply all {rows} rows (K={k}, N={n}) by all "
            f"{experts} groups, {experts * rows * k * n} multiply-adds, above "
            f"grouped_mm_dense_max_macs={max_macs}",
            " Set grouped_mm_dense_max_macs=None to keep it in TensorRT.",
            settings,
        )
        return False
    return True


def _grouped_mm_kernel_hint(
    node: Node, settings: Optional[CompilationSettings]
) -> bool:
    """Whether grouped_mm_kernel is unset and would likely take this op.

    Skips the checks that start Triton's driver or compile the kernel, so a compile
    without the kernel never pays for them.
    """
    return (
        (settings is None or not settings.grouped_mm_kernel)
        and _grouped_mm_kernel_rejects(node) is None
        and _grouped_mm_kernel_blocked(settings) is None
        and _grouped_mm_kernel_unsupported() is None
    )


# The registry runs a validator more than once per node, so warn once per node in a
# compile.
def _warn_grouped_mm_left_to_pytorch(
    node: Node, reason: str, advice: str, settings: Optional[CompilationSettings]
) -> None:
    warned: Set[str] = validator_state(node, "grouped_mm_left_to_pytorch_warned", set)
    if node.name in warned:
        return
    warned.add(node.name)
    _LOGGER.warning(
        "%s: not converting aten._grouped_mm: %s.%s%s",
        node.name,
        reason,
        advice,
        (
            " grouped_mm_kernel=True would likely run it in TensorRT with the grouped "
            "GEMM kernel, which computes only each row's own group and takes a dynamic "
            "row count."
            if _grouped_mm_kernel_hint(node, settings)
            else ""
        ),
    )


# The validator itself declines a SymInt that is not a constant, so the registry
# need not decline every SymInt for it.
@dynamo_tensorrt_converter(
    torch.ops.aten._grouped_mm.default,
    capability_validator=grouped_mm_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types({0: (TRTTensor,), 1: (TRTTensor,)})
def aten_ops_grouped_mm(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.moe.grouped_mm(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        _arg_or_kwarg(args, kwargs, 2, "offs"),
        _arg_or_kwarg(args, kwargs, 4, "out_dtype"),
    )


@dynamo_tensorrt_converter(torch.ops.aten.trunc.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_trunc(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.trunc(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        output_dtype=node_dtype(ctx.current_node.args[0]),
    )


def _copy_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    output_meta = node.meta.get("val")
    if not isinstance(output_meta, torch.Tensor) or output_meta.dtype != torch.float64:
        return True
    return (
        settings is not None
        and settings.truncate_double
        and _truncatable_float64_copy(node, node.args[1])
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.copy.default,
    capability_validator=_copy_validator,
    supports_dynamic_shapes=True,
)
@enforce_tensor_types(
    {
        1: (TRTTensor,),
    }
)
def aten_ops_copy(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    dest, src = args[0], args[1]
    # copy broadcasts src, so the result always has the shape of dest.
    if tuple(src.shape) != tuple(dest.shape):
        src = impl.slice.expand(
            ctx,
            target,
            SourceIR.ATEN,
            f"{name}_expand",
            src,
            [
                (
                    impl.shape.shape(
                        ctx, target, SourceIR.ATEN, f"{name}_dest_dim{i}", dest, i
                    )
                    if size == DYNAMIC_DIM
                    else size
                )
                for i, size in enumerate(dest.shape)
            ],
        )
    return impl.cast.to_copy(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        src,
        _float64_copy_dtype(ctx, dest.dtype, ctx.current_node.args[1]),
        force_layer=True,
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.remainder.Scalar, supports_dynamic_shapes=True
)
@dynamo_tensorrt_converter(
    torch.ops.aten.remainder.Tensor, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_remainder(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.elementwise.remainder(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        output_dtype=node_dtype(ctx.current_node),
    )


def any_validator(node: Node, settings: Optional[CompilationSettings] = None) -> bool:
    # TensorRT fails to build an any over a dim of size 0.
    input_meta = node_meta(node.args[0])
    return input_meta is None or not _empty_reduced_dims(
        args_bounds_check(node.args, 1, replacement=None), input_meta.shape
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.any.default,
    capability_validator=any_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.any.dim,
    capability_validator=any_validator,
    supports_dynamic_shapes=True,
)
@dynamo_tensorrt_converter(
    torch.ops.aten.any.dims,
    capability_validator=any_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_any(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.reduce.any(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, replacement=None),
        args_bounds_check(args, 2, replacement=False),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._pdist_forward.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_pdist(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.normalization.pdist(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, 2),
    )


@dynamo_tensorrt_converter(torch.ops.aten.flip.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_flip(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.flip(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


def zero_diag_size_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    meta = node.args[0].meta
    meta_data = meta.get("val", meta.get("tensor_meta"))
    if meta_data is not None:
        input_shape = meta_data.shape
    else:
        _LOGGER.warning(
            "Meta information of input is missing. Unable to validate diagonal size, falling back to PyTorch operation."
        )
        return False

    offset = args_bounds_check(node.args, 1, replacement=0)
    dim1 = args_bounds_check(node.args, 2, replacement=0)
    dim2 = args_bounds_check(node.args, 3, replacement=1)
    num_dims = len(input_shape)

    # Adjust dimensions to be positive and canonicalize
    dim1 = get_positive_dim(dim1, num_dims)
    dim2 = get_positive_dim(dim2, num_dims)

    if offset >= 0:
        diag_size = max(min(input_shape[dim1], input_shape[dim2] - offset), 0)
    else:
        diag_size = max(min(input_shape[dim1] + offset, input_shape[dim2]), 0)

    if diag_size == 0:
        _LOGGER.debug(
            "Diagonal size is zero, resulting in an empty tensor which is not supported for this operation."
        )
        return False
    else:
        return True


@dynamo_tensorrt_converter(
    torch.ops.aten.diagonal.default, capability_validator=zero_diag_size_validator
)
def aten_ops_diagonal(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.slice.diagonal(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args_bounds_check(args, 1, replacement=0),
        args_bounds_check(args, 2, replacement=0),
        args_bounds_check(args, 3, replacement=1),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.scalar_tensor.default, supports_dynamic_shapes=True
)
def aten_ops_scalar_tensor(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.scalar_tensor(
        ctx, target, SourceIR.ATEN, name, args[0], dtype=kwargs.get("dtype")
    )


@dynamo_tensorrt_converter(torch.ops.aten.roll.default, supports_dynamic_shapes=True)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
    }
)
def aten_ops_roll(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.permutation.roll(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args_bounds_check(args, 2, []),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.index_select.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        2: (TRTTensor,),
    }
)
def aten_ops_index_select(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.select.index_select(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args[2],
    )


def dropout_inference_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    train_mode = args_bounds_check(node.args, 2, None)
    if train_mode is False:
        return True
    else:  # train_mode is True or None
        _LOGGER.debug(
            "Currently only inference mode is supported for dropout operation."
        )
        return False


@dynamo_tensorrt_converter(
    torch.ops.aten.native_dropout.default,
    capability_validator=dropout_inference_validator,
)
def aten_ops_native_dropout(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.native_dropout(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
        args_bounds_check(args, 2, None),
    )


@dynamo_tensorrt_converter(
    torch.ops.aten._prelu_kernel.default, supports_dynamic_shapes=True
)
@enforce_tensor_types(
    {
        0: (TRTTensor,),
        1: (TRTTensor,),
    }
)
def aten_ops_prelu(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.prelu.prelu(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
        args[1],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.arange.start_step, supports_dynamic_shapes=True
)
def aten_ops_arange_start_step(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.arange.arange(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        start=args[0],
        end=args[1],
        step=args_bounds_check(args, 2, 1),
        dtype=kwargs.get("dtype", None),
    )


@dynamo_tensorrt_converter(torch.ops.aten.full.default, supports_dynamic_shapes=True)
def aten_ops_full(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.full.full(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        shape=args[0],
        fill_value=args[1],
        dtype=kwargs.get("dtype", None),
    )


def nonzero_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject nonzero on TensorRT-RTX, which has no non-zero layer."""
    if not ENABLED_FEATURES.tensorrt_rtx:
        return True

    _LOGGER.debug(
        "nonzero '%s' is not supported on TensorRT-RTX. Falling back to PyTorch.",
        node.name,
    )
    return False


@dynamo_tensorrt_converter(
    torch.ops.aten.nonzero.default,
    capability_validator=nonzero_validator,
    supports_dynamic_shapes=True,
    requires_output_allocator=True,
)
def aten_ops_nonzero(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.unary.nonzero(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        args[0],
    )


@dynamo_tensorrt_converter(
    torch.ops.aten.linear.default,
    capability_validator=gemm_capability_validator,
    supports_dynamic_shapes=True,
)
def aten_ops_linear(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    return impl.linear.linear(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        input=args[0],
        weight=args[1],
        bias=args_bounds_check(args, 2, None),
    )


def attention_capability_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    """Reject fused attention TensorRT cannot serve, so it runs in PyTorch.

    One case is a constant key, see ``_has_constant_key``. The other is TensorRT-RTX
    when Turing (SM 7.5) is a target. A fused attention op carries the same FP32 GEMMs
    ``gemm_capability_validator`` rejects, but inside the converter, so the graph holds
    one node and no ``mm``/``bmm`` for that guard to see. On Turing TRT-RTX this results
    in failure. Only the q/k/v dtypes matter, so FP16 attention keeps running on TensorRT.
    """
    if _has_constant_key(node):
        return False

    if not trt_rtx_targets_turing(settings):
        return True

    unsupported_dtypes = (torch.float32,)

    def is_unsupported(operand: Argument) -> bool:
        val = operand.meta.get("val") if hasattr(operand, "meta") else None
        return bool(getattr(val, "dtype", None) in unsupported_dtypes)

    qkv = node.args[:3]  # query, key, value
    if any(map(is_unsupported, qkv)):
        _LOGGER.debug(
            "Attention '%s' is not supported on TensorRT-RTX for Turing (SM 7.5). "
            "Falling back to PyTorch.",
            node.name,
        )
        return False

    return True


# Ops that only reshape, copy or cast a tensor. TensorRT can fold them away, so tensors reached through them
# from one producer may become one tensor in the network.
_PASS_THROUGH_OPS = {
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._reshape_copy.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.clone.default,
    torch.ops.aten._to_copy.default,
}


def _pass_through_source(arg: Argument) -> Argument:
    while isinstance(arg, Node) and arg.target in _PASS_THROUGH_OPS:
        arg = arg.args[0]
    return arg


def _is_bf16(arg: Argument) -> bool:
    val = arg.meta.get("val") if isinstance(arg, Node) else None
    return bool(getattr(val, "dtype", None) == torch.bfloat16)


def _shares_bf16_query_with_another_attention(node: Node) -> bool:
    if not _is_bf16(node.args[0]):
        return False
    query = _pass_through_source(node.args[0])
    return any(
        other is not node
        and other.target == torch.ops.aten.scaled_dot_product_attention.default
        and _is_bf16(other.args[0])
        and _pass_through_source(other.args[0]) is query
        for other in node.graph.nodes
    )


def _output_quantized_to_fp8(node: Node) -> bool:
    # Imported here: the lowering passes import this module.
    from torch_tensorrt.dynamo.lowering.passes.annotate_fp8_sdpa import (
        _is_fp8_quantize_op,
    )

    users = list(node.users)
    while users:
        user = users.pop()
        if _is_fp8_quantize_op(user):
            return True
        if user.target in _PASS_THROUGH_OPS:
            users.extend(user.users)
    return False


def _inputs_quantized_to_fp8(node: Node) -> bool:
    from torch_tensorrt.dynamo.lowering.passes.annotate_fp8_sdpa import (
        _is_fp8_quantize_op,
    )

    # Directly, as annotate_fp8_sdpa requires for the fused FP8 attention.
    return all(
        isinstance(arg, Node) and _is_fp8_quantize_op(arg) for arg in node.args[:3]
    )


def _has_constant_key(node: Node) -> bool:
    # TensorRT 11.2 to 11.4 give wrong FP16 and BF16 results for an attention layer whose key is a
    # constant: they fold the transpose of the key into the constant, and the fused kernel output is then
    # wrong. Seen on an A100 and an H100, and declined on every version. Refittable engines do not fold
    # the key, but then return NaN for a fully masked row, unlike with an input key, so they are declined
    # too. FP32 attention does not use that kernel and gives the same results as with an input key. A key
    # whose shape or offset comes from an input keeps the layer as before; TensorRT can still fold it when
    # the optimization profile fixes the input sizes the key uses.
    from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
        _aliases_input,
    )

    key = source = node.args[1]
    # Constant folding keeps some views of a constant, such as one that is also a graph output.
    while (
        isinstance(source, Node)
        and (source.target in _PASS_THROUGH_OPS or _aliases_input(source))
        and source.all_input_nodes == [source.args[0]]
    ):
        source = source.args[0]
    dtype = (
        getattr(key.meta.get("val"), "dtype", None) if isinstance(key, Node) else None
    )
    if (
        isinstance(source, Node)
        and source.op == "get_attr"
        and dtype in (torch.float16, torch.bfloat16)
    ):
        _LOGGER.debug(
            "Declining attention %s: its key is a constant, which TensorRT's attention layer gets wrong.",
            node.name,
        )
        return True
    return False


def scaled_dot_product_attention_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if not attention_capability_validator(node, settings):
        return False

    # TensorRT 11.3 and 11.4 crash or fail while building two attention layers that read the same
    # bfloat16 query (float16 builds). Seen on a Jetson AGX Thor and an H100, and declined on every
    # version, because the decomposition is always correct.
    if _shares_bf16_query_with_another_attention(node):
        _LOGGER.debug(
            "Decomposing attention %s: it reads the same bfloat16 query as another attention, which "
            "TensorRT's attention layer cannot build.",
            node.name,
        )
        return False
    # TensorRT 11.4 fails to build an attention layer whose output is quantized to FP8, unless its query,
    # key and value are FP8 too (the fused FP8 attention that annotate_fp8_sdpa sets up). Seen on a Jetson
    # AGX Thor and an H100, and declined on every version for the same reason.
    if _output_quantized_to_fp8(node) and not _inputs_quantized_to_fp8(node):
        _LOGGER.debug(
            "Decomposing attention %s: its output is quantized to FP8, which TensorRT's attention layer "
            "cannot build unless its inputs are FP8 too.",
            node.name,
        )
        return False

    attn_mask = args_bounds_check(node.args, 3, None)
    is_causal = args_bounds_check(node.args, 5, False)
    if is_causal and attn_mask is not None:
        _LOGGER.debug("Explicit attn_mask should not be set when is_causal=True.")
        return False

    enable_gqa = node.kwargs.get("enable_gqa", False)

    query_shape, key_shape, value_shape = None, None, None
    if "val" in node.args[0].meta:
        query_shape = node.args[0].meta["val"].size()
    if "val" in node.args[1].meta:
        key_shape = node.args[1].meta["val"].size()
    if "val" in node.args[2].meta:
        value_shape = node.args[2].meta["val"].size()

    # If shape metadata is unavailable, defer to runtime/converter checks.
    if query_shape is None or key_shape is None or value_shape is None:
        return True

    if len(query_shape) != len(key_shape) or len(query_shape) != len(value_shape):
        _LOGGER.debug(
            "query, key, and value must have the same rank. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    if key_shape != value_shape:
        _LOGGER.debug(
            "key and value have different shapes, which is not supported. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    ndim = len(query_shape)
    num_heads_dim = 1
    seq_len_dim = ndim - 2
    if enable_gqa:
        # IAttentionLayer natively supports GQA: Q and K/V may differ on the
        # head dim (dim 1) as long as Hq is divisible by Hkv.
        # Check batch (dim 0) and head_dim (last dim) match;
        # skip seq_len (dim -2) for decode phase and num_heads (dim 1).
        for i in range(ndim):
            if i in (num_heads_dim, seq_len_dim):
                continue
            if query_shape[i] != key_shape[i]:
                _LOGGER.debug(
                    f"GQA: query and key mismatch on dim {i} when enable_gqa=True."
                )
                return False
        num_q_heads = query_shape[num_heads_dim]
        num_kv_heads = key_shape[num_heads_dim]
        if num_q_heads % num_kv_heads != 0:
            _LOGGER.debug(
                f"GQA: num_q_heads={num_q_heads} is not divisible by num_kv_heads={num_kv_heads} when enable_gqa=True."
            )
            return False
    else:
        # IAttentionLayer supports decode-phase (seq_q != seq_k).
        # Check all dims except the seq_len dim.
        if any(query_shape[i] != key_shape[i] for i in range(ndim) if i != seq_len_dim):
            _LOGGER.debug(
                "query and key have incompatible shapes (batch, num_heads, or head_dim mismatch). Please try setting decompose_attention=True in the compilation settings."
            )
            return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten.scaled_dot_product_attention.default,
    supports_dynamic_shapes=True,
    capability_validator=scaled_dot_product_attention_validator,
)
def aten_ops_scaled_dot_product_attention(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    # scaled_dot_product_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, float? scale=None, bool enable_gqa=False) -> Tensor
    return impl.attention.scaled_dot_product_attention(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        query=args[0],
        key=args[1],
        value=args[2],
        attn_mask=args_bounds_check(args, 3, None),
        dropout_p=args_bounds_check(args, 4, 0.0),
        is_causal=args_bounds_check(args, 5, False),
        scale=kwargs.get("scale", None),
        enable_gqa=kwargs.get("enable_gqa", False),
    )


def scaled_dot_product_flash_attention_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if not attention_capability_validator(node, settings):
        return False

    if args_bounds_check(node.args, 5, False):
        _LOGGER.debug("return_debug_mask is not yet supported.")
        return False

    query_shape, key_shape, value_shape = None, None, None
    if "val" in node.args[0].meta:
        query_shape = node.args[0].meta["val"].size()
    if "val" in node.args[1].meta:
        key_shape = node.args[1].meta["val"].size()
    if "val" in node.args[2].meta:
        value_shape = node.args[2].meta["val"].size()

    # If shape metadata is unavailable, defer to runtime/converter checks.
    if query_shape is None or key_shape is None or value_shape is None:
        return True

    if len(query_shape) != len(key_shape) or len(query_shape) != len(value_shape):
        _LOGGER.debug(
            "query, key, and value must have the same rank. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    if key_shape != value_shape:
        _LOGGER.debug(
            "key and value have different shapes, which is not supported. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    ndim = len(query_shape)
    num_heads_dim = 1
    seq_len_dim = ndim - 2
    num_q_heads = query_shape[num_heads_dim]
    num_kv_heads = key_shape[num_heads_dim]
    is_gqa = num_q_heads != num_kv_heads
    if is_gqa:
        # IAttentionLayer natively supports GQA: Q and K/V may differ on the
        # head dim (dim 1) as long as Hq is divisible by Hkv.
        # Check batch (dim 0) and head_dim (last dim) match;
        # skip seq_len (dim -2) for decode phase and num_heads (dim 1).
        for i in range(ndim):
            if i in (num_heads_dim, seq_len_dim):
                continue
            if query_shape[i] != key_shape[i]:
                _LOGGER.debug(
                    f"GQA: query and key mismatch on dim {i} when enable_gqa=True."
                )
                return False
        if num_q_heads % num_kv_heads != 0:
            _LOGGER.debug(
                f"GQA: num_q_heads={num_q_heads} is not divisible by num_kv_heads={num_kv_heads} when enable_gqa=True."
            )
            return False
    else:
        # IAttentionLayer supports decode-phase (seq_q != seq_k).
        # Check all dims except the seq_len dim.
        if any(query_shape[i] != key_shape[i] for i in range(ndim) if i != seq_len_dim):
            _LOGGER.debug(
                "query and key have incompatible shapes (batch, num_heads, or head_dim mismatch). Please try setting decompose_attention=True in the compilation settings."
            )
            return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    supports_dynamic_shapes=True,
    capability_validator=scaled_dot_product_flash_attention_validator,
)
def aten_ops_scaled_dot_product_flash_attention(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    # _scaled_dot_product_flash_attention(Tensor query, Tensor key, Tensor value, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)
    return impl.attention.scaled_dot_product_flash_attention(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        query=args[0],
        key=args[1],
        value=args[2],
        dropout_p=args_bounds_check(args, 3, 0.0),
        is_causal=args_bounds_check(args, 4, False),
        return_debug_mask=args_bounds_check(args, 5, False),
        scale=kwargs.get("scale", None),
    )


def scaled_dot_product_efficient_attention_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if not attention_capability_validator(node, settings):
        return False

    if args_bounds_check(node.args, 4, False):
        _LOGGER.debug("compute_log_sumexp is not yet supported.")
        return False

    query_shape, key_shape, value_shape = None, None, None
    if "val" in node.args[0].meta:
        query_shape = node.args[0].meta["val"].size()
    if "val" in node.args[1].meta:
        key_shape = node.args[1].meta["val"].size()
    if "val" in node.args[2].meta:
        value_shape = node.args[2].meta["val"].size()

    # If shape metadata is unavailable, defer to runtime/converter checks.
    if query_shape is None or key_shape is None or value_shape is None:
        return True

    if len(query_shape) != len(key_shape) or len(query_shape) != len(value_shape):
        _LOGGER.debug(
            "query, key, and value must have the same rank. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    if key_shape != value_shape:
        _LOGGER.debug(
            "key and value have different shapes, which is not supported. Please try setting decompose_attention=True in the compilation settings."
        )
        return False

    # Note1: GQA (Hq != Hkv) is intentionally not supported here.
    # PyTorch's eager _scaled_dot_product_efficient_attention kernel rejects
    # non-equal head counts at runtime, so no valid reference output exists for comparison.
    # In practice, GQA models on CUDA dispatch to _scaled_dot_product_flash_attention (FP16/BF16)
    # or decompose into matmul+_safe_softmax (FP32) — this op never appears with GQA shapes in
    # a real FX graph.  GQA is handled by the flash attention validator instead.
    #
    # Note2: IAttentionLayer does support decode-phase (seq_q != seq_k), so only the
    # sequence dimension is skipped in the shape check below.
    seq_len_dim = len(query_shape) - 2
    if any(
        query_shape[i] != key_shape[i]
        for i in range(len(query_shape))
        if i != seq_len_dim  # skip the seq_len dim
    ):
        _LOGGER.debug(
            "query and key have incompatible shapes (batch, num_heads, or head_dim mismatch). Please try setting decompose_attention=True in the compilation settings."
        )
        return False
    return True


@dynamo_tensorrt_converter(
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    supports_dynamic_shapes=True,
    capability_validator=scaled_dot_product_efficient_attention_validator,
)
def aten_ops_scaled_dot_product_efficient_attention(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    # _scaled_dot_product_efficient_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, *, float? scale=None) -> (Tensor output, Tensor log_sumexp, Tensor philox_seed, Tensor philox_offset)
    return impl.attention.scaled_dot_product_efficient_attention(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        query=args[0],
        key=args[1],
        value=args[2],
        attn_bias=args_bounds_check(args, 3, None),
        compute_log_sumexp=args_bounds_check(args, 4, False),
        dropout_p=args_bounds_check(args, 5, 0.0),
        is_causal=args_bounds_check(args, 6, False),
        scale=kwargs.get("scale", None),
    )


def scaled_dot_product_cudnn_attention_validator(
    node: Node, settings: Optional[CompilationSettings] = None
) -> bool:
    if args_bounds_check(node.args, 7, False):
        _LOGGER.debug("return_debug_mask is not yet supported.")
        return False

    # Delegating also picks up the Turing (SM 7.5) dtype guard.
    return scaled_dot_product_efficient_attention_validator(node, settings)


@dynamo_tensorrt_converter(
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    supports_dynamic_shapes=True,
    capability_validator=scaled_dot_product_cudnn_attention_validator,
)
def aten_ops_scaled_dot_product_cudnn_attention(
    ctx: ConversionContext,
    target: Target,
    args: Tuple[Argument, ...],
    kwargs: Dict[str, Argument],
    name: str,
) -> Union[TRTTensor, Sequence[TRTTensor]]:
    # _scaled_dot_product_cudnn_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor philox_seed, Tensor philox_offset, Tensor debug_attn_mask)
    return impl.attention.scaled_dot_product_cudnn_attention(
        ctx,
        target,
        SourceIR.ATEN,
        name,
        query=args[0],
        key=args[1],
        value=args[2],
        attn_bias=args_bounds_check(args, 3, None),
        compute_log_sumexp=args_bounds_check(args, 4, False),
        dropout_p=args_bounds_check(args, 5, 0.0),
        is_causal=args_bounds_check(args, 6, False),
        return_debug_mask=args_bounds_check(args, 7, False),
        scale=kwargs.get("scale", None),
    )
