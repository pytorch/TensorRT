# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from enum import Enum, auto
from functools import wraps
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple, Union

import torch
from torch._decomp import register_decomposition
from torch._export.utils import (
    _collect_all_valid_cia_ops_for_aten_namespace,
    _get_decomp_for_cia,
)
from torch._ops import OpOverload
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import Target, _get_qualified_name
from torch_tensorrt.dynamo._defaults import default_device
from torch_tensorrt.dynamo.conversion.converter_utils import get_positive_dim
from torch_tensorrt.dynamo.utils import to_torch_device

from ._decomposition_groups import (
    ENABLED_TORCH_DECOMPOSITIONS,
    TORCH_TRT_DECOMPOSITIONS,
    _core_aten_decompositions,
    aten,
    torch_disabled_decompositions,
    torch_enabled_decompositions,
)
from .constant_fold_exclusions.attention_mask import (
    exclude_attn_mask_aranges_from_constant_fold,
)
from .constant_fold_exclusions.scatter_add import (
    exclude_scatter_add_positions_from_constant_fold,
)

logger = logging.getLogger(__name__)


def register_torch_trt_decomposition(
    aten_op: OpOverload, registry: Optional[Any] = None
) -> Callable[[Any], Any]:
    """Checks if the decomposition already exists in one of the sets
    Registers the decomposition via the Torch utility

    Alerts the user if the decomposition already exists, before registering
    Throws an AssertionError if the user attempts to register a decomposition
    which is present in the set of explicitly disabled decompositions
    """
    if aten_op in torch_enabled_decompositions:
        logger.warning(
            f"Detected custom decomposition for {aten_op}, which conflicts "
            "with an existing Torch decomposition in torch_enabled_decompositions. "
            "The custom implementation will take precedence."
        )
    elif aten_op in torch_disabled_decompositions:
        logger.info(
            f"Detected custom decomposition for {aten_op}, which is present "
            "in torch_disabled_decompositions."
        )

    # Conflicts with _core_aten_decompositions will only occur if
    # enable_experimental_decompositions is True in get_decompositions
    if aten_op in _core_aten_decompositions:
        logger.debug(
            f"Detected custom decomposition for {aten_op}, which conflicts "
            "with an existing Torch decomposition in core_aten_decompositions. "
            "The custom implementation will take precedence."
        )

    def register(fn: Callable[[Any], Any]) -> Any:
        return register_decomposition(aten_op=aten_op, registry=registry)(fn)

    return register


def replace_inplace_op(aten_op: OpOverload, outplace_op: OpOverload) -> Any:
    """Replace inplace operation with functional equivalent
    Adapted from:
    https://github.com/pytorch/pytorch/blob/3344d79e3f732dadd5c85b99a7aa1a022f187929/torch/_decomp/decompositions.py#L3355-L3361
    """

    @register_torch_trt_decomposition(aten_op, registry=TORCH_TRT_DECOMPOSITIONS)
    def inplace_op(*args, **kwargs):  # type: ignore
        out = outplace_op(*args, **kwargs)
        return args[0].copy_(out)

    return inplace_op


replace_inplace_op(aten.add_, aten.add)
replace_inplace_op(aten.addbmm_, aten.addbmm)
replace_inplace_op(aten.addmm_, aten.addmm)
replace_inplace_op(aten.addmv_, aten.addmv)
replace_inplace_op(aten.baddbmm_, aten.baddbmm)
replace_inplace_op(aten.cumprod_, aten.cumprod)
replace_inplace_op(aten.index_put_, aten.index_put)
replace_inplace_op(aten.index_reduce_, aten.index_reduce)
replace_inplace_op(aten.relu_, aten.relu)
replace_inplace_op(aten.round_, aten.round)
replace_inplace_op(aten.scatter_, aten.scatter)
replace_inplace_op(aten.scatter_add_, aten.scatter_add)
replace_inplace_op(aten.scatter_reduce_, aten.scatter_reduce)


@register_torch_trt_decomposition(aten.rsqrt, registry=TORCH_TRT_DECOMPOSITIONS)
def rsqrt_replacement(*args, **kwargs) -> torch.Tensor:  # type: ignore
    return torch.reciprocal(torch.sqrt(*args, **kwargs))


@register_torch_trt_decomposition(aten._unsafe_view, registry=TORCH_TRT_DECOMPOSITIONS)
def unsafe_view_replacement(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:  # type: ignore
    return torch.reshape(x, *args, **kwargs)


@register_torch_trt_decomposition(
    torch.ops.aten.lift_fresh_copy, registry=TORCH_TRT_DECOMPOSITIONS
)
def lift_fresh_copy_replacement(x: torch.Tensor) -> torch.Tensor:
    return x


@register_torch_trt_decomposition(
    torch.ops.aten.reciprocal.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def reciprocal_replacement(
    input_: torch.Tensor,
) -> torch.Tensor:
    return torch.div(1, input_)


@register_torch_trt_decomposition(
    torch.ops.prims.var.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def var_decomposition(
    input_tensor: torch.Tensor,
    dims: Optional[List[int]],
    correction: int,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if dims is None:
        dims = []

    # If the dimensions are empty, variance is taken over all dimensions
    if isinstance(dims, (tuple, list)) and len(dims) == 0:
        N = input_tensor.numel()
    # Otherwise, the number of samples is the product of the dimensions reduced over
    else:
        N = 1
        for dim_i in dims:
            N *= input_tensor.shape[dim_i]

    # Compute the mean, difference, and correction term as per the formula:
    # https://pytorch.org/docs/stable/generated/torch.var.html

    # Additionally, prims does not support keepdim, and so we only keep dimensions
    # on the first reduction, then remove it for the second
    sample_mean = torch.mean(input_tensor, dims, keepdim=True)
    diff = input_tensor - sample_mean
    squared_diff = diff * diff
    variance_unnormalized = torch.sum(squared_diff, dims, keepdim=False)

    if correction is None:
        correction_term = float(N - 1)
    elif isinstance(correction, int):
        correction_term = float(N - correction)
    elif isinstance(correction, float):
        correction_term = float(N) - correction
    else:
        raise RuntimeError("correction must be int or float")

    if correction_term <= 0:
        raise RuntimeError(f"correction term was non-positive, got: {correction_term}")

    variance = variance_unnormalized / correction_term

    return variance


@register_torch_trt_decomposition(
    torch.ops.aten.empty_permuted.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def empty_permuted_decomposition(*args, **kwargs) -> torch.Tensor:  # type: ignore
    empty_size = args[0]
    empty_permute = args[1]
    perm = [0] * len(empty_size)
    for permute_index, permute_element in enumerate(empty_permute):
        perm[permute_element] = permute_index
    kwargs["device"] = to_torch_device(default_device())
    return torch.empty([empty_size[l] for l in empty_permute], **kwargs).permute(perm)


# NOTE: slice_scatter is intentionally NOT registered as a Torch-TRT decomposition.
# It is handled by the slice_scatter converter, which can emit either
# IKVCacheUpdateLayer (with aliased I/O) for KV-cache update patterns, or fall
# back to a concatenation for a contiguous write whose src is static on the
# written dim, and to a scatter sequence equivalent to this function otherwise.
def slice_scatter_decomposition(
    input_tensor: torch.Tensor,
    src_tensor: torch.Tensor,
    dim: int,
    start: Optional[Union[int, torch.SymInt]] = None,
    end: Optional[Union[int, torch.SymInt]] = None,
    step: Optional[Union[int, torch.SymInt]] = 1,
) -> torch.Tensor:
    dim_size = input_tensor.shape[dim]
    device_input_tensor = input_tensor.device

    if start is None:
        start = 0
    else:
        start = get_positive_dim(start, dim_size)

    if end is None:
        end = dim_size
    else:
        end = get_positive_dim(end, dim_size)

    # step == 0 is not a valid torch case where start, end, dim_size, and step could be symbolic
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and isinstance(step, int)
        and start == 0
        and end == dim_size
        and step == 1
    ):
        return src_tensor

    # Ensure start, end, and step are all integers or SymInts
    assert isinstance(start, (int, torch.SymInt)), "start must be an int or SymInt"
    assert isinstance(end, (int, torch.SymInt)), "end must be an int or SymInt"
    assert isinstance(step, (int, torch.SymInt)), "step must be an int or SymInt"

    indices = torch.arange(
        start, end, step, device=device_input_tensor, dtype=torch.int64
    )
    index_tensor = indices.view(
        [-1 if i == dim else 1 for i in range(input_tensor.dim())]
    )
    index_tensor = index_tensor.expand_as(src_tensor)
    return torch.scatter(input_tensor, dim, index_tensor, src_tensor)


@register_torch_trt_decomposition(
    torch.ops.aten.select_scatter.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def select_scatter_decomposition(
    input_tensor: torch.Tensor,
    src_tensor: torch.Tensor,
    dim: int,
    index: Union[int, torch.SymInt],
) -> torch.Tensor:
    dim_size = input_tensor.shape[dim]
    if isinstance(index, int):
        # As torch does. Only an int index on a static dim can be checked here.
        if isinstance(dim_size, int) and not -dim_size <= index < dim_size:
            raise IndexError(
                f"select_scatter: index {index} is out of range for dim {dim} of size {dim_size}"
            )
        # Left negative, index -1 would give the empty slice -1:0.
        if index < 0:
            index = index + dim_size
    src_tensor = torch.unsqueeze(src_tensor, dim)
    return torch.slice_scatter(input_tensor, src_tensor, dim, index, index + 1, 1)


@register_torch_trt_decomposition(
    torch.ops.aten.empty_strided.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def empty_strided_decomposition(*args, **kwargs) -> torch.Tensor:  # type: ignore
    empty_size = args[0]
    empty_stride = args[1]
    return torch.as_strided(
        torch.empty(empty_size, device=to_torch_device(default_device())),
        empty_size,
        empty_stride,
    )


@register_torch_trt_decomposition(
    torch.ops.aten.silu.default, registry=TORCH_TRT_DECOMPOSITIONS
)
@register_torch_trt_decomposition(
    torch.ops.aten.silu_.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def silu(self: torch.Tensor) -> torch.Tensor:
    return self * torch.sigmoid(self)


@register_torch_trt_decomposition(
    torch.ops.aten.scatter_add.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def scatter_add_decomposition(
    input_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src_tensor: torch.Tensor,
) -> torch.Tensor:
    # Both decompositions below unroll the extent of index along dim, which would
    # specialize a symbolic extent and fail export. Decline, so the op stays for
    # partitioning to fall back to Torch. This holds on every path that applies the
    # table (dynamo.trace, run_decompositions, AOT), and it is per call, so a
    # static scatter_add in the same graph is still decomposed.
    if not isinstance(index.shape[dim], int):
        return NotImplemented
    if _use_integer_scatter_add(input_tensor, dim, index, src_tensor):
        return _scatter_add_integer_decomposition(input_tensor, dim, index, src_tensor)

    scatter_add_tensor = input_tensor
    # PyTorch reads src only where index has values, so loop over index.
    for i in range(0, index.shape[dim]):
        to_scatter_tensor = torch.zeros(input_tensor.shape, dtype=input_tensor.dtype)
        # index and src slice
        src_slice = torch.select(src_tensor, dim, i)
        index_slice = torch.select(index, dim, i)

        # unsqueeze src and index in dim
        src_slice = torch.unsqueeze(src_slice, dim)
        index_slice = torch.unsqueeze(index_slice, dim)

        # moving tensor to default device
        device = input_tensor.device
        scatter_add_tensor = scatter_add_tensor.to(device)
        to_scatter_tensor = to_scatter_tensor.to(device)
        index_slice = index_slice.to(device)
        src_slice = src_slice.to(device)

        scatter_add_tensor = torch.add(
            scatter_add_tensor,
            torch.scatter(to_scatter_tensor, dim, index_slice, src_slice),
        )

    return scatter_add_tensor


# The comparison holds index.numel() * input.shape[dim] elements. Keep it well
# under TensorRT's tensor volume limit and small enough (512 MiB as int64) for
# constant folding or a PyTorch fallback to materialize.
_MAX_INTEGER_SCATTER_ADD_COMPARISONS = 1 << 26


def _use_integer_scatter_add(
    input_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src_tensor: torch.Tensor,
) -> bool:
    # Integer reductions can regroup updates without changing their values.
    if src_tensor.dtype not in (torch.int32, torch.int64):
        return False
    # The comparison adds one axis, and TensorRT tensors have at most 8.
    if index.dim() >= 8:
        return False
    if input_tensor.dim() == 0:
        extent = 1
    elif index.dim() and isinstance(index.shape[dim], int):
        extent = input_tensor.shape[dim]
    else:
        # Otherwise keep the loop, as before. On a dynamic extent the loop would
        # specialize it, which is why scatter_add_decomposition declines such an op.
        return False
    comparisons = index.numel() * extent
    return bool(
        statically_known_true(comparisons <= _MAX_INTEGER_SCATTER_ADD_COMPARISONS)
    )


def _scatter_add_integer_decomposition(
    input_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src_tensor: torch.Tensor,
) -> torch.Tensor:
    # TensorRT scatter overwrites colliding indices, so compare each index with
    # every output position along dim and sum the matching src values.
    if statically_known_true(index.numel() == 0):
        return input_tensor.clone()
    if input_tensor.dim() == 0:
        # PyTorch treats a scalar destination as one element along dim 0.
        return _scatter_add_integer_decomposition(
            input_tensor.reshape(1), 0, index.reshape(-1), src_tensor.reshape(-1)
        ).reshape(())
    dim = get_positive_dim(dim, input_tensor.dim())
    for k, size in enumerate(index.shape):
        if not statically_known_true(src_tensor.shape[k] == size):
            # A slice view would add guards on dynamic sizes, a gather does not.
            src_tensor = src_tensor.index_select(
                k, torch.arange(size, device=src_tensor.device)
            )
    index = index.movedim(dim, -1).unsqueeze(-2)
    src_tensor = src_tensor.movedim(dim, -1).unsqueeze(-2)
    positions = torch.arange(input_tensor.shape[dim], device=index.device)
    exclude_scatter_add_positions_from_constant_fold(positions)
    hits = index == positions.view(-1, 1)
    added = (hits.to(src_tensor.dtype) * src_tensor).sum(-1, dtype=src_tensor.dtype)
    added = added.movedim(-1, dim)
    pad = []
    for k in reversed(range(input_tensor.dim())):
        pad += [0, input_tensor.shape[k] - added.shape[k]]
    if not all(statically_known_true(p == 0) for p in pad):
        added = torch.constant_pad_nd(added, pad, 0)
    return input_tensor + added


# enum class for reduce operation of scatter_reduce
class ReduceOperation(Enum):
    SUM = ("Sum reduce operation", lambda x, y: torch.add(x, y))
    PROD = ("Product reduce operation", lambda x, y: torch.mul(x, y))
    MEAN = ("Mean reduce operation", lambda x, y: torch.add(x, y))
    AMAX = ("Amax reduce operation", lambda x, y: torch.max(x, y))
    AMIN = ("Amin reduce operation", lambda x, y: torch.min(x, y))

    def __new__(cls, description: Any, func: Any) -> Any:
        obj = object.__new__(cls)
        obj._value_ = auto()
        obj.description = description
        obj.func = func
        return obj

    def reduce_operation_with_scatter(
        self,
        operation_lhs: Any,
        initial_tensor: torch.Tensor,
        dim: int,
        index_tensor: torch.Tensor,
        src_tensor: torch.Tensor,
    ) -> Any:
        scatter_tensor = None
        if self == ReduceOperation.SUM or self == ReduceOperation.MEAN:
            scatter_tensor = torch.zeros_like(initial_tensor)
        elif self == ReduceOperation.PROD:
            scatter_tensor = torch.ones_like(initial_tensor)
        elif self == ReduceOperation.AMIN or self == ReduceOperation.AMAX:
            scatter_tensor = initial_tensor
        else:
            # This case would not be encountered from torch itself
            raise ValueError(f"Invalid Operation for Reduce op: {self}")

        operation_rhs = torch.scatter(scatter_tensor, dim, index_tensor, src_tensor)
        device = to_torch_device(scatter_tensor.device)
        operation_lhs = operation_lhs.to(device)
        operation_rhs = operation_rhs.to(device)
        return self.func(operation_lhs, operation_rhs)


@register_torch_trt_decomposition(
    torch.ops.aten.scatter_reduce.two, registry=TORCH_TRT_DECOMPOSITIONS
)
def scatter_reduce_decomposition(
    input_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src_tensor: torch.Tensor,
    reduce: str,
    include_self: bool = True,
) -> torch.Tensor:
    scatter_loop_tensor = input_tensor
    device_input_tensor = input_tensor.device
    # required for mean reduce operation
    scatter_count_tensor = torch.zeros_like(input_tensor)
    src_shape = list(src_tensor.shape)
    src_dim = src_shape[dim]
    if not include_self:
        raise AssertionError("include_self False for scatter reduce not yet supported")
    for i in range(0, src_dim):
        src_slice = torch.select(src_tensor, dim, i)
        index_slice = torch.select(index, dim, i)
        # unsqueeze src and index in dim
        src_slice = torch.unsqueeze(src_slice, dim)
        index_slice = torch.unsqueeze(index_slice, dim)

        # moving tensor to default device
        scatter_loop_tensor = scatter_loop_tensor.to(device_input_tensor)
        index_slice = index_slice.to(device_input_tensor)
        src_slice = src_slice.to(device_input_tensor)
        if reduce == "sum":
            reduceOp = ReduceOperation.SUM
        elif reduce == "prod":
            reduceOp = ReduceOperation.PROD
        elif reduce == "mean":
            reduceOp = ReduceOperation.MEAN
            scatter_count_tensor = reduceOp.reduce_operation_with_scatter(
                scatter_count_tensor,
                input_tensor,
                dim,
                index_slice,
                torch.ones_like(src_slice),
            )
        elif reduce == "amax":
            reduceOp = ReduceOperation.AMAX
        elif reduce == "amin":
            reduceOp = ReduceOperation.AMIN
        scatter_loop_tensor = reduceOp.reduce_operation_with_scatter(
            scatter_loop_tensor, input_tensor, dim, index_slice, src_slice
        )
    if reduce == "mean":
        scatter_loop_tensor = torch.div(
            scatter_loop_tensor,
            torch.add(scatter_count_tensor, torch.ones_like(scatter_count_tensor)),
            rounding_mode="trunc",
        )
    return scatter_loop_tensor


@register_torch_trt_decomposition(aten._log_softmax, registry=TORCH_TRT_DECOMPOSITIONS)
def log_softmax_decomposition(
    x: torch.Tensor,
    dim: int,
    half_to_float: bool,
) -> torch.Tensor:
    return torch.log(
        torch.softmax(x, dim, dtype=torch.float if half_to_float else None)
    )


@register_torch_trt_decomposition(aten.instance_norm, registry=TORCH_TRT_DECOMPOSITIONS)
def instance_norm_decomposition(
    input: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    running_mean: Optional[torch.Tensor],
    running_var: Optional[torch.Tensor],
    use_input_stats: bool,
    momentum: float,
    eps: float,
    cudnn_enabled: bool,
) -> torch.Tensor:
    if use_input_stats:
        return torch.nn.functional.group_norm(input, input.shape[1], weight, bias, eps)
    else:
        return torch.nn.functional.batch_norm(
            input, running_mean, running_var, weight, bias, False, momentum, eps
        )


@register_torch_trt_decomposition(
    torch.ops.aten.full_like, registry=TORCH_TRT_DECOMPOSITIONS
)
def full_like_decomposition(*args: Any, **kwargs: Any) -> torch.Tensor:
    input = args[0]
    shape = args[0].shape
    fill_value = args[1]
    kwargs["dtype"] = kwargs.get("dtype", None) or input.dtype
    kwargs["device"] = kwargs.get("device", None) or input.device
    return torch.full(shape, fill_value, dtype=kwargs["dtype"], device=kwargs["device"])


@register_torch_trt_decomposition(aten.view.default, registry=TORCH_TRT_DECOMPOSITIONS)
def view_decomposition(x: torch.Tensor, size: List[torch.SymInt]) -> torch.Tensor:
    return aten._reshape_copy.default(x, size)


def _scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    *,
    scale: Optional[float],
    enable_gqa: bool,
    use_fp32_acc: bool,
    safe_softmax: bool,
) -> torch.Tensor:
    output_dtype = query.dtype
    promote_intermediates = use_fp32_acc and query.dtype == torch.float16
    if promote_intermediates:
        # FP32 accumulation must span the complete attention calculation. Casting
        # each matmul output back to FP16 separately rounds QK scores and attention
        # probabilities before the following operation
        query = query.float()
        key = key.float()
        value = value.float()

    L, S = query.size(-2), key.size(-2)
    device = query.device

    if is_causal:
        assert attn_mask is None, "attn_mask must be None when is_causal=True"
        # Build the causal mask from positions instead of materializing a dense
        # tensor of ones before applying tril. Dynamic positions reach TensorRT
        # as Fill layers; static positions may be folded during post-lowering.
        row_indices = torch.arange(L, device=device).unsqueeze(-1)
        col_indices = torch.arange(S, device=device).unsqueeze(0)
        temp_mask = row_indices >= col_indices
        zero = torch.full((), 0.0, dtype=query.dtype, device=device)
        negative = torch.full((), float("-inf"), dtype=query.dtype, device=device)
        attn_bias = torch.where(temp_mask.logical_not(), negative, zero)

    if attn_mask is not None:
        # Unconditional: mark_constant_fold_exclusions ignores the tags when the
        # rule is disabled, so the decompositions do not need the setting.
        exclude_attn_mask_aranges_from_constant_fold(attn_mask)
        if attn_mask.dtype == torch.bool:
            # Preserve masked_fill semantics while using scalar choices so TensorRT
            # can recognize the compact additive-attention-mask pattern.
            zero = torch.full((), 0.0, dtype=query.dtype, device=device)
            negative = torch.full((), float("-inf"), dtype=query.dtype, device=device)
            attn_bias = torch.where(attn_mask.logical_not(), negative, zero)
        else:
            attn_bias = torch.zeros((L, S), dtype=query.dtype, device=device)
            attn_bias = attn_mask + attn_bias

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

    attn_weight = torch.matmul(query, key.transpose(-2, -1))

    if scale is None:
        scale = torch.sqrt(torch.scalar_tensor(query.size(-1), dtype=torch.int)).to(
            query.dtype
        )
        attn_weight = attn_weight / scale
    else:
        attn_weight = attn_weight * scale

    if is_causal or attn_mask is not None:
        # We only add attn_bias when we have to, otherwise this will have a negative impact on the performance even it's 0.
        attn_weight = attn_weight + attn_bias

    # amax needs at least one key. With none, the softmax below is empty and the output is zeros, as in PyTorch.
    if (
        attn_mask is not None
        and (safe_softmax or attn_weight.dtype in (torch.float32, torch.float64))
        and not statically_known_true(S == 0)
    ):
        # As PyTorch's _safe_softmax: zeros, not NaN, for a query that the mask hides all keys from. A 16-bit
        # softmax is left alone unless safe_softmax is set, as this would stop TensorRT's fused 16-bit attention,
        # which gives zeros. A 16-bit attention that is not fused, such as one with different key and value head
        # sizes, still gives NaN.
        hidden = attn_weight.amax(-1, keepdim=True) == float("-inf")
        attn_weight = torch.where(hidden, 0.0, torch.softmax(attn_weight, dim=-1))
    else:
        attn_weight = torch.softmax(attn_weight, dim=-1)
    output = torch.matmul(attn_weight, value)
    return output.to(output_dtype) if promote_intermediates else output


@register_torch_trt_decomposition(
    aten.scaled_dot_product_attention, registry=TORCH_TRT_DECOMPOSITIONS
)
def scaled_dot_product_attention_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    use_fp32_acc: bool = False,
) -> torch.Tensor:
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        use_fp32_acc=use_fp32_acc,
        safe_softmax=False,
    )


def scaled_dot_product_attention_safe_softmax_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    use_fp32_acc: bool = False,
) -> torch.Tensor:
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        use_fp32_acc=use_fp32_acc,
        safe_softmax=True,
    )


@register_torch_trt_decomposition(
    aten._scaled_dot_product_flash_attention, registry=TORCH_TRT_DECOMPOSITIONS
)
def scaled_dot_product_flash_attention_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: Optional[float] = None,
    use_fp32_acc: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.SymInt,
    torch.SymInt,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    attn = scaled_dot_product_attention_decomposition(
        query,
        key,
        value,
        None,
        dropout_p,
        is_causal,
        scale=scale,
        use_fp32_acc=use_fp32_acc,
    )
    return attn, None, None, None, 0, 0, None, None, None


@register_torch_trt_decomposition(
    aten._scaled_dot_product_efficient_attention, registry=TORCH_TRT_DECOMPOSITIONS
)
def scaled_dot_product_efficient_attention_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    use_fp32_acc: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    attn = scaled_dot_product_attention_decomposition(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        is_causal,
        scale=scale,
        use_fp32_acc=use_fp32_acc,
    )
    return attn, None, None, None


def scaled_dot_product_efficient_attention_safe_softmax_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    use_fp32_acc: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    attn = scaled_dot_product_attention_safe_softmax_decomposition(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        is_causal,
        scale=scale,
        use_fp32_acc=use_fp32_acc,
    )
    return attn, None, None, None


@register_torch_trt_decomposition(
    aten._scaled_dot_product_cudnn_attention, registry=TORCH_TRT_DECOMPOSITIONS
)
def scaled_dot_product_cudnn_attention_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: Optional[float] = None,
    use_fp32_acc: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.SymInt,
    torch.SymInt,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    attn = scaled_dot_product_attention_decomposition(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        is_causal,
        scale=scale,
        use_fp32_acc=use_fp32_acc,
    )
    return attn, None, None, None, 0, 0, None, None, None


@register_torch_trt_decomposition(
    aten.cudnn_grid_sampler, registry=TORCH_TRT_DECOMPOSITIONS
)
def cudnn_grid_sampler_decomposition(
    x: torch.Tensor, grid: torch.Tensor
) -> torch.Tensor:
    return torch.grid_sampler_2d(x, grid, 0, 0, True)


@register_torch_trt_decomposition(
    aten.unfold.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def unfold_decomposition(
    input: torch.Tensor, dimension: int, size: int, step: int
) -> torch.Tensor:
    # Gather the windows: PyTorch's as_strided decomposition reads the input
    # through its strides, which TensorRT does not keep (e.g. for a slice).
    # The index holds positions along `dimension` (at most its size - 1), so
    # int32 is exact; int64 doubled the folded index and slowed the gather.
    if dimension < 0:
        dimension += input.dim()
    n = (input.shape[dimension] - size) // step + 1
    starts = torch.arange(n, dtype=torch.int32, device=input.device).unsqueeze(1)
    window = torch.arange(size, dtype=torch.int32, device=input.device)
    index = (starts * step + window).flatten()
    windows = input.index_select(dimension, index).unflatten(dimension, (n, size))
    return windows.movedim(dimension + 1, -1)


@register_torch_trt_decomposition(
    aten.masked_scatter, registry=TORCH_TRT_DECOMPOSITIONS
)
def masked_scatter_decomposition(
    input: torch.Tensor,
    mask: torch.Tensor,
    source: torch.Tensor,
) -> torch.Tensor:
    """
    Decomposition of `aten.masked_scatter` for TensorRT.

    Emulates the behavior of `input[mask] = source` using only TensorRT-compatible ops.

    Steps:
      1) Broadcast `input` and `mask` to a common shape.
      2) Flatten all tensors for uniform indexing.
      3) Compute gather indices for `source` by applying cumsum to the boolean mask.
         - Use `masked_fill` to avoid invalid indices in positions where `mask` is False.
      4) Gather values from `source` at valid positions.
      5) Use `torch.where` to insert gathered values into `input` where `mask` is True.
      6) Reshape the result back to the original broadcasted shape.
    """

    # 1) Broadcast input and mask to the same shape
    input_b, mask_b = aten.broadcast_tensors([input, mask])

    # 2) Flatten tensors for element-wise operations
    input_flat = input_b.flatten()
    mask_flat = mask_b.flatten()
    source_flat = source.flatten()

    # 3) Compute gather indices from cumsum of the mask
    # Subtract 1 so that the first True position maps to index 0 in source
    source_idx = mask_flat.cumsum(0) - 1
    # Set gather index to 0 where mask is False (these will be ignored later)
    safe_idx = source_idx.masked_fill(~mask_flat, 0)

    # 4) Gather values from source using computed indices
    gathered = source_flat.gather(0, safe_idx)

    # 5) Replace masked positions in input with gathered values
    replaced = torch.where(mask_flat, gathered, input_flat)

    # 6) Reshape the result to match the original broadcasted shape
    return replaced.view(input_b.shape)


@register_torch_trt_decomposition(aten.masked_select, registry=TORCH_TRT_DECOMPOSITIONS)
def masked_select_decomposition(
    input: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Decomposition of `aten.masked_select` for TensorRT.

    The output size is the number of True values in `mask`, which is only known at run
    time. Boolean indexing gives the same result, and its converter handles the
    data-dependent size with nonzero and the TensorRT output allocator.

    Steps:
      1) Broadcast `input` and `mask` to a common shape.
      2) Flatten both, so that a single 1-D boolean index selects in row-major order.
    """
    # If input and mask have one element each, keep masked_select, so it runs in
    # PyTorch as it did before. Decomposing it fails when the graph is re-traced:
    # nonzero on one element bounds its output size to [0, 1], masked_select leaves
    # its own unbounded, and a size-like unbacked SymInt cannot be narrowed below 2
    # ("tgt_bound=VR[0, 2] not a subset of src_bound=VR[0, 1]"). pytorch/pytorch#205790
    # removes that limit, so this check can go once the torch pin includes it.
    if statically_known_true(input.numel() == 1) and statically_known_true(
        mask.numel() == 1
    ):
        return NotImplemented
    input_b, mask_b = aten.broadcast_tensors([input, mask])
    return aten.index.Tensor(input_b.flatten(), [mask_b.flatten()])


ATTENTION_DECOMPOSITION_OPS = {
    aten.scaled_dot_product_attention.default,
    aten._scaled_dot_product_flash_attention.default,
    aten._scaled_dot_product_efficient_attention.default,
    aten._scaled_dot_product_cudnn_attention.default,
}


def _enable_fp32_accumulation(
    decomposition: Callable[..., Any],
) -> Callable[..., Any]:
    @wraps(decomposition)
    def fp32_accumulation_decomposition(*args: Any, **kwargs: Any) -> Any:
        kwargs["use_fp32_acc"] = True
        return decomposition(*args, **kwargs)

    return fp32_accumulation_decomposition


FP32_ACC_ATTENTION_DECOMPOSITIONS = {
    aten.scaled_dot_product_attention.default: _enable_fp32_accumulation(
        scaled_dot_product_attention_decomposition
    ),
    aten._scaled_dot_product_flash_attention.default: _enable_fp32_accumulation(
        scaled_dot_product_flash_attention_decomposition
    ),
    aten._scaled_dot_product_efficient_attention.default: _enable_fp32_accumulation(
        scaled_dot_product_efficient_attention_decomposition
    ),
    aten._scaled_dot_product_cudnn_attention.default: _enable_fp32_accumulation(
        scaled_dot_product_cudnn_attention_decomposition
    ),
}

# Before SM 8.0 TensorRT's attention layer does not build, so every masked 16-bit attention is decomposed, and the
# decomposition may run in PyTorch. These variants give zeros, as PyTorch's attention does, and not NaN, for a
# 16-bit query that the mask hides all keys from.
SAFE_SOFTMAX_ATTENTION_DECOMPOSITIONS = {
    aten.scaled_dot_product_attention.default: scaled_dot_product_attention_safe_softmax_decomposition,
    aten._scaled_dot_product_efficient_attention.default: scaled_dot_product_efficient_attention_safe_softmax_decomposition,
}


def get_decompositions(
    enable_experimental_decompositions: bool = False,
    decompose_attention: bool = False,
    use_distributed_mode_trace: bool = False,
    use_fp32_acc: bool = False,
    torch_executed_ops: Collection[Target] = (),
) -> Dict[OpOverload, Callable[[Any], Any]]:
    trt_decomps = (
        dict(TORCH_TRT_DECOMPOSITIONS)
        if decompose_attention
        else {
            k: v
            for k, v in TORCH_TRT_DECOMPOSITIONS.items()
            if k not in ATTENTION_DECOMPOSITION_OPS
        }
    )
    if decompose_attention and use_fp32_acc:
        trt_decomps.update(FP32_ACC_ATTENTION_DECOMPOSITIONS)

    # For distributed (DTensor) models, allow aten.linear to decompose to addmm
    # so that DTensor's sharding dispatch can find a strategy.
    discard_decompositions = (
        torch_disabled_decompositions - {aten.linear.default}
        if use_distributed_mode_trace
        else torch_disabled_decompositions
    )

    if enable_experimental_decompositions:
        CORE_ATEN_DECOMPOSITIONS_FILTERED: Dict[OpOverload, Callable[[Any], Any]] = {
            decomp: _core_aten_decompositions[decomp]
            for decomp in _core_aten_decompositions
            if decomp not in discard_decompositions
        }
        decompositions = {**CORE_ATEN_DECOMPOSITIONS_FILTERED, **trt_decomps}
    else:
        # changes made here due to torch2.6 changes https://github.com/pytorch/pytorch/pull/135080
        decomp_table = {}
        for op in _collect_all_valid_cia_ops_for_aten_namespace():
            decomp_table[op] = _get_decomp_for_cia(op)

        DECOMP_TABLE_FILTERED: Dict[OpOverload, Callable[[Any], Any]] = {
            decomp: decomp_table[decomp]
            for decomp in decomp_table
            if decomp not in discard_decompositions
            and decomp not in ATTENTION_DECOMPOSITION_OPS
        }

        decompositions = {
            **ENABLED_TORCH_DECOMPOSITIONS,
            **DECOMP_TABLE_FILTERED,
            **trt_decomps,
        }

    if torch_executed_ops:
        # An operator that must run in PyTorch is not decomposed. Otherwise the ops it
        # decomposes into (aten.masked_select into aten.index.Tensor) could go to TensorRT.
        decompositions = {
            op: decomposition
            for op, decomposition in decompositions.items()
            if op not in torch_executed_ops
            and _get_qualified_name(op) not in torch_executed_ops
        }

    return decompositions
