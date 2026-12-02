"""Indexed, dropless EP dispatch and weighted combine.

Keep the fixed-size all-to-all contract, but avoid the dense [tokens, experts,
capacity] dispatch/combine matrices and their einsums. This is independent of
which expert GEMM backend consumes the exchanged buffer.
"""

import torch
from torch.nn import functional as F


def dispatch_tokens(x, expert_ids, num_experts, capacity, index_op=None):
    """Return [experts, capacity, hidden] and the inverse token/slot mapping."""
    tokens, hidden = x.shape
    top_k = expert_ids.shape[1]
    if capacity < tokens:
        raise ValueError(
            "indexed routing requires dropless capacity >= tokens per rank"
        )
    # Stable positions match the original wrapper, including highly skewed
    # routing. Top-k selects each expert at most once per token, so capacity
    # >= tokens guarantees that every (expert, position) is unique.
    flat_ids = expert_ids.reshape(-1)
    if index_op is not None:
        if capacity != tokens:
            raise ValueError(
                "CUDA routing currently requires capacity == tokens per rank"
            )
        if num_experts * capacity >= 2**31 or expert_ids.numel() >= 2**31:
            raise ValueError("CUDA routing requires int32 index bounds")
        indices = (
            index_op(expert_ids.to(torch.int32).contiguous())
            .reshape(-1)
            .to(torch.int64)
        )
    else:
        # This checkout's TRT cumsum converter uses an FP32 recurrence. Make that
        # explicit in the source graph and cast the positions back before indexing.
        # Prefix counts are exact for all supported workload sizes.
        if tokens * top_k > 2**24:
            raise ValueError("indexed routing prefix counts exceed exact FP32 integers")
        onehot = F.one_hot(flat_ids, num_experts).to(torch.float32)
        positions = (onehot.cumsum(0) - 1).to(torch.int64)
        positions = positions.gather(1, flat_ids[:, None]).squeeze(1)
        indices = flat_ids * capacity + positions
    values = x[:, None, :].expand(tokens, top_k, hidden).reshape(-1, hidden)
    dispatched = x.new_zeros((num_experts * capacity, hidden)).scatter(
        0, indices[:, None].expand(-1, hidden), values
    )
    return dispatched.reshape(num_experts, capacity, hidden), indices


def combine_tokens(expert_output, indices, weights):
    """Gather only the selected expert outputs, then apply the original scores."""
    tokens, top_k = weights.shape
    hidden = expert_output.shape[-1]
    selected = expert_output.reshape(-1, hidden).index_select(0, indices)
    selected = selected.reshape(tokens, top_k, hidden)
    # Newer Qwen routers return FP32 scores. Preserve that accumulation dtype,
    # as in the dense wrapper, instead of unconditionally rounding to BF16.
    return (
        (selected.to(weights.dtype) * weights[..., None]).sum(1).to(expert_output.dtype)
    )


def install_indexed_routing(wrapper):
    wrapper.routing_backend = "indexed"
    return wrapper
