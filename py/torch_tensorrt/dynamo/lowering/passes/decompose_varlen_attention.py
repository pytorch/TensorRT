# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Lower packed, non-causal attention with constant sequence boundaries to SDPA.

The block-diagonal mask keeps each packed sequence independent. This is a dense
lowering, intended for short packed windows: its mask has ``total_q * total_k``
elements. Runtime boundaries, windowed/paged attention and live auxiliary outputs
keep the original PyTorch fallback.
"""

import logging
import operator
from typing import Any, Dict, Optional, cast

import torch
from torch._subclasses.fake_tensor import FakeTensor, unset_fake_temporarily

# Importing the module registers torch_attn::_varlen_attn.
from torch.nn.attention import varlen as _varlen  # noqa: F401
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering._decompositions import (
    scaled_dot_product_attention_decomposition,
)
from torch_tensorrt.dynamo.lowering.passes.decompose_unsupported_attention import (
    _inline_traced_decomp,
    _torch_executed,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)

logger = logging.getLogger(__name__)
_VARLEN_ATTN = torch.ops.torch_attn._varlen_attn.default


def _constant_boundaries(gm: torch.fx.GraphModule, arg: Any) -> Optional[torch.Tensor]:
    if not isinstance(arg, torch.fx.Node) or arg.op != "get_attr":
        return None
    value: Any = gm
    for atom in str(arg.target).split("."):
        value = getattr(value, atom, None)
    if (
        not isinstance(value, torch.Tensor)
        or isinstance(value, FakeTensor)
        or value.is_meta
        or value.dtype != torch.int32
        or value.ndim != 1
        or value.numel() < 2
    ):
        return None
    with unset_fake_temporarily():
        return value.detach().cpu()


def _arguments(node: torch.fx.Node) -> Dict[str, Any]:
    return {
        arg.name: (
            node.args[i]
            if i < len(node.args)
            else node.kwargs.get(arg.name, arg.default_value)
        )
        for i, arg in enumerate(_VARLEN_ATTN._schema.arguments)
    }


def _packed_mask(
    gm: torch.fx.GraphModule, node: torch.fx.Node, args: Dict[str, Any]
) -> Optional[torch.Tensor]:
    # The private op always returns output, LSE and RNG state, even when the
    # public call requests only output. Unused getitems are safe to remove.
    if any(
        user.op != "call_function"
        or user.target != operator.getitem
        or (user.args[1] != 0 and bool(user.users))
        for user in node.users
    ):
        return None
    if (
        args["is_causal"]
        or args["window_size"] not in (None, [-1, -1], (-1, -1))
        or args.get("seqused_k") is not None
        or args.get("block_table") is not None
        or args.get("num_splits") is not None
        or args.get("return_lse", False)
    ):
        return None

    qkv = [getattr(arg, "meta", {}).get("val") for arg in node.args[:3]]
    if len(qkv) != 3 or any(
        not isinstance(val, torch.Tensor)
        or val.ndim != 3
        or not all(isinstance(dim, int) and dim > 0 for dim in val.shape)
        for val in qkv
    ):
        return None
    query, key, value = (cast(torch.Tensor, val) for val in qkv)
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or query.dtype != key.dtype
        or query.dtype != value.dtype
        or key.shape != value.shape
        or query.shape[-1] != key.shape[-1]
        or query.shape[1] % key.shape[1] != 0
        or (not args["enable_gqa"] and query.shape[1] != key.shape[1])
    ):
        return None

    cu_q = _constant_boundaries(gm, args["cu_seq_q"])
    cu_k = _constant_boundaries(gm, args["cu_seq_k"])
    if cu_q is None or cu_k is None or cu_q.shape != cu_k.shape:
        return None
    with unset_fake_temporarily():
        lengths_q, lengths_k = cu_q.diff(), cu_k.diff()
        if (
            cu_q[0].item() != 0
            or cu_k[0].item() != 0
            or cu_q[-1].item() != query.shape[0]
            or cu_k[-1].item() != key.shape[0]
            or (lengths_q < 0).any().item()
            or (lengths_k < 0).any().item()
            or not isinstance(args["max_q"], int)
            or not isinstance(args["max_k"], int)
            or args["max_q"] < lengths_q.max().item()
            or args["max_k"] < lengths_k.max().item()
            # Avoid a fully masked query row in TensorRT's fused attention.
            or ((lengths_q > 0) & (lengths_k == 0)).any().item()
        ):
            return None
        sequence_ids = torch.arange(cu_q.numel() - 1)
        query_ids = torch.repeat_interleave(sequence_ids, lengths_q.to(torch.int64))
        key_ids = torch.repeat_interleave(sequence_ids, lengths_k.to(torch.int64))
        return query_ids[:, None] == key_ids[None, :]


def _rewrite(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    mask: torch.Tensor,
    args: Dict[str, Any],
    settings: CompilationSettings,
) -> None:
    """Insert SDPA explicitly so tracing cannot select a device-specific kernel."""
    meta = {
        key: node.meta[key]
        for key in ("nn_module_stack", "stack_trace", "source_fn_stack")
        if key in node.meta
    }

    def add(
        target: Any, operands: Any, kwargs: Any = None, val: Any = None
    ) -> torch.fx.Node:
        result = gm.graph.call_function(target, operands, kwargs or {})
        result.meta.update(meta)
        result.meta["val"] = (
            val
            if val is not None
            else target(
                *torch.fx.node.map_arg(operands, lambda n: n.meta["val"]),
                **torch.fx.node.map_arg(kwargs or {}, lambda n: n.meta["val"]),
            )
        )
        return result

    mask_name = f"_varlen_mask_{node.name}"
    while hasattr(gm, mask_name):
        mask_name = "_" + mask_name
    query_node = cast(torch.fx.Node, node.args[0])
    query_val = cast(torch.Tensor, query_node.meta["val"])
    # Materialize the constant on the graph's device once. A CPU-to-CUDA
    # _to_copy node would itself force a PyTorch partition.
    with unset_fake_temporarily():
        mask = mask.to(device=query_val.device)
    gm.register_buffer(mask_name, mask)
    with gm.graph.inserting_before(node):
        mask_node = gm.graph.get_attr(mask_name)
        mask_node.meta.update(meta)
        mask_node.meta["val"] = query_val.new_empty(mask.shape, dtype=torch.bool)
        qkv = [
            add(
                torch.ops.aten.unsqueeze.default,
                (add(torch.ops.aten.permute.default, (operand, [1, 0, 2])), 0),
            )
            for operand in node.args[:3]
        ]
        attention = add(
            torch.ops.aten.scaled_dot_product_attention.default,
            (*qkv, mask_node, 0.0, False),
            {"scale": args["scale"], "enable_gqa": args["enable_gqa"]},
            val=qkv[0].meta["val"].new_empty(qkv[0].meta["val"].shape),
        )
        output = add(torch.ops.aten.squeeze.dim, (attention, 0))
        output = add(torch.ops.aten.permute.default, (output, [1, 0, 2]))
        output = add(
            torch.ops.aten.clone.default,
            (output,),
            {"memory_format": torch.contiguous_format},
        )
    for item in list(node.users):
        if item.users:
            item.replace_all_uses_with(output)
        gm.graph.erase_node(item)
    gm.graph.erase_node(node)

    if settings.decompose_attention:
        _inline_traced_decomp(
            gm, attention, scaled_dot_product_attention_decomposition, settings
        )


def decompose_varlen_attention(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Rewrite supported packed attention before the ordinary SDPA lowering."""
    # The mask embeds the boundary values. Refitting those buffers must not
    # leave a previously computed mask in the engine.
    if not settings.immutable_weights:
        return gm
    rewritten = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target != _VARLEN_ATTN:
            continue
        if len(node.args) < 3 or _torch_executed(node, settings):
            continue
        args = _arguments(node)
        mask = _packed_mask(gm, node, args)
        if mask is None:
            continue
        _rewrite(gm, node, mask, args, settings)
        rewritten += 1

    if rewritten:
        logger.debug("Lowered %d packed varlen attention node(s) to SDPA", rewritten)
        return clean_up_graph_after_modifications(gm)
    return gm
