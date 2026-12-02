# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import logging
from typing import Callable, Optional, Set

import torch

from . import _core
from ._core import LARGE_BROADCAST_META_KEY, _varies_at_runtime

logger = logging.getLogger(__name__)

_MIN_SAVED_BYTES = 1 << 20
_MATMUL_AND_CONVOLUTION_OPS = {
    torch.ops.aten.mm,
    torch.ops.aten.bmm,
    torch.ops.aten.mv,
    torch.ops.aten.dot,
    torch.ops.aten.matmul,
    torch.ops.aten.linear,
    torch.ops.aten.addmm,
    torch.ops.aten.addmv,
    torch.ops.aten.addbmm,
    torch.ops.aten.convolution,
}
# Every attention op keeps query, key and value as its first 3 arguments.
_ATTENTION_OPS = {
    torch.ops.aten.scaled_dot_product_attention,
    torch.ops.aten._scaled_dot_product_efficient_attention,
    torch.ops.aten._scaled_dot_product_flash_attention,
    torch.ops.aten._scaled_dot_product_cudnn_attention,
}
# Ops that only hand the broadcast on, so folding them stores its copies too, and the
# size counts them. A cast or a reshape is not one: it is a reader, and as it has no
# other input that stays in the graph after folding, the broadcast folds.
_PASS_THROUGH_OPS = {
    torch.ops.aten.clone,
    torch.ops.aten.expand,
    torch.ops.aten.permute,
    torch.ops.aten.repeat,
    torch.ops.aten.slice,
    torch.ops.aten.unsqueeze,
}


def _packet(node: torch.fx.Node) -> object:
    return getattr(node.target, "overloadpacket", None)


def _readers(
    node: torch.fx.Node,
) -> tuple[set[torch.fx.Node], set[torch.fx.Node], set[torch.fx.Node]]:
    """The readers of node past the pass-through ops, node with those ops, and the
    ones of those that a reader reads, which folding would store."""
    readers: set[torch.fx.Node] = set()
    passed, pending = {node}, list(node.users)
    while pending:
        reader = pending.pop()
        # One to a size known only at run time, such as a slice to the sequence
        # length, does not fold, so it reads the broadcast.
        if _packet(reader) in _PASS_THROUGH_OPS and _bytes(reader) is not None:
            passed.add(reader)
            pending.extend(reader.users)
        else:
            readers.add(reader)
    stored = {
        inp for reader in readers for inp in reader.all_input_nodes if inp in passed
    }
    return readers, passed, stored


def _bytes(node: torch.fx.Node) -> Optional[int]:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    # A size known only at run time is a SymInt, and the saving cannot be compared.
    size = value.numel() * value.element_size()
    return size if isinstance(size, int) else None


def _bytes_kept_out(
    node: torch.fx.Node,
    varies_at_runtime: Callable[[torch.fx.Node], bool],
    quantization_ops: Set[torch._ops.OpOverload],
) -> int:
    """The bytes that keeping node out of folding saves, or 0 to let it fold.

    Kept is an expand or repeat of a constant that, with the expands, repeats, slices
    and other ops after it that only hand it on, folds to over 1 MiB more than its
    input. Folded, it stores every copy, such as an attention mask built from small
    tables and broadcast over the batch. Kept, the engine stores the input and TensorRT
    makes the copies at run time. A broadcast of a run-time value never folds, so it is
    skipped.

    The broadcast folds when a matmul or a convolution reads it, or attention reads it
    as query, key or value, which run slower on a broadcast. It folds when a
    quantization op reads it, since a kept broadcast of int8 reaches it as int32,
    which TensorRT does not dequantize. It folds when a PT2E quantize or dequantize
    reads it as its scale or zero point, which TensorRT needs as constants. And it
    folds when a reader has no other input that stays in the graph after folding,
    such as a cast, a reshape or a scaling by a number, as that reader would then run
    on every copy at run time.
    """
    if node.op != "call_function" or node.target not in (
        torch.ops.aten.expand.default,
        torch.ops.aten.repeat.default,
    ):
        return 0
    source = node.args[0]
    if not isinstance(source, torch.fx.Node):
        return 0
    readers, passed, stored = _readers(node)
    sizes = [_bytes(stored_node) for stored_node in stored]
    known_sizes = [size for size in sizes if size is not None]
    source_bytes = _bytes(source)
    if source_bytes is None or len(known_sizes) < len(sizes):
        return 0
    saved = sum(known_sizes) - source_bytes
    if saved <= _MIN_SAVED_BYTES or varies_at_runtime(source):
        return 0
    for reader in readers:
        if reader.op == "output":
            continue
        if (
            _packet(reader) in _MATMUL_AND_CONVOLUTION_OPS
            or reader.target in quantization_ops
            or (
                getattr(reader.target, "namespace", None) == "quantized_decomposed"
                and any(arg in passed for arg in reader.args[1:3])
            )
            or (
                _packet(reader) in _ATTENTION_OPS
                and any(arg in passed for arg in reader.args[:3])
            )
            or not any(
                varies_at_runtime(other)
                for other in reader.all_input_nodes
                if other not in passed
            )
        ):
            return 0
    return saved


def mark_large_broadcasts(gm: torch.fx.GraphModule) -> None:
    """Mark the large broadcasts of constants that store_repeated_constants_once keeps."""
    quantization_ops = _core._quantization_ops()
    memo: dict[torch.fx.Node, bool] = {}
    varies_at_runtime = functools.partial(
        _varies_at_runtime, quantization_ops=quantization_ops, memo=memo
    )
    kept, kept_bytes = 0, 0
    for node in gm.graph.nodes:
        node_bytes = _bytes_kept_out(node, varies_at_runtime, quantization_ops)
        if node_bytes:
            node.meta[LARGE_BROADCAST_META_KEY] = True
            # Only the False answers for the node and the nodes that read it change.
            stale = [node]
            while stale:
                current = stale.pop()
                if memo.get(current) is False:
                    del memo[current]
                    stale.extend(current.users)
            kept, kept_bytes = kept + 1, kept_bytes + node_bytes
    if kept:
        logger.debug(
            f"Kept {kept} broadcast(s) of constants out of constant folding, "
            f"which keeps up to {kept_bytes} bytes of copies out of the engine"
        )
    else:
        logger.debug(
            "store_repeated_constants_once is on but found no broadcast to keep in "
            "this graph. It keeps an expand or repeat of a constant that would store "
            "over 1 MiB more. It does not keep one that a matmul, a convolution, a "
            "quantization op, the query, key or value of attention, or a reader whose "
            "other inputs all fold reads. "
            "Under torch.compile, weights and buffers are graph inputs, so "
            "broadcasts of them do not fold anyway."
        )
