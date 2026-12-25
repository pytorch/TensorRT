# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Any, Optional

import torch
from torch._prims_common import canonicalize_dim
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering._SubgraphBuilder import SubgraphBuilder
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)

logger = logging.getLogger(__name__)


def decompose_dynamic_slice_scatter(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Lower ``aten.slice_scatter`` to ``arange + view + expand + scatter`` when
    any of ``start``/``end``/``step`` is dynamic (an fx.Node holding a SymInt).

    The slice_scatter converter requires Python ``int`` for start/end/step
    (both the KV-cache fast path and the static-indices fallback). When the
    exported graph passes a SymInt (e.g. KV write position derived from the
    current sequence length), this pass rewrites the op into an equivalent
    aten subgraph whose components all have dynamic-shape converters.

    Static cases (start/end/step are all Python ints) are left untouched so
    the converter can still pick the KV fast path or its static fallback.
    """
    target = torch.ops.aten.slice_scatter.default
    changed = False

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target != target:
            continue

        args = node.args
        input_node = args[0]
        src_node = args[1]
        dim = args[2]
        start: Optional[Any] = args[3] if len(args) > 3 else None
        end: Optional[Any] = args[4] if len(args) > 4 else None
        step: Optional[Any] = args[5] if len(args) > 5 else None

        is_dynamic = any(isinstance(x, torch.fx.Node) for x in (start, end, step))
        if not is_dynamic:
            continue

        # The input can be an earlier write, whose new node has no metadata yet. The result has
        # the same shape. With a dynamic size PyTorch keeps the later write: a torch.cond
        # around both would run in TensorRT, which could leave rows unwritten
        # (NVIDIA/TensorRT#5031).
        input_val = input_node.meta.get("val", node.meta.get("val"))
        if input_val is None or (
            "val" not in input_node.meta and not isinstance(input_val.shape[dim], int)
        ):
            logger.debug(
                "decompose_dynamic_slice_scatter: %s has no meta['val']; skipping",
                node,
            )
            continue
        rank = input_val.dim()
        dim = canonicalize_dim(rank, dim)

        if start is None:
            start = 0
        if step is None:
            step = 1

        with gm.graph.inserting_before(node):

            src_val = src_node.meta.get("val")

            def src_size(i: int) -> Any:
                size = src_val.shape[i] if src_val is not None else None
                if isinstance(size, int):
                    return size
                return gm.graph.call_function(
                    torch.ops.aten.sym_size.int, (src_node, i)
                )

            offsets_node = gm.graph.call_function(
                torch.ops.aten.arange.start_step,
                (0, src_size(dim), 1),
                {
                    "dtype": torch.int64,
                    "device": input_val.device,
                },
            )
            scaled_offsets_node = gm.graph.call_function(
                torch.ops.aten.mul.Tensor, (offsets_node, step)
            )
            indices_node = gm.graph.call_function(
                torch.ops.aten.add.Tensor, (scaled_offsets_node, start)
            )

            # PyTorch's scatter takes no negative index. Correct the indices, not the start:
            # TensorRT can refuse a start from .item() after arithmetic on it.
            start_val = start if isinstance(start, int) else start.meta.get("val", -1)
            if not statically_known_true(start_val >= 0):
                with SubgraphBuilder(gm.graph, indices_node) as b:
                    size = input_val.shape[dim]
                    if not isinstance(size, int):
                        size = b(torch.ops.aten.sym_size.int, input_node, dim)
                    rows = b(torch.ops.aten.add.Scalar, indices_node, size)
                    rows = b(torch.ops.aten.maximum.default, rows, scaled_offsets_node)
                    neg = b(torch.ops.aten.lt.Tensor, indices_node, scaled_offsets_node)
                    indices_node = b(torch.ops.aten.where.self, neg, rows, indices_node)

            view_shape = [-1 if i == dim else 1 for i in range(rank)]
            view_node = gm.graph.call_function(
                torch.ops.aten.view.default,
                (indices_node, view_shape),
            )

            expand_size = [src_size(i) for i in range(rank)]
            expand_node = gm.graph.call_function(
                torch.ops.aten.expand.default,
                (view_node, expand_size),
            )

            # slice_scatter writes src in the input's dtype, and scatter requires it.
            if src_val is not None and src_val.dtype != input_val.dtype:
                src_node = gm.graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (src_node,),
                    {"dtype": input_val.dtype},
                )

            scatter_node = gm.graph.call_function(
                torch.ops.aten.scatter.src,
                (input_node, dim, expand_node, src_node),
            )

        node.replace_all_uses_with(scatter_node)
        gm.graph.erase_node(node)
        changed = True
        logger.debug(
            "decompose_dynamic_slice_scatter: rewrote %s to arange+scatter (dim=%s)",
            node,
            dim,
        )

    if changed:
        gm = clean_up_graph_after_modifications(gm)
        logger.debug("After decompose_dynamic_slice_scatter:\n%s", gm.graph)

    return gm
