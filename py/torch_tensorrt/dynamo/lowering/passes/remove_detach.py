# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging

import torch
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes._undecomposed_graph import (
    runs_on_decomposed_graph,
)

logger = logging.getLogger(__name__)


# Decomposition removes detach too, so the pass has nothing left to do there.
@runs_on_decomposed_graph
def remove_detach(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Remove detach ops in the graph"""
    count = 0
    for node in gm.graph.nodes:
        # node.target = "detach" in torch.compile workflow. A placeholder may
        # be named "detach" too, as the input of a region body is.
        if (
            node.op == "call_function" and node.target == torch.ops.aten.detach.default
        ) or (node.op == "call_method" and node.target == "detach"):
            # Detach node has only one input
            node_input = node.all_input_nodes[0]
            node.replace_all_uses_with(node_input)
            gm.graph.erase_node(node)
            count += 1

    logger.debug(f"Removed {count} detach nodes:\n{gm.graph}")

    return gm
