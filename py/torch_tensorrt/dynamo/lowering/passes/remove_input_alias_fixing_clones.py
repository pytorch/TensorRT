# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging

import torch
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)

logger = logging.getLogger(__name__)


# TODO: Delete this lowering pass once aot_export_joint_simple is patched
def remove_input_alias_fixing_clones(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Remove the auxiliary clone nodes inserted to fix input aliasing

    See: https://github.com/pytorch/pytorch/issues/108079

    ``lowering._buffer_lifting._effective_cache_input`` runs before this
    pass and reproduces the condition below to predict whether a mutated buffer's
    write will reach the converter reading a direct network input. Loosening the
    condition -- or deleting the pass, as the TODO above invites -- invalidates that
    prediction, and an incorrect prediction can break buffer write-back: the write is filed
    copy-back, its value re-attached as a graph output, the engine aliases the buffer
    anyway, and the compiled module raises on every call. Keep the two in step, or
    update the classifier in the same change. ``compile()`` cross-checks the
    prediction against the built engine either way, so the failure surfaces as an
    error rather than as a broken module.
    """
    modified_graph = False

    for node in gm.graph.nodes:
        # If the node is a placeholder and its only user is a clone node
        # it was modified by the input alias-fixing pass, and the change
        # needs to be undone
        if (
            node.op == "placeholder"
            and len(node.users) == 1
            and list(node.users)[0].target == torch.ops.aten.clone.default
            and list(node.users)[0].kwargs.get("memory_format")
            is not torch.contiguous_format
        ):
            modified_graph = True

            # Replace all uses of the clone with the placeholder, delete the clone
            clone_node = list(node.users)[0]
            logger.debug(
                f"Removing node {clone_node} from graph, since it is a clone node which "
                f"is the only user of placeholder {node} and was inserted by the compiler."
            )
            clone_node.replace_all_uses_with(node)
            gm.graph.erase_node(clone_node)

    if modified_graph:
        gm = clean_up_graph_after_modifications(gm)
        logger.debug(f"Removed auxiliary clone nodes for placeholders:\n{gm.graph}")

    return gm
