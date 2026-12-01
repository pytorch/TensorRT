# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# This module imports nothing from the package, so the lowering passes, the converters and the
# partitioners can all import it at the top.

import operator
from typing import List, Optional

import torch
from torch.fx.node import Argument, Node

# The number of key values of a stable sort, in its node.meta. Only the annotate_sort_num_keys
# pass writes it, at the end of post_lowering, when the meta shows that every key lies in [0, N).
# The partitioners keep a sort out of TensorRT when they cannot put it in the engine of the ops
# that make its keys. The sort converter takes N from the TopK layer that makes the keys in the
# engine, as a pass can leave an old size in the meta, or from here if that size is dynamic. The
# engine cache does not hash it: it is the size of a dim of the input of a topk, argmax or argmin
# in the same engine, so the hashed graph, input shapes and weight shapes already fix it.
NUM_SORT_KEY_VALUES = "_torch_tensorrt_num_sort_key_values"

# Ops whose output holds only values of their input.
_VALUE_PRESERVING_OPS = {
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.flatten.using_ints,
    torch.ops.aten.permute.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.select.int,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.t.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.view.default,
    torch.ops.aten._reshape_copy.default,
    torch.ops.aten._unsafe_view.default,
}


def key_chain(node: Argument) -> Optional[List[Node]]:
    """The nodes from ``node`` back to the topk, argmax or argmin whose positions it holds.

    Positions along one dim of a tensor come from the indices that topk, argmax and argmin
    return, and they stay in ``[0, size)`` through ops that only move values or cast them to
    int32 or int64. The last node is the topk, argmax or argmin. None if ``node`` holds
    anything else.
    """
    chain = []
    # Every node is read at args[0], and a pass can pass that input by keyword instead.
    while isinstance(node, Node) and node.args:
        chain.append(node)
        if node.target in _VALUE_PRESERVING_OPS or (
            node.target == torch.ops.aten._to_copy.default
            and node.kwargs.get("dtype") in (torch.int32, torch.int64)
        ):
            node = node.args[0]
        elif node.target in (
            torch.ops.aten.argmax.default,
            torch.ops.aten.argmin.default,
        ):
            return chain
        elif (
            node.target is operator.getitem
            and node.args[1] == 1
            and isinstance(node.args[0], Node)
            and node.args[0].target == torch.ops.aten.topk.default
            and node.args[0].args
        ):
            return chain + [node.args[0]]
        else:
            return None
    return None
