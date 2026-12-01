# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import operator
from typing import Any, Optional, Set

import torch
from torch.fx.node import Node
from torch_tensorrt.dynamo._meta_keys import NUM_SORT_KEY_VALUES, key_chain
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import DYNAMO_ATEN_CONVERTERS
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    sort_converter_unavailable,
)

logger = logging.getLogger(__name__)


def _only_built_in_converter(target: Any) -> bool:
    """Whether every converter registered for ``target`` comes from this package.

    The sort converter finds the key range in the TopK layer that these converters add, through
    the layers that move the keys. A converter that the user registers for an op that makes or
    moves the keys may add other layers, so those sorts run in PyTorch. A converter that the user
    registers for the sort converts it, as before the sort converter existed.
    """
    return all(
        str(getattr(c.converter_implementation, "__module__", "")).startswith(
            "torch_tensorrt."
        )
        for c in DYNAMO_ATEN_CONVERTERS.get(target, ())
    )


def _num_index_values(source: Node, data: torch.Tensor) -> Optional[int]:
    """The size of the dim of ``data``, the input of topk, argmax or argmin ``source``, along
    which ``source`` returns positions, if it is known."""
    if source.target == torch.ops.aten.topk.default:
        dim = source.args[2] if len(source.args) > 2 else source.kwargs.get("dim", -1)
    else:
        dim = source.args[1] if len(source.args) > 1 else source.kwargs.get("dim")

    # A pass can give the dim as a node, whose value is not known here.
    if dim is not None and not isinstance(dim, int):
        return None
    if dim is None:
        size = data.numel()
    elif data.dim() == 0:
        size = 1
    else:
        size = data.shape[dim % data.dim()]
    return size if isinstance(size, int) else None


def annotate_sort_num_keys(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> None:
    """Record on each stable sort how many key values its input can hold, when that is known.

    The validator and the partitioners convert only a sort with this number. It is found here,
    once the lowering passes are done, from the meta of the input of the topk, argmax or argmin
    that makes the keys, and kept in ``node.meta[NUM_SORT_KEY_VALUES]``, which goes with the node
    into the TensorRT subgraph. The converter takes the size of the TopK layer of the keys in its
    engine instead, as a pass can leave an old size in the meta, or this one if it is dynamic.
    """
    sorts = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.sort.stable
    ]
    if not sorts:
        return
    # A converted sort whose getitems stay in PyTorch would leave its engine with a tuple output.
    kept_in_pytorch = {
        torch.ops.aten.sort.stable,
        "torch.ops.aten.sort.stable",
        operator.getitem,
        "_operator.getitem",
    }
    if (
        sort_converter_unavailable() is not None
        or not _only_built_in_converter(torch.ops.aten.sort.stable)
        or kept_in_pytorch & set(settings.torch_executed_ops)
    ):
        for node in sorts:
            node.meta.pop(NUM_SORT_KEY_VALUES, None)
        return
    # Lowering a branch does not refresh the meta of its cond or of the nodes after it, which the
    # partitioners and validators read. So no sort gets a range when its input depends on any cond
    # output, through its keys or through its length.
    after_cond: Set[Node] = set()
    for node in gm.graph.nodes:
        if node.target is torch.ops.higher_order.cond or any(
            n in after_cond for n in node.all_input_nodes
        ):
            after_cond.add(node)
    for node in sorts:
        num_key_values = None
        # The converter reads the sorted tensor at args[0]. A pass can pass it by keyword instead.
        chain = key_chain(node.args[0]) if node.args else None
        if not node.args:
            reason = "the sorted tensor is passed by keyword"
        elif chain is None:
            reason = "they are not positions that a topk, argmax or argmin returns"
        elif not all(_only_built_in_converter(n.target) for n in chain):
            reason = (
                "the user registered a converter for an op that makes or moves them"
            )
        elif not isinstance(chain[-1].args[0], Node):
            reason = "the size of the dim they are positions along is not known"
        elif node.args[0] in after_cond:
            reason = "the sorted tensor depends on a torch.cond output"
        else:
            reason = "the size of the dim they are positions along is not known"
            data = chain[-1].args[0].meta.get("val")
            if isinstance(data, torch.Tensor):
                num_key_values = _num_index_values(chain[-1], data)
        if num_key_values is None:
            # The validator accepts a sort by this key, so one left by an earlier lowering must go.
            node.meta.pop(NUM_SORT_KEY_VALUES, None)
            logger.debug(f"No range recorded for the keys of {node.name}: {reason}")
        else:
            node.meta[NUM_SORT_KEY_VALUES] = num_key_values
            logger.debug(f"Keys of {node.name} lie in [0, {num_key_values})")
