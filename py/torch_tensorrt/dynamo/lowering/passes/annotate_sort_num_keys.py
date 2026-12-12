# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import logging
import operator
from typing import Any, Dict, List, Optional, Set

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols,
    statically_known_true,
)
from torch.fx.node import Node
from torch_tensorrt.dynamo._meta_keys import (
    _VALUE_PRESERVING_OPS,
    NUM_SORT_KEY_VALUES,
    key_chain,
)
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import DYNAMO_ATEN_CONVERTERS
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    sort_converter_unavailable,
)

logger = logging.getLogger(__name__)

# The converters of this package for the ops that make, move or sort the keys, registered by the
# import above. The sort converter finds the key range in the TopK layer that they add, through
# the layers that move the keys. A converter that the user registers for one of these ops may add
# other layers, so its sorts run in PyTorch, as before the sort converter existed.
_BUILT_IN_CONVERTERS = {
    target: {c.converter_implementation for c in DYNAMO_ATEN_CONVERTERS.get(target, ())}
    for target in (
        *_VALUE_PRESERVING_OPS,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.sort.stable,
        torch.ops.aten.topk.default,
        torch.ops.aten.argmax.default,
        torch.ops.aten.argmin.default,
    )
}


def _only_built_in_converter(target: Any) -> bool:
    return all(
        c.converter_implementation in _BUILT_IN_CONVERTERS[target]
        for c in DYNAMO_ATEN_CONVERTERS.get(target, ())
    )


# The value of a node that could not run on fake tensors, or that reads one.
_UNKNOWN = object()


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


class _FreshValues(torch.fx.Interpreter):  # type: ignore[misc]
    """Runs the given nodes and the nodes they read on fake tensors, from the placeholders'
    meta and the module attributes as they are now.

    A lowering pass can edit a node, or replace a weight, and leave old shapes in the meta of
    the nodes after it, which the refresh after the passes does not always update. These values
    read no other meta, so they hold for the graph as it is.
    """

    def __init__(
        self, gm: torch.fx.GraphModule, fake_mode: FakeTensorMode, nodes: List[Node]
    ) -> None:
        super().__init__(gm, garbage_collect_values=False)
        self.fake_mode = fake_mode
        self.failures: Dict[Node, Exception] = {}
        self.needed: Set[Node] = set()
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if node not in self.needed:
                self.needed.add(node)
                stack.extend(node.all_input_nodes)

    def run_node(self, n: Node) -> Any:
        if n not in self.needed:
            return None
        if any(self.env[i] is _UNKNOWN for i in n.all_input_nodes):
            return _UNKNOWN
        try:
            if n.op == "placeholder":
                return n.meta["val"]
            if n.op == "get_attr":
                value = self.fetch_attr(n.target)
                if not isinstance(value, torch.Tensor):
                    return value
                # A weight offloaded to the CPU still runs on the device its meta records.
                recorded = n.meta.get("val")
                device = (
                    recorded.device
                    if isinstance(recorded, torch.Tensor)
                    else value.device
                )
                # from_tensor would return the fake tensor made for this weight before a pass
                # resized it in place.
                return torch.empty_strided(
                    value.shape, value.stride(), dtype=value.dtype, device=device
                )
            return super().run_node(n)
        except Exception as e:
            # Some ops cannot run on fake tensors outside of tracing. Only the sorts whose keys
            # depend on this node lose their range.
            self.failures[n] = e
            return _UNKNOWN

    def values(self) -> Dict[Node, Any]:
        # An op whose output size depends on the data makes a new unbacked symbol. This run
        # binds it to no node, so left pending in the graph's ShapeEnv it would fail any later
        # fake tensor update of the graph.
        shape_env = self.fake_mode.shape_env
        ignore_new_symbols = (
            shape_env.ignore_fresh_unbacked_symbols()
            if shape_env is not None
            else contextlib.nullcontext()
        )
        with self.fake_mode, ignore_new_symbols:
            self.run(enable_io_processing=False)
        return dict(self.env)


def _same_shape(fresh: Any, recorded: Any) -> bool:
    # A size that depends on the data gets a new symbol in each run, so it cannot be compared.
    # It still must depend on the data in the meta too: a meta size of 1 would let the
    # validator accept a sort of one row that gets many.
    return (
        isinstance(fresh, torch.Tensor)
        and isinstance(recorded, torch.Tensor)
        and fresh.dim() == recorded.dim()
        and all(
            (free_unbacked_symbols(x) and free_unbacked_symbols(y))
            or statically_known_true(x == y)
            for x, y in zip(fresh.shape, recorded.shape)
        )
    )


def _computed_from(node: Node, sources: Set[Node], order: Dict[Node, int]) -> bool:
    """Whether ``node`` reads one of ``sources``, directly or through other nodes."""
    first = min(order[s] for s in sources)
    stack, seen = [node], set()
    while stack:
        n = stack.pop()
        if n in sources:
            return True
        # Nodes come in graph order, so none before the first source reads one.
        if n not in seen and order[n] > first:
            seen.add(n)
            stack.extend(n.all_input_nodes)
    return False


def annotate_sort_num_keys(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> None:
    """Record on each stable sort how many key values its input can hold, when that is known.

    The sort converter counts keys, so it needs that number. It is found here, once the
    lowering passes are done, from the input of the topk, argmax or argmin that makes the keys,
    computed again on fake tensors (see _FreshValues). Node meta goes with the node into the
    TensorRT subgraph, so the validator and the converter read it from
    ``node.meta[NUM_SORT_KEY_VALUES]``. The validator checks the shape of the sort input in its
    meta, so a sort gets no range when that shape is out of date.
    """
    sorts = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.sort.stable
    ]
    if not sorts:
        return
    # Without the converter no sort needs a range, and computing one runs much of the graph on
    # fake tensors.
    if (
        sort_converter_unavailable() is not None
        or not _only_built_in_converter(torch.ops.aten.sort.stable)
        or torch.ops.aten.sort.stable in settings.torch_executed_ops
        or "torch.ops.aten.sort.stable" in settings.torch_executed_ops
    ):
        for node in sorts:
            node.meta.pop(NUM_SORT_KEY_VALUES, None)
        return
    fake_mode = torch._export.utils._detect_fake_mode_from_gm(gm)
    # Lowering a branch does not refresh the meta of its cond or of the nodes after it, which the
    # partitioners and validators read. So no sort gets a range when the input of its topk,
    # argmax or argmin depends on any cond output, even when a weight fixes the size of the dim.
    after_cond: Set[Node] = set()
    for node in gm.graph.nodes:
        if node.target is torch.ops.higher_order.cond or any(
            n in after_cond for n in node.all_input_nodes
        ):
            after_cond.add(node)
    order = {node: i for i, node in enumerate(gm.graph.nodes)}
    # The converter reads the sorted tensor at args[0]. A pass can pass it by keyword instead.
    chains = {node: key_chain(node.args[0]) if node.args else None for node in sorts}
    key_sources = {chain[-1] for chain in chains.values() if chain is not None}
    sources: Dict[Node, Node] = {}
    reasons: Dict[Node, str] = {}
    for node in sorts:
        chain = chains[node]
        if not node.args:
            reasons[node] = "the sorted tensor is passed by keyword"
        elif chain is None:
            reasons[node] = (
                "they are not positions that a topk, argmax or argmin returns"
            )
        # The getitem only picks the index output of the topk, and adds no layer.
        elif not all(
            _only_built_in_converter(n.target)
            for n in chain
            if n.target is not operator.getitem
        ):
            reasons[node] = (
                "the user registered a converter for an op that makes or moves them"
            )
        # The partitioners keep each sort and these ops in one engine. That engine would wait
        # for itself, or two of them for each other, if one of these ops reads a value, such as
        # a size, computed from the topk, argmax or argmin of any sort outside it.
        elif any(
            _computed_from(i, key_sources, order)
            for n in chain[:-1]
            for i in n.all_input_nodes
            if i not in chain
        ):
            reasons[node] = (
                "an op that moves them reads a value computed from a topk, argmax or argmin"
            )
        elif not isinstance(chain[-1].args[0], Node):
            reasons[node] = "the size of the dim they are positions along is not known"
        elif chain[-1].args[0] in after_cond:
            reasons[node] = "they are positions in a tensor made after a torch.cond"
        elif fake_mode is None:
            reasons[node] = "the graph has no fake tensors to compute shapes with"
        else:
            sources[node] = chain[-1]
    values: Dict[Node, Any] = {}
    failures: Dict[Node, Exception] = {}
    if sources:
        fresh = _FreshValues(
            gm,
            fake_mode,
            [s.args[0] for s in sources.values()] + [n.args[0] for n in sources],
        )
        values = fresh.values()
        failures = fresh.failures
    unknown: List[str] = []
    for node in sorts:
        num_key_values = None
        if node in sources:
            reasons[node] = "the size of the dim they are positions along is not known"
            data = values.get(sources[node].args[0])
            if data is _UNKNOWN or values.get(node.args[0]) is _UNKNOWN:
                reasons[node] = (
                    "an op they are computed from cannot run on fake tensors"
                )
                unknown.append(node.name)
            elif isinstance(data, torch.Tensor):
                num_key_values = _num_index_values(sources[node], data)
                if num_key_values is not None and not _same_shape(
                    values.get(node.args[0]), node.args[0].meta.get("val")
                ):
                    num_key_values = None
                    reasons[node] = (
                        "the shape in the meta of the sorted tensor is out of date"
                    )
        if num_key_values is None:
            # The validator accepts a sort by this key, so one left by an earlier lowering must go.
            node.meta.pop(NUM_SORT_KEY_VALUES, None)
            logger.debug(
                f"No range recorded for the keys of {node.name}: {reasons[node]}"
            )
        else:
            node.meta[NUM_SORT_KEY_VALUES] = num_key_values
            logger.debug(f"Keys of {node.name} lie in [0, {num_key_values})")
    # One warning names the ops to fix. The sorts then run in PyTorch, as they did before they
    # had a converter.
    if unknown:
        failed = "; ".join(f"{n.name}: {e}" for n, e in failures.items())
        logger.warning(
            f"The stable sorts {', '.join(unknown)} run in PyTorch, as ops their keys are "
            f"computed from cannot run on fake tensors. {failed}"
        )
