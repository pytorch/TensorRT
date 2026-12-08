# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools
import logging
import operator
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import ConverterRegistry
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    _has_side_effect,
    clean_up_graph_after_modifications,
    tensors_maybe_written_by,
)
from torch_tensorrt.dynamo.partitioning.common import node_in_torch_executed_module

logger = logging.getLogger(__name__)
aten = torch.ops.aten

_MAX_STACKED_CONST_BYTES = 16 * 1024 * 1024
_SCALAR_TO_TENSOR_OP: Dict[Any, Any] = {
    aten.add.Scalar: aten.add.Tensor,
    aten.sub.Scalar: aten.sub.Tensor,
    aten.mul.Scalar: aten.mul.Tensor,
    aten.div.Scalar: aten.div.Tensor,
}
_LIFTABLE_SCALAR_OPS: Set[Any] = {
    aten.add.Tensor,
    aten.sub.Tensor,
    aten.mul.Tensor,
    aten.div.Tensor,
    *_SCALAR_TO_TENSOR_OP,
}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _unique_name(gm: torch.fx.GraphModule, prefix: str) -> str:
    i = 0
    while hasattr(gm, f"{prefix}_{i}"):
        i += 1
    return f"{prefix}_{i}"


def _val_sig(val: Any) -> Optional[Any]:
    if isinstance(val, torch.Tensor):
        if not all(isinstance(s, int) for s in val.shape):
            return None
        return ("T", tuple(int(s) for s in val.shape), val.dtype, str(val.device))
    if val is None:
        return ("None",)
    if isinstance(val, (tuple, list)):
        elems = [_val_sig(v) for v in val]
        return None if None in elems else (type(val).__name__, tuple(elems))
    return ("S", type(val).__name__) if isinstance(val, (int, float, bool)) else None


def _same_tensor(a: Any, b: Any) -> bool:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    sa = _val_sig(a)
    return sa is not None and sa == _val_sig(b)


def _is_excluded(target: Any, excluded: Set[Any]) -> bool:
    return bool(excluded) and (
        target in excluded
        or ConverterRegistry.qualified_name_or_str(target) in excluded
    )


def _make_fake(
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
    fake_mode: Optional[FakeTensorMode],
) -> torch.Tensor:
    with fake_mode if fake_mode is not None else FakeTensorMode():
        return torch.empty(tuple(shape), dtype=dtype, device=device)


def _prepend_dim(
    t: torch.Tensor, dim0: int, fake_mode: Optional[FakeTensorMode]
) -> torch.Tensor:
    return _make_fake(
        (dim0, *tuple(int(d) for d in t.shape)), t.dtype, t.device, fake_mode
    )


def _row_index(
    node: torch.fx.Node, allow_slice: bool = False
) -> Optional[Tuple[torch.fx.Node, int]]:
    """Return ``(src, idx)`` for ``select(src, 0, idx)`` or (if allowed) ``slice(src, 0, idx, idx+1)``."""
    if node.op != "call_function" or node.kwargs or len(node.args) < 3:
        return None
    src, dim, idx = node.args[0], node.args[1], node.args[2]
    if not isinstance(src, torch.fx.Node) or dim != 0 or not _is_int(idx):
        return None
    assert isinstance(idx, int)
    if node.target == aten.select.int:
        return src, idx
    if (
        allow_slice
        and node.target == aten.slice.Tensor
        and len(node.args) >= 4
        and _is_int(node.args[3])
        and node.args[3] == idx + 1
        and (len(node.args) < 5 or node.args[4] == 1)
    ):
        return src, idx
    return None


def _per_step_indexers(gm: torch.fx.GraphModule) -> Set[torch.fx.Node]:
    """Identify ``select(src, 0, k)`` / ``slice(src, 0, k, k+1)`` indexing >=2 rows of the same tensor."""
    by_src: Dict[torch.fx.Node, List[Tuple[int, torch.fx.Node]]] = defaultdict(list)
    for n in gm.graph.nodes:
        hit = _row_index(n, allow_slice=True)
        if hit is not None:
            by_src[hit[0]].append((hit[1], n))
    return {
        node
        for entries in by_src.values()
        if len({idx for idx, _ in entries}) >= 2
        for _, node in entries
    }


def _match_select_range(
    vals: Tuple[torch.fx.Node, ...],
) -> Optional[Tuple[torch.fx.Node, int]]:
    """Return ``(src, start)`` if ``vals[k] == aten.select.int(src, 0, start + k)``."""
    first = _row_index(vals[0])
    if first is None or first[1] < 0:
        return None
    src, start = first
    if any(_row_index(n) != (src, start + k) for k, n in enumerate(vals[1:], 1)):
        return None
    val = src.meta.get("val")
    if (
        not isinstance(val, torch.Tensor)
        or val.ndim < 1
        or not isinstance(val.shape[0], int)
        or start + len(vals) > val.shape[0]
    ):
        return None
    return src, start


def _node_sig(
    node: torch.fx.Node,
    real_params: Set[str],
    excluded_ops: Set[Any],
    excluded_modules: Set[str],
) -> Optional[Tuple[Any, bool]]:
    if (
        node.op != "call_function"
        or isinstance(node.target, torch._ops.HigherOrderOperator)
        or _has_side_effect(node)
        or tensors_maybe_written_by(node)
        or _is_excluded(node.target, excluded_ops)
        or (excluded_modules and node_in_torch_executed_module(node, excluded_modules))
    ):
        return None
    val_sig = _val_sig(node.meta.get("val"))
    if val_sig is None:
        return None
    leaves, spec = pytree.tree_flatten((node.args, node.kwargs))
    liftable = node.target in _LIFTABLE_SCALAR_OPS
    has_param = False
    skels: List[Any] = []
    for i, leaf in enumerate(leaves):
        if isinstance(leaf, torch.fx.Node):
            if leaf.op == "get_attr" and str(leaf.target) in real_params:
                has_param = True
                skels.append(("P", str(leaf.target)))
            else:
                skels.append("N")
        elif (
            liftable
            and i < 2
            and isinstance(leaf, (int, float))
            and not isinstance(leaf, bool)
        ):
            skels.append("S")
        else:
            try:
                hash(leaf)
                skels.append((type(leaf).__name__, leaf))
            except TypeError:
                skels.append((type(leaf).__name__, str(leaf)))
    return (node.target, val_sig, spec, tuple(skels)), has_param


def _find_tandem_repeats(
    sigs: List[Optional[Any]], has_param: List[bool]
) -> List[Tuple[int, int, int]]:
    """Find maximal contiguous tandem repeats ``(start, period, n_iters)`` in ``sigs``."""
    occ: Dict[Any, List[int]] = defaultdict(list)
    for i, s in enumerate(sigs):
        if s is not None:
            occ[s].append(i)

    seen: Set[Tuple[int, int, int]] = set()
    cands: List[Tuple[int, int, int, bool]] = []
    n_total = len(sigs)
    for p, sig in enumerate(sigs):
        if sig is None:
            continue
        positions = occ[sig]
        idx = positions.index(p)
        for q in positions[idx + 1 : idx + 5]:
            period = q - p
            block = sigs[p:q]
            if None in block:
                continue
            n_iters = 1
            while (
                p + (n_iters + 1) * period <= n_total
                and sigs[p + n_iters * period : p + (n_iters + 1) * period] == block
            ):
                n_iters += 1
            if n_iters >= 2 and (p, period, n_iters) not in seen:
                seen.add((p, period, n_iters))
                cands.append((p, period, n_iters, any(has_param[p:q])))

    # Prefer loops that share weights and cover the most ops.
    cands.sort(key=lambda c: (0 if c[3] else 1, -(c[1] * c[2]), c[0]))
    return [(p, period, n_iters) for p, period, n_iters, _ in cands]


def _try_reroll_window(
    gm: torch.fx.GraphModule,
    iters: List[List[torch.fx.Node]],
    real_params: Set[str],
    pos: Dict[torch.fx.Node, int],
    fake_mode: Optional[FakeTensorMode],
    subgraph_supported: Any,
) -> bool:
    n_iters, n_ops = len(iters), len(iters[0])
    owner = {iters[k][j]: (k, j) for k in range(n_iters) for j in range(n_ops)}
    all_body = set(owner)

    carries: List[Tuple[torch.fx.Node, int]] = []
    carry_idx: Dict[Tuple[torch.fx.Node, int], int] = {}
    # Each xs entry: (kind, payload, row_fake); kind in {"direct", "slice", "const", "stack"}
    xs_entries: List[Tuple[str, Any, torch.Tensor]] = []
    xs_idx: Dict[Any, int] = {}
    invariants: List[torch.fx.Node] = []
    inv_idx: Dict[torch.fx.Node, int] = {}
    ext_inputs: Set[torch.fx.Node] = set()
    consumed_frozen: Set[str] = set()
    op_plans: List[Tuple[Any, pytree.TreeSpec, List[Tuple[str, Any]]]] = []

    def _reg_xs(key: Any, kind: str, payload: Any, row_fake: torch.Tensor) -> int:
        if key not in xs_idx:
            xs_idx[key] = len(xs_entries)
            xs_entries.append((kind, payload, row_fake))
        return xs_idx[key]

    for j in range(n_ops):
        nodes_j = [iters[k][j] for k in range(n_iters)]
        flats = [pytree.tree_flatten((n.args, n.kwargs)) for n in nodes_j]
        spec0 = flats[0][1]
        if any(f[1] != spec0 for f in flats[1:]):
            return False
        target = nodes_j[0].target
        bindings: List[Tuple[str, Any]] = []

        for leaf_i in range(len(flats[0][0])):
            vals = tuple(flats[k][0][leaf_i] for k in range(n_iters))

            if not any(isinstance(v, torch.fx.Node) for v in vals):
                if all(type(v) is type(vals[0]) and v == vals[0] for v in vals[1:]):
                    bindings.append(("lit", vals[0]))
                    continue
                if not (
                    target in _LIFTABLE_SCALAR_OPS
                    and leaf_i < 2
                    and all(
                        isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in vals
                    )
                ):
                    return False
                other = (
                    nodes_j[0].args[1 - leaf_i]
                    if len(nodes_j[0].args) > 1 - leaf_i
                    else None
                )
                oval = (
                    other.meta.get("val") if isinstance(other, torch.fx.Node) else None
                )
                if not isinstance(oval, torch.Tensor):
                    return False
                dt = (
                    oval.dtype
                    if (
                        oval.dtype.is_floating_point
                        or not any(isinstance(v, float) for v in vals)
                    )
                    else torch.float32
                )
                with unset_fake_temporarily():
                    t = torch.tensor(list(vals), dtype=dt, device=oval.device)
                rf = _make_fake((), dt, oval.device, fake_mode)
                xi = _reg_xs(("scalar", vals, dt, str(oval.device)), "const", t, rf)
                bindings.append(("xs", xi))
                target = _SCALAR_TO_TENSOR_OP.get(target, target)
                continue

            if not all(isinstance(v, torch.fx.Node) for v in vals):
                return False
            nvals: Tuple[torch.fx.Node, ...] = vals
            owners = [owner.get(v) for v in nvals]

            # Internal edge within iteration k.
            if owners[0] is not None and owners[0][0] == 0:
                p = owners[0][1]
                if p < j and all(owners[k] == (k, p) for k in range(n_iters)):
                    bindings.append(("int", p))
                    continue
                return False

            # Carry edge: iter 0 external, iter k >= 1 from (k - 1, c).
            if owners[0] is None and owners[1] is not None and owners[1][0] == 0:
                c = owners[1][1]
                if not all(
                    owners[k] == (k - 1, c) for k in range(1, n_iters)
                ) or not _same_tensor(
                    nvals[0].meta.get("val"), iters[0][c].meta.get("val")
                ):
                    return False
                key = (nvals[0], c)
                if key not in carry_idx:
                    carry_idx[key] = len(carries)
                    carries.append(key)
                    ext_inputs.add(nvals[0])
                bindings.append(("carry", carry_idx[key]))
                continue

            if any(o is not None for o in owners):
                return False

            # Loop-invariant node (same Node in every iteration).
            if all(v is nvals[0] for v in nvals[1:]):
                if nvals[0] not in inv_idx:
                    inv_idx[nvals[0]] = len(invariants)
                    invariants.append(nvals[0])
                    ext_inputs.add(nvals[0])
                bindings.append(("inv", inv_idx[nvals[0]]))
                continue

            # Per-step varying external tensor (xs).
            v0 = nvals[0].meta.get("val")
            if not isinstance(v0, torch.Tensor) or not all(
                _same_tensor(v0, v.meta.get("val")) for v in nvals[1:]
            ):
                return False
            rf = _make_fake(
                tuple(int(d) for d in v0.shape), v0.dtype, v0.device, fake_mode
            )

            sel_range = _match_select_range(nvals)
            if sel_range is not None:
                src, start = sel_range
                full = start == 0 and int(src.meta["val"].shape[0]) == n_iters
                kind = "direct" if full else "slice"
                payload: Any = src if full else (src, start, start + n_iters)
                ext_inputs.add(src)
                bindings.append(("xs", _reg_xs((kind, payload), kind, payload, rf)))
                continue

            if all(v.op == "get_attr" for v in nvals):
                if any(str(v.target) in real_params for v in nvals):
                    return False
                try:
                    tensors = [
                        functools.reduce(getattr, str(v.target).split("."), gm)
                        for v in nvals
                    ]
                except AttributeError:
                    return False
                if (
                    not all(isinstance(t, torch.Tensor) for t in tensors)
                    or n_iters * tensors[0].nbytes > _MAX_STACKED_CONST_BYTES
                ):
                    return False
                with unset_fake_temporarily():
                    stacked = torch.stack([t.detach() for t in tensors], dim=0)
                consumed_frozen.update(
                    str(v.target)
                    for v in nvals
                    if str(v.target).startswith("_frozen_param")
                )
                xi = _reg_xs(
                    ("const", tuple(str(v.target) for v in nvals)), "const", stacked, rf
                )
                bindings.append(("xs", xi))
                continue

            if any(v.op == "get_attr" for v in nvals):
                return False
            ext_inputs.update(nvals)
            bindings.append(("xs", _reg_xs(("stack", nvals), "stack", nvals, rf)))

        op_plans.append((target, spec0, bindings))

    if not carries or (
        n_ops < 2 and not any(inv.op == "get_attr" for inv in invariants)
    ):
        return False

    # Classify external outputs (final carries vs concatenated per-step ys).
    carry_next = {next_j for _, next_j in carries}
    y_indices: List[int] = []
    y_stacks: Dict[int, List[torch.fx.Node]] = {}
    for j in range(n_ops):
        tup = tuple(iters[k][j] for k in range(n_iters))
        ext = [[u for u in n.users if u not in all_body] for n in tup]
        if not any(ext) or (j in carry_next and not any(ext[:-1])):
            continue
        if not isinstance(tup[0].meta.get("val"), torch.Tensor):
            return False
        yi = len(y_indices)
        y_indices.append(j)
        stacks = [
            u
            for u in ext[0]
            if u.op == "call_function"
            and u.target == aten.stack.default
            and u.args
            and isinstance(u.args[0], (list, tuple))
            and tuple(u.args[0]) == tup
            and (u.args[1] if len(u.args) > 1 else u.kwargs.get("dim", 0)) == 0
        ]
        if stacks:
            y_stacks[yi] = stacks

    # Acyclicity check: no external input may depend on any node inside the loop body.
    if ext_inputs & all_body:
        return False
    max_ext = max((pos[n] for n in ext_inputs), default=-1)
    seen_desc, q = set(all_body), deque(all_body)
    while q:
        for usr in q.popleft().users:
            if usr in ext_inputs:
                return False
            if usr not in seen_desc and pos[usr] <= max_ext:
                seen_desc.add(usr)
                q.append(usr)

    if not xs_entries:
        init0 = carries[0][0].meta.get("val")
        dev = init0.device if isinstance(init0, torch.Tensor) else torch.device("cpu")
        with unset_fake_temporarily():
            dummy = torch.zeros(n_iters, dtype=torch.int32, device=dev)
        xs_entries.append(("const", dummy, _make_fake((), torch.int32, dev, fake_mode)))

    # Build the single-iteration scan body and verify TensorRT support before mutating gm.
    body_graph = torch.fx.Graph()

    def _add_ph(name: str, val: Any) -> torch.fx.Node:
        ph = body_graph.placeholder(name)
        if val is not None:
            ph.meta["val"] = val
        return ph

    c_phs = [_add_ph(f"carry_{i}", n.meta["val"]) for i, (n, _) in enumerate(carries)]
    x_phs = [_add_ph(f"x_{i}", rf) for i, (_, _, rf) in enumerate(xs_entries)]
    i_phs = [
        _add_ph(f"inv_{i}", inv.meta.get("val")) for i, inv in enumerate(invariants)
    ]

    body_nodes: List[torch.fx.Node] = []
    carry_dep: Set[torch.fx.Node] = set(c_phs)
    env = {"int": body_nodes, "carry": c_phs, "xs": x_phs, "inv": i_phs}
    for j, (target, spec, bindings) in enumerate(op_plans):
        new_leaves = [env[kind][ref] if kind in env else ref for kind, ref in bindings]
        bn = body_graph.call_function(target, *pytree.tree_unflatten(new_leaves, spec))
        if "val" in iters[0][j].meta:
            bn.meta["val"] = iters[0][j].meta["val"]
        if any(isinstance(v, torch.fx.Node) and v in carry_dep for v in new_leaves):
            carry_dep.add(bn)
        body_nodes.append(bn)

    # Require a true recurrence: at least one next-carry must depend on a carry input.
    if not any(body_nodes[nj] in carry_dep for _, nj in carries):
        return False

    body_graph.output(
        [body_nodes[nj] for _, nj in carries] + [body_nodes[yj] for yj in y_indices]
    )
    body_graph.lint()
    body_gm = torch.fx.GraphModule({}, body_graph)
    if not subgraph_supported(body_gm):
        return False

    # Hoist any independent external input ancestors positioned after first_body.
    first_body = min(all_body, key=lambda n: pos[n])
    anchor_pos = pos[first_body]
    to_hoist: Set[torch.fx.Node] = set()
    work = [n for n in ext_inputs if pos[n] >= anchor_pos]
    while work:
        cur = work.pop()
        if cur not in to_hoist and pos[cur] >= anchor_pos:
            to_hoist.add(cur)
            work.extend(
                inp
                for inp in cur.all_input_nodes
                if pos[inp] >= anchor_pos and inp not in to_hoist
            )
    for node in sorted(to_hoist, key=lambda n: pos[n]):
        first_body.prepend(node)

    body_name = _unique_name(gm, "_rerolled_scan_body")
    gm.add_submodule(body_name, body_gm)

    def _emit(target: Any, args: Tuple[Any, ...], val: Any) -> torch.fx.Node:
        n = gm.graph.call_function(target, args)
        n.meta["val"] = val
        return n

    with gm.graph.inserting_before(first_body):
        body_attr = gm.graph.get_attr(body_name)
        body_attr.meta["from_node"] = first_body.name
        xs_nodes: List[torch.fx.Node] = []
        for kind, payload, rf in xs_entries:
            xs_fake = _prepend_dim(rf, n_iters, fake_mode)
            if kind == "direct":
                xs_nodes.append(payload)
            elif kind == "slice":
                args = (payload[0], 0, payload[1], payload[2])
                xs_nodes.append(_emit(aten.slice.Tensor, args, xs_fake))
            elif kind == "const":
                bname = _unique_name(gm, "_rerolled_scan_xs")
                gm.register_buffer(bname, payload)
                bn = gm.graph.get_attr(bname)
                bn.meta["val"] = xs_fake
                xs_nodes.append(bn)
            else:
                one_fake = _prepend_dim(rf, 1, fake_mode)
                unsqueezed = [
                    _emit(aten.unsqueeze.default, (p, 0), one_fake) for p in payload
                ]
                xs_nodes.append(_emit(aten.cat.default, (unsqueezed, 0), xs_fake))

        init_nodes = [init_n for init_n, _ in carries]
        out_vals: List[torch.Tensor] = [n.meta["val"] for n in init_nodes] + [
            _prepend_dim(iters[0][yj].meta["val"], n_iters, fake_mode)
            for yj in y_indices
        ]
        scan_node = _emit(
            torch.ops.higher_order.scan,
            (body_attr, init_nodes, xs_nodes, tuple(invariants)),
            tuple(out_vals),
        )
        c_out = {
            nj: _emit(operator.getitem, (scan_node, ci), out_vals[ci])
            for ci, (_, nj) in enumerate(carries)
            if any(u not in all_body for u in iters[-1][nj].users)
        }
        y_out = {
            yj: _emit(
                operator.getitem,
                (scan_node, len(carries) + yi),
                out_vals[len(carries) + yi],
            )
            for yi, yj in enumerate(y_indices)
        }

    for yi, yj in enumerate(y_indices):
        for sn in y_stacks.get(yi, []):
            sn.replace_all_uses_with(y_out[yj])
            gm.graph.erase_node(sn)
    for nj, gi in c_out.items():
        last = iters[-1][nj]
        for usr in list(last.users):
            if usr not in all_body:
                usr.replace_input_with(last, gi)
    for yj, gi in y_out.items():
        for k in range(n_iters):
            nk = iters[k][yj]
            rem = [u for u in nk.users if u not in all_body]
            if rem:
                with gm.graph.inserting_after(gi):
                    sel = _emit(aten.select.int, (gi, 0, k), nk.meta["val"])
                for usr in rem:
                    usr.replace_input_with(nk, sel)

    for node in sorted(all_body, key=lambda n: pos[n], reverse=True):
        gm.graph.erase_node(node)
    gm.graph.eliminate_dead_code(is_impure_node=_has_side_effect)
    for target in consumed_frozen:
        if not any(
            n.op == "get_attr" and str(n.target) == target for n in gm.graph.nodes
        ):
            owner_name, _, attr = target.rpartition(".")
            mod = gm.get_submodule(owner_name) if owner_name else gm
            if hasattr(mod, attr):
                delattr(mod, attr)
    return True


def reroll_loops(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Roll consecutive isomorphic iterations of an unrolled loop back into ``higher_order.scan``."""
    if not settings.reroll_loops:
        return gm
    scan_op = getattr(getattr(torch.ops, "higher_order", None), "scan", None)
    excluded_ops = set(settings.torch_executed_ops)
    if scan_op is None or _is_excluded(scan_op, excluded_ops):
        return gm
    excluded_modules = set(settings.torch_executed_modules)

    from torch_tensorrt.dynamo.conversion.higher_order_ops_converters import (
        _subgraph_is_supported,
    )

    fake_mode = torch._export.utils._detect_fake_mode_from_gm(gm)
    rolled = 0
    while True:
        real_params = {
            name
            for name, _ in gm.named_parameters()
            if not name.startswith(("_frozen_param", "_lifted_tensor_constant"))
        }
        pos = {n: i for i, n in enumerate(gm.graph.nodes)}
        indexers = _per_step_indexers(gm)
        stream = [
            n for n in gm.graph.nodes if n.op == "call_function" and n not in indexers
        ]
        sigs: List[Optional[Any]] = []
        has_param: List[bool] = []
        for n in stream:
            res = _node_sig(n, real_params, excluded_ops, excluded_modules)
            sigs.append(res[0] if res is not None else None)
            has_param.append(res[1] if res is not None else False)

        rewrote = False
        for start, period, n_iters in _find_tandem_repeats(sigs, has_param):
            iters = [
                stream[start + k * period : start + (k + 1) * period]
                for k in range(n_iters)
            ]
            if _try_reroll_window(
                gm, iters, real_params, pos, fake_mode, _subgraph_is_supported
            ):
                rolled += 1
                rewrote = True
                logger.debug(
                    "Rerolled unrolled loop into higher_order.scan "
                    "(iterations=%d, ops_per_iter=%d)",
                    n_iters,
                    period,
                )
                break
        if not rewrote:
            break

    if rolled:
        logger.debug("Rerolled %d unrolled loop(s) into higher_order.scan", rolled)
        gm = clean_up_graph_after_modifications(gm)
    return gm
