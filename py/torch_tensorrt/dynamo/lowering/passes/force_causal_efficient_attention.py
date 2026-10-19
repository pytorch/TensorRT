# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import logging
import math
import operator
from typing import Any, Dict, List, Optional, Set, Tuple

import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import unset_fake_temporarily
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import map_arg
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)

logger = logging.getLogger(__name__)

# Checking a mask computes it at compile time, which takes a few times its size in
# memory, so only masks up to this sequence length are checked.
_MAX_CHECKED_SEQ_LEN = 4096


def force_causal_efficient_attention(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Replace a causal attn_bias of efficient attention with is_causal=True.

    IAttentionLayer then uses its native causal path, which is faster and more
    accurate than a mask. ``settings.attn_bias_is_causal`` picks the biases of square
    attention (seq_q == seq_k) to replace:

    * "proven": a bias proven causal (see _prove_causal).
    * True: also a bias the pass cannot prove, which the caller asserts is causal. A
      bias the pass checks and finds not causal, such as a block-causal mask, is kept.
    * False: none.

    When the lengths are not known to be equal (decode-phase attention, or dynamic lengths that are
    separate symbols): skip the transformation. With unequal lengths, is_causal=True creates a
    lower-triangular mask aligned to position 0, so the query attends only to k[0] instead of all past
    keys, and the pass cannot see how the bias is aligned. The node is left unchanged and passed to
    IAttentionLayer, which supports non-square Q/K natively.
    """
    if not settings.attn_bias_is_causal:
        return gm

    proofs: Dict[Tuple[torch.fx.Node, Any], Optional[bool]] = {}
    checker = _MaskChecker(gm)
    unverified: List[str] = []
    changed = False
    for node in gm.graph.nodes:
        if (
            node.target
            != torch.ops.aten._scaled_dot_product_efficient_attention.default
        ):
            continue

        attn_bias = node.args[3] if len(node.args) > 3 else None
        if attn_bias is None:
            continue

        if isinstance(attn_bias, torch.fx.Node) and any(
            _unsafe_to_evaluate(producer)
            for producer in _cone(attn_bias, stop_at_sizes=False)
        ):
            continue

        query_node, key_node = node.args[0], node.args[1]
        query_meta = query_node.meta.get("val") if hasattr(query_node, "meta") else None
        key_meta = key_node.meta.get("val") if hasattr(key_node, "meta") else None
        # A plain != on symbolic lengths decides by the example sizes and records that as a guard.
        if (
            query_meta is not None
            and key_meta is not None
            and not statically_known_true(query_meta.size(-2) == key_meta.size(-2))
        ):
            logger.debug(
                f"Skipping forcing causal pass for node {node} because seq_q={query_meta.size(-2)} and seq_k={key_meta.size(-2)} are not known to be equal (IAttentionLayer handles it)"
            )
            continue

        seq_len = (
            query_meta.size(-2)
            if query_meta is not None and key_meta is not None
            else None
        )
        key = (attn_bias, seq_len if isinstance(seq_len, int) else None)
        if key not in proofs:
            proof = _prove_causal(gm, attn_bias, seq_len)
            verdict = None
            if (
                proof is None
                and isinstance(attn_bias, torch.fx.Node)
                and seq_len is not None
            ):
                try:
                    with unset_fake_temporarily():
                        verdict = checker.check(attn_bias, seq_len)
                except Exception as e:
                    logger.debug(
                        f"Could not compute the attention mask {attn_bias}: {e}"
                    )
                # A noncausal sample disproves a causal mask. Matching samples do
                # not prove it for every dynamic length, so preserve main's
                # stricter policy for attn_bias_is_causal="proven".
                if verdict is False:
                    proof = False
            proofs[key] = proof
        proof = proofs[key]
        if proof is None and settings.attn_bias_is_causal is True:
            unverified.append(node.name)
        if not (proof or (proof is None and settings.attn_bias_is_causal != "proven")):
            logger.debug(
                f"Keeping attn_bias of node {node} because it is "
                + ("not causal" if proof is False else "not proven causal")
            )
            # The converter refuses compute_log_sumexp, which the replacement below
            # clears. Clear it for a kept bias too when nothing reads log_sumexp. With
            # dropout it stays, and the node stays in PyTorch, which applies dropout.
            if (
                len(node.args) > 4
                and node.args[4]
                and (len(node.args) < 6 or node.args[5] == 0.0)
                and all(
                    user.target is operator.getitem and user.args[1] == 0
                    for user in node.users
                )
            ):
                node.args = node.args[:4] + (False,) + node.args[5:]
                changed = True
            continue

        node.args = (
            node.args[0],
            node.args[1],
            node.args[2],
            None,
            False,
            0.0,
            True,
        )
        changed = True
        logger.debug(f"Node {node} changed to causal mode: {node.args}")

    if unverified:
        logger.warning(
            f"attn_bias_is_causal=True: replaced the attention mask of "
            f"{len(unverified)} attention call(s) ({', '.join(unverified[:3])}) "
            "without proving it causal. For input-dependent or dynamic masks, "
            'compile with attn_bias_is_causal="proven" or attn_bias_is_causal=False.'
        )

    if changed:
        gm = clean_up_graph_after_modifications(gm)

    logger.debug(f"After forcing causal efficient attention pass:\n{gm.graph}")
    return gm


def _prove_causal(
    gm: torch.fx.GraphModule,
    attn_bias: torch.fx.Node,
    seq_len: Any,
) -> Optional[bool]:
    """Whether attn_bias is a causal mask for every input, or None if unknown.

    The value of a bias that depends on no graph input can be computed here once.
    It is causal when it keeps exactly the lower triangle (0) and blocks the rest
    (-inf, or the dtype's lowest value as Hugging Face uses). It is not causal when
    its zeros are anywhere else, or when a position above the diagonal is above
    -1e4. A bias in between, such as a -1e9 fill, is unknown. So is a bias longer
    than _MAX_CHECKED_SEQ_LEN, which would take a lot of memory at compile time, and
    one whose check fails: True replaces these as it always did, and "proven" keeps
    them.
    """
    if not isinstance(seq_len, int) or seq_len > _MAX_CHECKED_SEQ_LEN:
        return None

    producers: Set[torch.fx.Node] = set()
    to_visit = [attn_bias]
    while to_visit:
        current = to_visit.pop()
        if current in producers:
            continue
        if current.op not in ("call_function", "get_attr") or current.is_impure():
            return None
        value = current.meta.get("val")
        if current.target == torch.ops.aten.clone.default and not isinstance(
            value, torch.Tensor
        ):
            return None
        if (
            isinstance(value, torch.Tensor)
            and current.target not in _NON_ALLOCATING_MASK_OPS
            and not statically_known_true(value.numel() <= _MAX_CHECKED_NUMEL)
        ):
            return None
        producers.add(current)
        to_visit.extend(current.all_input_nodes)

    graph = torch.fx.Graph()
    copies: Dict[torch.fx.Node, torch.fx.Node] = {}
    for current in gm.graph.nodes:
        if current in producers:
            copies[current] = graph.node_copy(current, lambda n: copies[n])
    graph.output(copies[attn_bias])
    # torch.compile lowers under a fake mode, where the bias would have no values.
    with unset_fake_temporarily():
        try:
            return _check_causal(torch.fx.GraphModule(gm, graph)(), seq_len)
        except Exception as e:
            logger.warning(f"Could not check attn_bias {attn_bias}: {e}")
            return None


def _check_causal(bias: Any, seq_len: int) -> Optional[bool]:
    """True if bias is causal, False if it is not, None if unknown (see _prove_causal)."""
    if (
        not isinstance(bias, torch.Tensor)
        or isinstance(bias, FakeTensor)
        or not bias.is_floating_point()
    ):
        return None
    try:
        shape = torch.broadcast_shapes(bias.shape, (seq_len, seq_len))
    except RuntimeError:
        return False
    if shape[-2:] != (seq_len, seq_len):
        return False
    # A broadcast dimension repeats one slice, so checking that slice is enough.
    bias = bias[tuple(slice(0, 1) if st == 0 else slice(None) for st in bias.stride())]
    if (
        math.prod(torch.broadcast_shapes(bias.shape, (seq_len, seq_len)))
        > _MAX_CHECKED_NUMEL
    ):
        return None
    keep = torch.ones(seq_len, seq_len, dtype=torch.bool, device=bias.device).tril()
    keep = keep.expand(torch.broadcast_shapes(bias.shape, keep.shape))
    bias = bias.expand(keep.shape)
    if not torch.equal(bias == 0, keep):
        return False
    # Compare in place: indexing the blocked positions out would build an int64 index
    # several times the size of the bias.
    if bool(((bias <= torch.finfo(bias.dtype).min) | keep).all()):
        return True
    # exp(-1e4) is 0 even in float32, so softmax gives such a position no weight in
    # practice, though that is not a proof for every score.
    return None if bool(((bias <= -1e4) | keep).all()) else False


# ... and only if no tensor it is computed from is larger than this.
_MAX_CHECKED_NUMEL = _MAX_CHECKED_SEQ_LEN**2
# An additive bias at or below this masks a position out.
_MASKED_OUT_BIAS = -1e4

_AND_OPS = (
    torch.ops.aten.bitwise_and.Tensor,
    torch.ops.aten.logical_and.default,
)
# Ops between a mask and the attention call that leave its values in place
# (the last two dims remain the query and key positions).
_NON_ALLOCATING_MASK_OPS = (
    torch.ops.aten.expand.default,
    torch.ops.aten.alias.default,
)
_BROADCAST_OPS = (*_NON_ALLOCATING_MASK_OPS, torch.ops.aten.clone.default)


def _unsafe_to_evaluate(node: torch.fx.Node) -> bool:
    if node.op not in ("placeholder", "get_attr") and node.is_impure():
        return True
    tags = getattr(node.target, "tags", ())
    return (
        torch.Tag.nondeterministic_seeded in tags
        or torch.Tag.nondeterministic_bitwise in tags
    )


# Symbolic size -> the value (a sympy Integer) to compute a mask at.
_Sizes = Dict[Any, Any]


class _Unknown(Exception):
    """The mask cannot be computed at compile time."""


def _is_size(node: torch.fx.Node) -> bool:
    """A non-input node whose value is a (symbolic) integer, such as ``sym_size``
    and arithmetic on it: computed from its shape expression, not by running it."""
    val = node.meta.get("val")
    return (
        node.op != "placeholder"
        and isinstance(val, (torch.SymInt, int))
        and not isinstance(val, bool)
    )


def _cone(node: torch.fx.Node, *, stop_at_sizes: bool = True) -> Set[torch.fx.Node]:
    """``node`` and everything it is computed from, with sizes as leaves."""
    seen: Set[torch.fx.Node] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if not stop_at_sizes or not _is_size(n):
            stack.extend(n.all_input_nodes)
    return seen


class _MaskChecker:
    """Computes attention masks at compile time to tell whether they are causal."""

    def __init__(self, gm: torch.fx.GraphModule) -> None:
        self.gm = gm
        # Symbols standing for the values of scalar inputs, not for shapes.
        self.input_symbols: Set[Any] = set()
        for n in gm.graph.nodes:
            val = n.meta.get("val")
            if n.op == "placeholder" and isinstance(val, torch.SymInt):
                self.input_symbols |= val.node.expr.free_symbols

    def reads_inputs(self, node: torch.fx.Node) -> bool:
        """Whether the value of a graph input, and not only shapes, feeds ``node``."""
        for n in _cone(node):
            if n.op == "placeholder":
                return True
            val = n.meta.get("val")
            if (
                _is_size(n)
                and isinstance(val, torch.SymInt)
                and val.node.expr.free_symbols & self.input_symbols
            ):
                return True
        return False

    def evaluate(self, node: torch.fx.Node, sizes: _Sizes) -> Any:
        """Run the part of the graph that computes ``node`` on the CPU, with the
        symbolic sizes set to ``sizes``."""
        cone = _cone(node)
        for n in cone:
            if _unsafe_to_evaluate(n):
                raise _Unknown(f"{n} has side effects or is nondeterministic")
            val = n.meta.get("val")
            if (
                isinstance(val, torch.Tensor)
                and n.target not in _NON_ALLOCATING_MASK_OPS
                and math.prod(_size(s, sizes) for s in val.shape) > _MAX_CHECKED_NUMEL
            ):
                raise _Unknown(f"{n} is too large to compute")
        env: Dict[torch.fx.Node, Any] = {}
        cpu = torch.device("cpu")
        for n in self.gm.graph.nodes:
            if n not in cone:
                continue
            if _is_size(n):
                env[n] = _size(n.meta["val"], sizes)
            elif n.op == "get_attr":
                value = functools.reduce(getattr, n.target.split("."), self.gm)
                env[n] = value.to(cpu) if isinstance(value, torch.Tensor) else value
            elif n.op == "call_function":
                args, kwargs = map_arg((n.args, n.kwargs), lambda a: env[a])
                if (
                    n.target == torch.ops.aten.clone.default
                    and args[0].numel() > _MAX_CHECKED_NUMEL
                ):
                    raise _Unknown(f"{n} is too large to compute")
                if "device" in kwargs:
                    kwargs = {**kwargs, "device": cpu}
                env[n] = n.target(*args, **kwargs)
            else:
                raise _Unknown(f"cannot run {n.op} {n.target}")
        return env[node]

    def check(self, bias: torch.fx.Node, seq_len: Any) -> Optional[bool]:
        """Whether ``bias`` is the causal mask for every sequence length it is
        compiled for: True or False when that can be computed at compile time;
        None when the mask depends on runtime inputs, or on lengths too long to
        compute it at.

        A mask that reads runtime inputs (say, a padding mask) can still be shown
        not to be causal: when it is an AND of boolean masks, and the ones that
        can be computed already mask out a causal position, as a sliding window
        does."""
        core = bias
        while core.op == "call_function" and core.target in _BROADCAST_OPS:
            core = core.args[0]
        if not self.reads_inputs(core):
            return self._check_exact(core, seq_len)
        if core.op == "call_function" and core.target == torch.ops.aten.where.self:
            branches = core.args[1:]
            if any(
                isinstance(b, torch.fx.Node) and self.reads_inputs(b) for b in branches
            ):
                return None
            # where(mask, 0, -inf) is the additive form of a boolean mask.
            allowed_bias, masked_bias = (
                self.evaluate(b, {}) if isinstance(b, torch.fx.Node) else b
                for b in branches
            )
            if not (
                bool(torch.as_tensor(allowed_bias == 0).all())
                and bool(torch.as_tensor(masked_bias <= _MASKED_OUT_BIAS).all())
            ):
                return None
            core = core.args[0]
            while core.op == "call_function" and core.target in _BROADCAST_OPS:
                core = core.args[0]
        terms = _and_terms(core)
        known = [t for t in terms if not self.reads_inputs(t)]
        if not known:
            return None
        for sizes, _ in self._sizes(known, seq_len):
            n = _size(seq_len, sizes)
            values = [self.evaluate(t, sizes) for t in known]
            if not all(
                isinstance(v, torch.Tensor) and v.dtype == torch.bool for v in values
            ):
                return None
            allowed = functools.reduce(torch.logical_and, values)
            if bool((~allowed & _causal(n)).any()):
                return False
        return None

    def _check_exact(self, mask: torch.fx.Node, seq_len: Any) -> Optional[bool]:
        complete = False
        for sizes, exhaustive in self._sizes([mask], seq_len):
            n = _size(seq_len, sizes)
            allowed = _allowed(self.evaluate(mask, sizes))
            if allowed is None or not bool((allowed == _causal(n)).all()):
                return False
            complete = complete or exhaustive
        return True if complete else None

    def _sizes(
        self, nodes: List[torch.fx.Node], seq_len: Any
    ) -> List[Tuple[_Sizes, bool]]:
        """Values for the symbolic sizes to compute masks at: their example
        values, and the sequence length at its upper bound (at most
        ``_MAX_CHECKED_SEQ_LEN``). The flag says whether checking at these sizes
        covers every length the graph is compiled for."""
        symbols: Set[Any] = set()
        shape_env = None
        sizes = [n.meta["val"] for node in nodes for n in _cone(node) if _is_size(n)]
        for size in sizes + [seq_len]:
            if isinstance(size, torch.SymInt):
                symbols |= size.node.expr.free_symbols
                shape_env = size.node.shape_env
        if shape_env is None:
            if seq_len > _MAX_CHECKED_SEQ_LEN:
                raise _Unknown(f"sequence length {seq_len} is too long to check")
            return [({}, True)]
        try:
            values = getattr(shape_env, "backed_var_to_val", None)
            if values is None:
                values = shape_env.var_to_val
            hints = {s: sympy.Integer(values[s]) for s in symbols}
        except KeyError as e:
            raise _Unknown(f"no example value for {e}")
        result = []
        if _size(seq_len, hints) <= _MAX_CHECKED_SEQ_LEN:
            result.append((hints, not symbols))
        expr = seq_len.node.expr if isinstance(seq_len, torch.SymInt) else None
        if expr in symbols:
            upper = shape_env.var_to_range[expr].upper
            longest = (
                min(int(upper), _MAX_CHECKED_SEQ_LEN)
                if upper.is_finite
                else _MAX_CHECKED_SEQ_LEN
            )
            result.append(({**hints, expr: sympy.Integer(longest)}, False))
        if not result:
            raise _Unknown("sequence lengths too long to check")
        return result


def _size(size: Any, sizes: _Sizes) -> int:
    if isinstance(size, int):
        return size
    value = size.node.expr.xreplace(sizes)
    if not value.is_number:
        raise _Unknown(f"no value for {size}")
    return int(value)


def _causal(seq_len: int) -> torch.Tensor:
    return torch.ones(seq_len, seq_len, dtype=torch.bool).tril()


def _allowed(mask: Any) -> Optional[torch.Tensor]:
    """The positions a mask lets through, or None if it also changes their scores
    (an additive bias other than 0 / masked out, such as ALiBi)."""
    if not isinstance(mask, torch.Tensor):
        return None
    if mask.dtype == torch.bool:
        return mask
    if not mask.is_floating_point():
        return None
    allowed = mask > _MASKED_OUT_BIAS
    return None if bool(mask.masked_fill(~allowed, 0).ne(0).any()) else allowed


def _and_terms(node: torch.fx.Node) -> List[torch.fx.Node]:
    if node.op == "call_function" and node.target in _AND_OPS:
        return _and_terms(node.args[0]) + _and_terms(node.args[1])
    return [node]
