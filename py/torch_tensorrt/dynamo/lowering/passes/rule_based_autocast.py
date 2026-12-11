# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import math
import operator
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch_tensorrt._enums import dtype
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes._undecomposed_graph import (
    needs_undecomposed_graph,
)

from .inline_autocast_regions import clear_ran_again
from .nodeclassifier import ConstantRangeRule, NodeClassifier, NodeNameSetRule
from .pass_utils import (
    _has_no_floating_point_tensors,
    _has_only_integer_outputs,
    _is_given_a_dtype,
    _wait_tensor_op,
    clean_up_graph_after_modifications,
    set_schema_argument,
    tensors_maybe_written_by,
    tensors_written_by,
    writes_a_list,
)

logger = logging.getLogger(__name__)

# Ops such as index, embedding, gather and embedding_bag need these arguments as integers.
_INDEX_ARGUMENTS = ("index", "indices", "offsets")

# Arguments where a scalar is added to a tensor or bounds it, as an epsilon is.
# The eps of layer_norm and batch_norm is a float attribute, not a constant.
_EPSILON_ARGUMENTS: dict[Any, tuple[str, ...]] = {
    torch.ops.aten.add.Tensor: ("other",),
    torch.ops.aten.add.Scalar: ("other",),
    torch.ops.aten.sub.Tensor: ("other",),
    torch.ops.aten.sub.Scalar: ("other",),
    torch.ops.aten.rsub.Tensor: ("other",),
    torch.ops.aten.rsub.Scalar: ("other",),
    torch.ops.aten.clamp.default: ("min", "max"),
    torch.ops.aten.clamp.Tensor: ("min", "max"),
    torch.ops.aten.clamp_min.default: ("min",),
    torch.ops.aten.clamp_min.Tensor: ("min",),
    torch.ops.aten.clamp_max.default: ("max",),
    torch.ops.aten.clamp_max.Tensor: ("max",),
}


def is_tensor_node(n: torch.fx.Node) -> bool:
    val = n.meta.get("val", None)
    if hasattr(val, "dtype"):
        return True
    return False


def _is_cast_to_float32(n: torch.fx.Node) -> bool:
    """Whether n is a cast to float32, such as x.float(), of a float16 or bfloat16
    tensor."""
    if not (
        _is_given_a_dtype(n)
        and n.target.overloadpacket in (torch.ops.aten.to, torch.ops.aten._to_copy)
        and n.args
        and isinstance(n.args[0], torch.fx.Node)
    ):
        return False
    src, out = n.args[0].meta.get("val"), n.meta.get("val")
    return (
        isinstance(src, torch.Tensor)
        and isinstance(out, torch.Tensor)
        and src.dtype in (torch.float16, torch.bfloat16)
        and out.dtype == torch.float32
    )


def _stays_a_cast_to_float32(n: torch.fx.Node, low_precision_nodes: list[str]) -> bool:
    """Whether reclassify leaves n, a cast to float32, as it is: n is excluded, or a
    user of n runs in FP32, makes an output of the model, is given a dtype such as
    sum(dtype=torch.float32), or makes only integer or complex values. Autocast casts
    the input of none of these to the low precision type."""
    return n.name not in low_precision_nodes or any(
        u.name not in low_precision_nodes
        or _is_given_a_dtype(u)
        or _has_only_integer_outputs(u)
        for u in n.users
    )


def _returns_its_input(n: torch.fx.Node) -> bool:
    """Whether n returns its first input or a view of it, as select, view(dtype) and
    fill_ do."""
    if not isinstance(n.target, torch._ops.OpOverload):
        return False
    schema = n.target._schema
    if n.target.overloadpacket is torch.ops.aten.to:
        # Its schema says it may return its input, but with copy=True it never does.
        i = [a.name for a in schema.arguments].index("copy")
        if n.args[i] if i < len(n.args) else n.kwargs.get("copy"):
            return False
    return bool(schema.arguments and schema.returns) and (
        schema.arguments[0].alias_info is not None
        and schema.returns[0].alias_info is not None
    )


def _sharing_memory(n: torch.fx.Node) -> list[torch.fx.Node]:
    """The tensor whose memory n uses, then its views and the in-place ops on it, such
    as add_ or _foreach_add_. A block, such as torch.no_grad, that may write into it
    counts as an in-place op, and its outputs as views, since it can return what it
    wrote."""
    owner = n
    while _returns_its_input(owner) and isinstance(owner.args[0], torch.fx.Node):
        owner = owner.args[0]
    nodes, i = [owner], 0
    while i < len(nodes):
        for user in nodes[i].users:
            if user not in nodes and (
                (user.args and user.args[0] is nodes[i] and _returns_its_input(user))
                or nodes[i] in tensors_maybe_written_by(user)
                or isinstance(nodes[i].target, torch._ops.HigherOrderOperator)
            ):
                nodes.append(user)
        i += 1
    return nodes


def _operands_written_by_block(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The operands of a block such as torch.no_grad that its body writes into, also
    through a view."""
    bodies = [
        i
        for i, a in enumerate(node.args)
        if isinstance(a, torch.fx.Node) and a.op == "get_attr"
    ]
    if len(bodies) != 1:
        return []
    body = operator.attrgetter(node.args[bodies[0]].target)(node.graph.owning_module)
    return [
        t
        for t, p in zip(
            node.args[bodies[0] + 1 :], body.graph.find_nodes(op="placeholder")
        )
        if isinstance(t, torch.fx.Node)
        and any(
            m in tensors_maybe_written_by(u)
            for m in _sharing_memory(p)
            for u in m.users
        )
    ]


def _retype_tensors(val: Any, target_dtype: torch.dtype) -> Any:
    # Ops like chunk, split and unbind produce a list of tensors. A comparison
    # still makes bool, and topk still makes integer indices.
    return pytree.tree_map_only(
        torch.Tensor,
        lambda t: t.to(target_dtype) if t.is_floating_point() else t,
        val,
    )


def _keep_tiny_constants_nonzero(
    node: torch.fx.Node, target_dtype: torch.dtype
) -> None:
    # An epsilon such as the 1e-12 that F.normalize passes to clamp_min becomes
    # a constant of the input's type. In float16 it rounds to 0, and then
    # x / max(norm, eps) gives 0 / 0 for a zero vector, so use the smallest
    # nonzero value of the type instead, as ModelOpt AutoCast does. Only where a
    # scalar is added or is a bound: x * 1e-12 must still round to 0.
    names = _EPSILON_ARGUMENTS.get(node.target)
    if not names or not isinstance(node.target, torch._ops.OpOverload):
        return
    schema = [a.name for a in node.target._schema.arguments]
    finfo = torch.finfo(target_dtype)
    smallest = finfo.tiny * finfo.eps

    def keep(v: Any) -> Any:
        if isinstance(v, float) and 0 < abs(v) < smallest:
            return math.copysign(smallest, v)
        return v

    node.args = tuple(
        keep(v) if i < len(schema) and schema[i] in names else v
        for i, v in enumerate(node.args)
    )
    node.kwargs = {k: keep(v) if k in names else v for k, v in node.kwargs.items()}


# Autocast inserts casts, which decompose, anywhere in the graph, and
# pre_export_lowering calibrates it on the graph as exported.
# Mypy skips the decorator's module when checking this file on its own.
@needs_undecomposed_graph(when=lambda settings: settings.enable_autocast)  # type: ignore[misc, unused-ignore]
def rule_based_autocast(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Rule-based autocast"""
    if not settings.enable_autocast:
        logger.debug("Autocast is not enabled, skipping rule-based autocast.")
        return gm

    # get config from settings
    autocast_low_precision_type = settings.autocast_low_precision_type
    if autocast_low_precision_type is None:
        return gm
    if isinstance(autocast_low_precision_type, dtype):
        autocast_low_precision_type = autocast_low_precision_type.to(torch.dtype)
    autocast_high_precision_type = torch.float32
    autocast_excluded_nodes = settings.autocast_excluded_nodes
    autocast_excluded_ops = settings.autocast_excluded_ops
    autocast_max_output_threshold = settings.autocast_max_output_threshold
    autocast_max_depth_of_reduction = settings.autocast_max_depth_of_reduction
    # pre_export_lowering sets this on the settings; a caller that skips it has none.
    reference_data: dict[str, float]
    reference_shapes: dict[str, torch.Size]
    reference_data, reference_shapes = vars(settings).pop(
        "autocast_calibration_trace", ({}, {})
    )
    refit = vars(settings).pop("_autocast_refit", False)
    recorded_nodes = settings._autocast_calibrated_high_precision_nodes
    replay_rule = None
    if not reference_data and recorded_nodes is not None:
        missing = recorded_nodes - {n.name for n in gm.graph.nodes}
        if missing:
            raise RuntimeError(
                "Autocast cannot reuse the precisions it chose with calibration data, "
                f"because these nodes are not in the graph: {sorted(missing)}. "
                "Compile the model again with autocast_calibration_dataloader."
            )
        replay_rule = NodeNameSetRule(recorded_nodes)
    elif not reference_data:
        skipped, needs = "autocast_max_output_threshold is", "it needs"
        if autocast_max_depth_of_reduction is not None:
            skipped = (
                "autocast_max_output_threshold and autocast_max_depth_of_reduction are"
            )
            needs = "they need"
        logger.warning(
            f"{skipped} not applied, because {needs} reference values from "
            "autocast_calibration_dataloader and none was given. Nodes with large "
            f"values may then run in {autocast_low_precision_type}."
        )

    # Refit cannot change the engine's precisions, so it reuses the nodes that the
    # weights of the compiled program kept in high precision. An engine saved by an
    # earlier version kept none. A compile chooses them again.
    if refit:
        constant_nodes = settings._autocast_constant_range_nodes or frozenset()
        missing = constant_nodes - {n.name for n in gm.graph.nodes}
        if missing:
            raise RuntimeError(
                "Autocast cannot reuse the precisions that the constants chose, because "
                f"these nodes are not in the graph: {sorted(missing)}. Compile the model "
                "again."
            )
    constant_rule = (
        NodeNameSetRule(constant_nodes)
        if refit
        else ConstantRangeRule(autocast_low_precision_type)
    )
    node_classifier = NodeClassifier(
        gm.graph.nodes,
        excluded_nodes=autocast_excluded_nodes,
        excluded_node_names=settings.autocast_excluded_node_names,
        excluded_ops=autocast_excluded_ops,
        max_output_threshold=autocast_max_output_threshold,
        max_depth_of_reduction=autocast_max_depth_of_reduction,
        custom_rule=replay_rule,
        constant_rule=constant_rule,
    )
    low_precision_nodes, high_precision_nodes = node_classifier.run(
        reference_data, reference_shapes
    )
    if isinstance(constant_rule, ConstantRangeRule):
        settings._autocast_constant_range_nodes = frozenset(constant_rule.kept)
    if reference_data:
        # A saved program drops the calibration data, so refit reuses this.
        settings._autocast_calibrated_high_precision_nodes = frozenset(
            high_precision_nodes
        )

    def _cast_all_tensor_args_to_dtype(
        node: torch.fx.Node, arg: Any, dtype: torch.dtype
    ) -> Any:
        """Cast all tensor args to the given dtype

        Args:
            node: The node to insert the cast before
            arg: The argument to cast
            dtype: The dtype to cast to

        Returns:
            The casted argument
        """
        if isinstance(arg, torch.fx.Node) and is_tensor_node(arg):
            val = arg.meta.get("val", None)
            if isinstance(val, torch.Tensor):
                # A mask such as the condition of torch.where must stay bool.
                if val.dtype == dtype or val.dtype == torch.bool:
                    return arg
                else:
                    with gm.graph.inserting_before(node):
                        cast = gm.graph.call_function(
                            torch.ops.aten.to.dtype, args=(arg, dtype)
                        )
                    # copy the meta of the original tensor to the casted tensor
                    cast.meta.update(arg.meta)
                    # update the dtype of the casted tensor
                    cast.meta["val"] = _retype_tensors(cast.meta["val"], dtype)
                    return cast
        elif isinstance(arg, (tuple, list)):
            return type(arg)(
                _cast_all_tensor_args_to_dtype(node, a, dtype) for a in arg
            )
        elif isinstance(arg, dict):
            return {
                k: _cast_all_tensor_args_to_dtype(node, v, dtype)
                for k, v in arg.items()
            }
        else:
            return arg

    def _cast_tensor_args_to_dtype(
        node: torch.fx.Node, dtype: torch.dtype, keep_first: bool = False
    ) -> None:
        names = (
            [a.name for a in node.target._schema.arguments]
            if isinstance(node.target, torch._ops.OpOverload)
            else []
        )
        node.args = tuple(
            (
                arg
                if (keep_first and i == 0)
                or (i < len(names) and names[i] in _INDEX_ARGUMENTS)
                else _cast_all_tensor_args_to_dtype(node, arg, dtype)
            )
            for i, arg in enumerate(node.args)
        )
        node.kwargs = {
            k: (
                v
                if k in _INDEX_ARGUMENTS
                else _cast_all_tensor_args_to_dtype(node, v, dtype)
            )
            for k, v in node.kwargs.items()
        }

    traced_dtypes = {
        n: n.meta["val"].dtype
        for n in gm.graph.nodes
        if isinstance(n.meta.get("val"), torch.Tensor)
    }

    def _cast_args_to_traced_dtypes(node: torch.fx.Node) -> None:
        node.args = tuple(
            (
                _cast_all_tensor_args_to_dtype(node, a, traced_dtypes[a])
                if isinstance(a, torch.fx.Node) and a in traced_dtypes
                else a
            )
            for a in node.args
        )

    def _cast_list_source(node: torch.fx.Node, t: torch.fx.Node, a: Any) -> Any:
        dtype = traced_dtypes.get(a)
        if dtype is None or dtype == traced_dtypes.get(t):
            dtype = getattr(t.meta.get("val"), "dtype", None)
        return a if dtype is None else _cast_all_tensor_args_to_dtype(node, a, dtype)

    # view(dtype) shares the memory of its input. When an in-place op, or a block such
    # as torch.autocast or torch.no_grad whose body writes in place, writes into that
    # memory, a cast copy of the input would miss the write, so the tensor that owns the
    # memory is made in its traced dtype, and its views and in-place ops keep theirs. An
    # in-place op such as index_copy_ gets its source in the dtype it writes, and such a
    # block gets its inputs in the dtypes they were traced with.
    kept: set[torch.fx.Node] = set()
    for n in gm.graph.nodes:
        if n.target == torch.ops.aten.view.dtype:
            after = None
        elif (
            # A cast to float32 that returned its input when traced, such as h.float()
            # of a float32 h, would copy a low precision h when reclassify leaves it a
            # cast. Then h is made in float32 like the owner of a view(dtype). The copy
            # already holds a write that comes before the cast.
            settings.autocast_model_casts == "reclassify"
            and _is_given_a_dtype(n)
            and _returns_its_input(n)
            and n.args[0].name in low_precision_nodes
            and traced_dtypes.get(n.args[0]) == traced_dtypes.get(n) == torch.float32
            and _stays_a_cast_to_float32(n, low_precision_nodes)
        ):
            after = n
        else:
            continue
        nodes = _sharing_memory(n)
        if any(
            m in tensors_maybe_written_by(user) and (after is None or user > after)
            for m in nodes
            for user in m.users
        ):
            kept.update(nodes)
    owners = {n for n in kept if not _returns_its_input(n) and n in traced_dtypes}
    if refit:
        check = ConstantRangeRule(autocast_low_precision_type)
        check.earlier_rules = node_classifier.earlier_rules
        # Every node in kept runs in its traced dtype.
        low = set(low_precision_nodes) - {
            n.name for n in kept if traced_dtypes.get(n) != autocast_low_precision_type
        }
        overflowing = [
            n.name for n in gm.graph.nodes if n.name in low and check._check_inner(n)
        ]
        if overflowing:
            raise RuntimeError(
                "Refit cannot change the precisions of the engine, and these nodes run "
                f"in {autocast_low_precision_type} but read constants with values "
                "that become inf in it, or share memory with nodes that do: "
                f"{overflowing}. Compile the model again to keep them in "
                f"{autocast_high_precision_type}."
            )
    wait_tensor = _wait_tensor_op()
    for node in list(gm.graph.nodes):
        if node.op == "call_function":
            if writes_a_list(node):
                # A list writer, such as _foreach_lerp_, writes each tensor in its own
                # dtype, as eager does, so it gets each source in that dtype. A source
                # traced in another dtype keeps it, as eager computes _foreach_mul_ of
                # a float32 source into a float16 tensor in float32.
                node.args = node.args[:1] + tuple(
                    (
                        type(arg)(
                            _cast_list_source(node, t, a)
                            for t, a in zip(node.args[0], arg)
                        )
                        if isinstance(arg, (list, tuple))
                        and len(arg) == len(node.args[0])
                        else arg
                    )
                    for arg in node.args[1:]
                )
                continue
            if node in kept and node not in owners:
                if isinstance(node.target, torch._ops.HigherOrderOperator):
                    _cast_args_to_traced_dtypes(node)
                elif node.args[0] in tensors_written_by(node):
                    _cast_tensor_args_to_dtype(node, traced_dtypes[node])
                continue
            if node.target in (
                torch.ops.higher_order.wrap_with_autocast,
                torch.ops.aten.view.dtype,
            ):
                # An autocast region keeps its own precision and checks the dtypes
                # of its inputs, and view(dtype) reinterprets the bytes of its
                # input, so give both the inputs they were traced with.
                _cast_args_to_traced_dtypes(node)
                continue
            if node.target == operator.getitem:
                # Follow the retyped list, so users of this element cast it correctly.
                src, idx = node.args
                if isinstance(src.meta.get("val"), (list, tuple)):
                    node.meta["val"] = src.meta["val"][idx]
                continue
            if node.target == wait_tensor:
                # A cast before the wait would read the output of a collective before
                # the collective has written it, so the wait keeps its input's type.
                src = node.args[0]
                if isinstance(src.meta.get("val"), torch.Tensor):
                    node.meta["val"] = src.meta["val"]
                continue
            if not any(is_tensor_node(n) for n in node.all_input_nodes):
                # A factory op such as torch.zeros has no inputs to cast, so its
                # output keeps the dtype it was created with.
                continue
            if (
                settings.autocast_model_casts == "reclassify"
                and _is_cast_to_float32(node)
                # Each user must cast its input to the low precision type anyway.
                and not _stays_a_cast_to_float32(node, low_precision_nodes)
                and not any(user in kept for user in node.users)
            ):
                input_dtype = node.args[0].meta["val"].dtype
                set_schema_argument(node, "dtype", input_dtype)
                node.meta["val"] = node.meta["val"].to(input_dtype)
            if _is_given_a_dtype(node):
                # An op such as x.float() or cumsum(dtype=torch.float32) makes the
                # dtype it is given, whatever its inputs are.
                if (
                    node.target.overloadpacket is torch.ops.aten.to
                    and traced_dtypes.get(node.args[0]) != traced_dtypes[node]
                    and node.args[0].meta["val"].dtype == traced_dtypes[node]
                ):
                    # to() returns its input when that already has the dtype, as
                    # h.float() does when autocast now runs the op that made h in
                    # FP32. Keep the copy it made, which a write into it needs.
                    names = [a.name for a in node.target._schema.arguments]
                    if names.index("copy") < len(node.args):
                        node.update_arg(names.index("copy"), True)
                    else:
                        node.update_kwarg("copy", True)
                continue
            if _has_only_integer_outputs(node):
                # An integer op such as ids % k must still make integers, for
                # example when its result is used as an index.
                continue
            if _has_no_floating_point_tensors(node):
                # A comparison such as ids != pad_id must compare the integers
                # themselves; float16 rounds ids above 2048.
                continue

            if node in owners:
                target_dtype = traced_dtypes[node]
            elif node.name in low_precision_nodes:
                target_dtype = autocast_low_precision_type
            elif node.name in high_precision_nodes:
                target_dtype = autocast_high_precision_type
            else:
                continue
            # A view of, or an in-place op on, a tensor whose type is not float32 and
            # that autocast does not change, such as a float16 buffer, must not use a
            # cast copy of it in FP32, or the reads after a write would miss it. A view,
            # or an in-place op that only changes the shape such as unsqueeze_, keeps
            # the tensor. Another in-place op computes on a float32 copy, as an op such
            # as lerp_ needs one type, and its result is rounded to the type of the
            # tensor, as eager does, and written back for the ops after it to read.
            keeps_its_type = (
                target_dtype == autocast_high_precision_type
                and _returns_its_input(node)
                and traced_dtypes.get(node.args[0]) not in (None, target_dtype)
                and node.args[0].meta["val"].dtype == traced_dtypes[node.args[0]]
            )
            written = (
                node.args[0]
                if keeps_its_type
                and node.args[0] in tensors_written_by(node)
                and torch.Tag.inplace_view not in node.target.tags
                else None
            )
            viewed = keeps_its_type and written is None
            outs = (
                _operands_written_by_block(node)
                if isinstance(node.target, torch._ops.HigherOrderOperator)
                else [
                    t
                    for t in tensors_written_by(node)
                    if t is not node.args[0] or not _returns_its_input(node)
                ]
            )
            # A block in FP32 that writes a tensor of another type that keeps its type,
            # such as a float16 buffer, gets every tensor in the type it was traced
            # with, as in eager, so a view of that tensor that it returns sees the
            # writes after it.
            as_traced = (
                isinstance(node.target, torch._ops.HigherOrderOperator)
                and target_dtype == autocast_high_precision_type
                and any(
                    traced_dtypes.get(t) not in (None, target_dtype)
                    and t.meta["val"].dtype == traced_dtypes[t]
                    for t in outs
                )
            )
            inputs = set(node.all_input_nodes)
            if as_traced:
                _cast_args_to_traced_dtypes(node)
            else:
                _cast_tensor_args_to_dtype(node, target_dtype, keep_first=viewed)
            if target_dtype == autocast_low_precision_type:
                _keep_tiny_constants_nonzero(node, target_dtype)
            if not (viewed or as_traced) and any(
                getattr(n.meta.get("val"), "dtype", None) == target_dtype
                for n in node.all_input_nodes
            ):
                # With only bool inputs, mask * 0.5 still makes float32.
                node.meta["val"] = _retype_tensors(node.meta["val"], target_dtype)
            # An op that writes another tensor it takes, such as the out of torch.add,
            # or a block such as torch.no_grad, writes into the cast copy of it, so that
            # copy is written back too. An op that returns it, as add.out does, returns
            # the tensor written back. Only the casts added here are such copies. A cast
            # in the model, such as h = b.half(), can hold the values from before the
            # write, so it is not written back.
            backs = [(written, node)] if written is not None else []
            copies = {
                n.args[0]: n
                for n in node.all_input_nodes
                if n not in inputs and n.args[0] in outs
            }
            returns_it = (
                len(outs) == 1
                and isinstance(node.meta.get("val"), torch.Tensor)
                and node.target._schema.returns[0].alias_info is not None
            )
            backs += [(t, node if returns_it else copies[t]) for t in copies]
            # The cast copy of an out= tensor keeps the size it was traced with, and an
            # op such as topk returns its out= tensors in order, at their new sizes.
            vals = node.meta.get("val")
            results = (
                dict(zip(outs, vals))
                if isinstance(node.target, torch._ops.OpOverload)
                and isinstance(vals, (list, tuple))
                and len(vals) == len(outs)
                and all(r.alias_info for r in node.target._schema.returns)
                else {}
            )
            at = node
            for tensor, value in backs:
                # copy_ casts too, but a functional program reads its source instead.
                with gm.graph.inserting_after(at):
                    rounded = gm.graph.call_function(
                        torch.ops.aten.to.dtype,
                        args=(value, tensor.meta["val"].dtype),
                    )
                added, target, val = [rounded], tensor, tensor.meta["val"]
                result = results.get(tensor, value.meta["val"])
                if not statically_known_true(sym_eq(val.shape, result.shape)):
                    # The op resized an out= tensor of another size, such as
                    # torch.zeros(0), so the tensor written back is resized too.
                    with gm.graph.inserting_after(rounded):
                        target = gm.graph.call_function(
                            torch.ops.aten.resize_as_.default, args=(tensor, rounded)
                        )
                    added.append(target)
                    val = _retype_tensors(result, val.dtype)
                with gm.graph.inserting_after(added[-1]):
                    back = gm.graph.call_function(
                        torch.ops.aten.copy_.default, args=(target, rounded)
                    )
                for n in (*added, back):
                    n.meta.update(node.meta)
                    n.meta["val"] = val
                traced_dtypes[back] = traced_dtypes[tensor]
                if value is node:
                    node.replace_all_uses_with(
                        back, delete_user_cb=lambda user, r=rounded: user is not r
                    )
                at = back

    clear_ran_again(gm)
    gm = clean_up_graph_after_modifications(gm)
    logger.debug("Graph after Autocast based on the rules:\n%s", gm.graph)

    return gm
