# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import logging
import traceback
import warnings
from typing import Any, Sequence

import torch
from torch._library.fake_class_registry import FakeScriptObject
from torch._subclasses.fake_tensor import is_fake
from torch.export.graph_signature import InputKind, OutputKind
from torch.fx.experimental.symbolic_shapes import (
    guarding_hint_or_throw,
    has_guarding_hint,
)
from torch_tensorrt.dynamo._exporter import deepcopy_memo_sharing_tensors
from torch_tensorrt.dynamo.runtime._offloaded_engines import (
    engines_go_to_files,
    offload_engine,
)

logger = logging.getLogger(__name__)

# A lifted engine reaches the graph as a FakeScriptObject holding the real engine on
# .real_obj, and deepcopy of a real engine is a serialize plus a deserialize.
_SHARED_PAYLOAD_TYPES = (torch.Tensor, torch.ScriptObject, FakeScriptObject)


def _seed_graph_bound_leaves(value: Any, memo: dict[int, Any]) -> None:
    """Seed shape-environment-bound leaves into ``memo`` so deepcopy shares them.

    Fake tensors and symbolic sizes reach back to a live ``ShapeEnv`` that owns
    tensors deepcopy refuses to touch, and cloning them would also detach the copy
    from the symbols the graph is guarded on. Seeding only the leaves lets the
    surrounding container still be copied, so a container such as the ``list`` a
    multi-output op stores in ``meta["val"]`` is not shared with the caller.
    """
    for leaf in torch.utils._pytree.tree_leaves(value):
        if isinstance(leaf, (torch.SymInt, torch.SymFloat, torch.SymBool)) or (
            isinstance(leaf, torch.Tensor) and is_fake(leaf)
        ):
            memo[id(leaf)] = leaf


_WARNED_MISSING: set[str] = set()


def _warn_missing_accessor(name: str) -> None:
    """Warn once per accessor that the loaded runtime predates it.

    Without this the only symptom is that export gets slower: the fallback is
    correct, it just re-serializes the whole ICudaEngine and base64-encodes it.
    It means the Torch-TensorRT C++ library is older than this Python package,
    i.e. a source or editable build where only the Python half was rebuilt; a
    wheel ships both halves together, so an unmodified wheel should not see it.
    """
    if name in _WARNED_MISSING:
        return
    _WARNED_MISSING.add(name)
    logger.warning(
        "TensorRT runtime has no %s(); falling back to full engine serialization "
        "on every read of this engine's info. This is correct but slower, and "
        "means the Torch-TensorRT C++ library loaded from torch_tensorrt/lib "
        "predates this Python package -- rebuild the C++ side to avoid it.",
        name,
    )


def get_engine_info_from_state(
    engine_obj: Any, *, metadata_only: bool = False
) -> list[Any]:
    """Normalize TensorRT engine state into the serialized engine-info list.

    `__getstate__` on a TRT engine is the pickling hook, not a metadata accessor:
    it re-serializes the whole ICudaEngine and base64-encodes it. ``metadata_only``
    takes the record from ``serialize_metadata_only`` instead, which touches
    nothing but members. Pass it from any caller that reads only metadata --
    device, name, binding names, flags, aliased_io -- that is, anything but the
    engine itself.

    WARNING: with ``metadata_only`` the ENGINE_IDX slot is not reliable. On a
    runtime providing ``serialize_metadata_only`` it is an empty string; on an
    older runtime the fallback returns the full record, engine included. The
    record keeps its full length either way, so nothing about its shape says
    which one you got -- reading ENGINE_IDX yields an empty string on some
    builds and a base64-encoded engine on others, with no error. Use
    :func:`_resolve_engine_tensor` when the engine itself is needed.
    """
    reader = (
        getattr(engine_obj, "serialize_metadata_only", None) if metadata_only else None
    )
    if reader is not None:
        return list(reader())

    if metadata_only:
        _warn_missing_accessor("serialize_metadata_only")
    state = engine_obj.__getstate__()
    return list(state[0] if isinstance(state, tuple) else state)


def _example_input_shapes(node: Any) -> list[list[int]] | None:
    """The concrete example shape of each engine input of this node, or None if one has none."""
    input_shapes = []
    for arg in node.args[0]:
        val = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
        if not isinstance(val, torch.Tensor):
            return None
        if not all(has_guarding_hint(dim) for dim in val.shape):
            return None
        input_shapes.append([guarding_hint_or_throw(dim) for dim in val.shape])
    return input_shapes


def _output_shapes_are_known(engine_obj: Any, node: Any) -> bool:
    """Whether the engine knows every output shape for this node's input shapes.

    Torch-TensorRT marks an engine as needing an output allocator when any of its
    operations has a data-dependent shape, which also keeps CUDA graphs off for it.
    Only an output with such a shape needs the allocator ExecuTorch lacks. An input
    without a concrete example shape makes the answer False, since nothing proves
    the outputs known.
    """
    input_shapes = _example_input_shapes(node)
    if input_shapes is None:
        return False
    output_shapes = engine_obj.infer_outputs(input_shapes)
    return all(
        -1 not in tuple(getattr(shape, "shape", shape)) for shape in output_shapes
    )


def _load_placeholder_engine(exported_program: Any, node: Any) -> Any:
    """Load a placeholder's engine from its file for :func:`_output_shapes_are_known`.

    The shapes export traced can be static where TensorRT still computes an output
    size at run time, so the engine is loaded to ask TensorRT, and dropped again.
    It is not loaded, and None is returned, when an input has no concrete example
    shape to ask about.
    """
    if _example_input_shapes(node) is None:
        return None
    from torch_tensorrt.dynamo.runtime._TRTEngine import _reconstruct_trt_engine
    from torch_tensorrt.executorch.backend import _get_engine_info_for_node

    return _reconstruct_trt_engine(_get_engine_info_for_node(exported_program, node))


def validate_engine_info(
    engine_info: Sequence[Any],
    *,
    node_name: str = "",
    cause: BaseException | None = None,
) -> None:
    """Reject engine configurations unsupported by ExecuTorch export.

    ``cause`` is chained to the refusal, so the error behind it stays visible.
    """
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (
        REQUIRES_OUTPUT_ALLOCATOR_IDX,
        SERIALIZED_METADATA_IDX,
        TorchTensorRTModule,
    )

    node_suffix = f" for node '{node_name}'" if node_name else ""
    if (
        len(engine_info) > REQUIRES_OUTPUT_ALLOCATOR_IDX
        and str(engine_info[REQUIRES_OUTPUT_ALLOCATOR_IDX]) == "1"
    ):
        raise RuntimeError(
            "ExecuTorch export does not support TensorRT engines that require "
            "an output allocator (data-dependent output shapes)"
            f"{node_suffix}."
        ) from cause
    serialized_metadata = (
        engine_info[SERIALIZED_METADATA_IDX]
        if len(engine_info) > SERIALIZED_METADATA_IDX
        else ""
    )
    metadata = (
        TorchTensorRTModule.decode_metadata(serialized_metadata)
        if serialized_metadata
        else {}
    )
    plugin_ops = metadata.get("pytorch_plugin_ops")
    # Dynamo compilation always writes metadata, so only an engine built another way lacks
    # it and is passed through as before. One with metadata but no mark may hold plugins.
    if metadata and plugin_ops is None:
        raise RuntimeError(
            f"ExecuTorch export cannot check the TensorRT engine{node_suffix}: it does "
            "not record whether the engine uses TensorRT plugins that run PyTorch. It "
            "was saved by an older Torch-TensorRT, or wrapped in TorchTensorRTModule "
            "without pytorch_plugin_ops. Compile the model again, or pass "
            "pytorch_plugin_ops ([] for an engine without such plugins)."
        )
    if plugin_ops:
        raise RuntimeError(
            f"ExecuTorch export does not support the TensorRT engine{node_suffix}: it "
            f"runs {', '.join(plugin_ops)} with TensorRT plugins that run PyTorch, and "
            "the ExecuTorch TensorRT runtime does not load PyTorch. Compile with "
            "fallback_pytorch_plugin_ops=True to keep those operators out of TensorRT."
        )


def _schema_name(node: Any) -> str:
    target = node.target
    return target._schema.name if hasattr(target, "_schema") else ""


def _resolve_engine_object(exported_program: Any, node: Any) -> Any:
    """Resolve an execute_engine node's engine to the live TRTEngine object.

    The engine arg is a ``get_attr`` before ExecuTorch lifts constants and a
    ``placeholder`` after, so both node forms must be resolved here. Raises rather
    than returning ``None``, so a caller never has to tell "no engine here" apart
    from "engine argument in a form this does not know".
    """
    graph_module = exported_program.graph_module
    engine_node = node.args[1]
    if engine_node.op == "get_attr":
        engine_obj = getattr(graph_module, engine_node.target, None)
        if engine_obj is None:
            raise RuntimeError(
                f"execute_engine node '{node.name}': get_attr target "
                f"'{engine_node.target}' not found on graph module"
            )
    elif engine_node.op == "placeholder":
        from torch_tensorrt.dynamo._exporter import _resolve_lifted_custom_obj

        engine_obj = _resolve_lifted_custom_obj(exported_program, engine_node)
        if engine_obj is None:
            raise RuntimeError(
                f"execute_engine node '{node.name}': placeholder engine "
                f"'{engine_node.name}' did not resolve to a lifted "
                f"custom-object constant (available: "
                f"{sorted(getattr(exported_program, 'constants', {}) or {})})"
            )
    else:
        raise RuntimeError(
            f"execute_engine node '{node.name}': unexpected engine arg op "
            f"'{engine_node.op}'"
        )
    return engine_obj


def _resolve_engine_info(
    exported_program: Any, node: Any, *, metadata_only: bool = False
) -> list[Any]:
    """Serialized engine-info record for a TensorRT node.

    For a node that is not ``execute_engine`` the record is the node's own args,
    so ENGINE_IDX holds an FX node rather than a blob and ``metadata_only`` is
    ignored -- nothing is serialized on that path.
    """
    if node.target is not torch.ops.tensorrt.execute_engine.default:
        return list(node.args[1:])
    engine_obj = _resolve_engine_object(exported_program, node)
    return get_engine_info_from_state(engine_obj, metadata_only=metadata_only)


def _resolve_engine_tensor(exported_program: Any, node: Any) -> "torch.Tensor":
    """Return the serialized engine as a uint8 tensor.

    Prefers the engine's tensor accessor so the blob avoids base64 whenever the
    runtime provides that accessor: serialize() encodes in C++ only for callers
    that need everything as strings, and the matching decode here is waste when the
    destination is a byte tensor. Falls back to decoding ENGINE_IDX on a runtime
    without that accessor. Only ``execute_engine`` nodes are supported: a
    ``no_op_placeholder_for_execute_engine`` carries its engine as a buffer
    argument rather than a serialized blob, and is resolved by
    ``_get_engine_info_for_node`` in backend.py instead.

    The fallback re-resolves the engine's own record with ``_resolve_engine_info``
    (no ``metadata_only``), so it never reads the empty ENGINE_IDX of a
    metadata-only record that ``validate_engine_program`` may have stashed in the
    caller's ``resolved`` dict. That keeps the two record shapes from crossing.
    """
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import ENGINE_IDX

    if node.target is torch.ops.tensorrt.execute_engine.default:
        engine_obj = _resolve_engine_object(exported_program, node)
        raw = getattr(engine_obj, "serialized_engine_tensor", None)
        if raw is not None:
            # raw() views TensorRT's own buffer, and the returned tensor stays registered on
            # the program until the save ends. ExecuTorch writes named data only from
            # bytes or a file, so in a save given an engine_offload_dir write the buffer
            # to a file, which the save streams into the program; elsewhere copy it,
            # while TensorRT's buffer is the only other copy.
            if engines_go_to_files():
                return offload_engine(raw().numpy(), node.name)
            return engine_bytes_tensor(raw().numpy().tobytes())
        _warn_missing_accessor("serialized_engine_tensor")

    engine_bytes = _resolve_engine_info(exported_program, node)[ENGINE_IDX]
    if isinstance(engine_bytes, str):
        import base64

        engine_bytes = base64.b64decode(engine_bytes)
    elif not isinstance(engine_bytes, bytes):
        engine_bytes = bytes(engine_bytes)
    if engines_go_to_files():
        return offload_engine(engine_bytes, node.name)
    return engine_bytes_tensor(engine_bytes)


# The attribute engine_bytes_tensor sets and TensorRTBackend.preprocess reads back.
ENGINE_BYTES_ATTR = "_trt_engine_bytes"


def engine_bytes_tensor(engine_bytes: bytes) -> "torch.Tensor":
    """A uint8 view of ``engine_bytes`` that remembers the ``bytes`` object.

    ExecuTorch stores named data only as ``bytes``, so ``TensorRTBackend.preprocess``
    reads ``ENGINE_BYTES_ATTR`` back to hand over this same object rather than a copy.
    Nothing writes an engine buffer, so viewing read-only memory is safe.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        tensor = torch.frombuffer(engine_bytes, dtype=torch.uint8)
    setattr(tensor, ENGINE_BYTES_ATTR, engine_bytes)
    return tensor


def validate_engine_program(
    exported_program: Any, resolved: dict[str, list[Any]] | None = None
) -> int:
    """Validate all TensorRT engine nodes before any input program is mutated.

    Resolving an engine serializes it, so pass a dict as ``resolved`` to keep what was
    resolved here and let the rewrite reuse it instead of serializing a second time.
    The rewrite also takes each output allocator flag cleared here from it; without it
    such a flag stays set and the backend refuses the engine.

    Validation reads each engine's metadata. For an engine marked as needing an
    output allocator it also asks the live engine for its output shapes, which sets
    the node's input shapes on the engine's execution context and creates the context
    if no run has yet. A placeholder's engine is in its file, so for one of those
    it loads the engine for that question alone. The records kept in ``resolved``
    are metadata-only: an execute_engine record's ENGINE_IDX slot is empty, and a
    placeholder's holds the node of its engine buffer. The rewrite reuses them for the
    plain-string slots and takes the engine itself from :func:`_resolve_engine_tensor`,
    which never reads a cached record's ENGINE_IDX -- so a metadata-only record is
    never cross-served as the engine bytes.
    """
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (
        REQUIRES_OUTPUT_ALLOCATOR_IDX,
    )

    count = 0
    # One engine can feed several execute_engine nodes, and resolving it again would
    # serialize it again and keep a second copy of the bytes.
    by_engine_node: dict[Any, list[Any]] = {}
    for node in exported_program.graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        if (
            node.target is not torch.ops.tensorrt.execute_engine.default
            and _schema_name(node) != "tensorrt::no_op_placeholder_for_execute_engine"
        ):
            continue
        engine_node = (
            node.args[1]
            if node.target is torch.ops.tensorrt.execute_engine.default
            else None
        )
        engine_info = (
            by_engine_node.get(engine_node) if engine_node is not None else None
        )
        if engine_info is None:
            engine_info = _resolve_engine_info(
                exported_program, node, metadata_only=True
            )
            if engine_node is not None:
                by_engine_node[engine_node] = engine_info
        inference_error = None
        if (
            len(engine_info) > REQUIRES_OUTPUT_ALLOCATOR_IDX
            and str(engine_info[REQUIRES_OUTPUT_ALLOCATOR_IDX]) == "1"
        ):
            # Loaded outside the try, so an engine that fails to load raises its own
            # error rather than reading as one that needs an output allocator.
            placeholder_engine = (
                None
                if engine_node is not None
                else _load_placeholder_engine(exported_program, node)
            )
            try:
                shapes_known = (
                    _output_shapes_are_known(
                        _resolve_engine_object(exported_program, node), node
                    )
                    if engine_node is not None
                    else placeholder_engine is not None
                    and _output_shapes_are_known(placeholder_engine, node)
                )
            except RuntimeError as error:
                # The C++ engine raises when it cannot create an output for an
                # unknown dimension, but also when anything else fails, so the
                # refusal keeps the error as its cause. Its frames would keep a
                # loaded placeholder engine alive as long as the error.
                traceback.clear_frames(error.__traceback__)
                shapes_known, inference_error = False, error
            # The refusal's traceback holds this frame, so it must not hold the engine.
            del placeholder_engine
            if shapes_known:
                # ExecuTorch needs no output allocator then. This record becomes
                # the ExecuTorch engine's arguments, and the backend refuses a
                # marked one.
                engine_info = list(engine_info)
                engine_info[REQUIRES_OUTPUT_ALLOCATOR_IDX] = "0"
        validate_engine_info(engine_info, node_name=node.name, cause=inference_error)
        if resolved is not None:
            resolved[node.name] = engine_info
        count += 1
    return count


def _payload_sharing_memo(exported_program: Any) -> dict[int, Any]:
    memo: dict[int, Any] = deepcopy_memo_sharing_tensors(
        exported_program.graph_module, _SHARED_PAYLOAD_TYPES
    )
    for value in (
        *exported_program.state_dict.values(),
        *exported_program.constants.values(),
    ):
        if isinstance(value, _SHARED_PAYLOAD_TYPES):
            memo[id(value)] = value
    for module in exported_program.graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            for value in node.meta.values():
                for leaf in torch.utils._pytree.tree_leaves(value):
                    if isinstance(leaf, _SHARED_PAYLOAD_TYPES):
                        memo[id(leaf)] = leaf
    return memo


def _stage_graph_module(
    graph_module: torch.fx.GraphModule,
    payload_memo: dict[int, Any],
) -> torch.fx.GraphModule:
    staged = copy.deepcopy(graph_module, payload_memo)
    # FX gives each staged node a fresh meta dict but shares the values inside it,
    # so nested containers need their own copy to keep the source unaffected.
    for name, source_module in graph_module.named_modules():
        if not isinstance(source_module, torch.fx.GraphModule):
            continue
        staged_module = staged if not name else staged.get_submodule(name)
        if not isinstance(staged_module, torch.fx.GraphModule):
            continue
        # Node copying renames any node whose name shadows a Python builtin, so 'sum'
        # comes back as 'sum_1', which in turn pushes an existing 'sum_1' to 'sum_2'.
        # Copying preserves node order, so put the source names back position by
        # position before anything reads them. Renaming is what makes the name check
        # below pass, so pair the nodes on what copying does keep.
        for source_node, staged_node in zip(
            source_module.graph.nodes, staged_module.graph.nodes
        ):
            if (staged_node.op, staged_node.target) != (
                source_node.op,
                source_node.target,
            ):
                raise RuntimeError(
                    f"Staged GraphModule {name or '<root>'!r} reordered its nodes."
                )
            staged_node.name = source_node.name
        staged_nodes = {node.name: node for node in staged_module.graph.nodes}
        source_nodes = {node.name: node for node in source_module.graph.nodes}
        if staged_nodes.keys() != source_nodes.keys():
            raise RuntimeError(
                f"Staged GraphModule {name or '<root>'!r} changed node identities."
            )
        for node_name, source_node in source_nodes.items():
            staged_meta = {}
            for key, value in source_node.meta.items():
                # Seed the shape-bound leaves first so the container around them
                # is still copied while the leaves stay shared.
                _seed_graph_bound_leaves(value, payload_memo)
                # deepcopy records a copy in the memo before filling it, so a failed
                # attempt leaves half-built copies that a later value sharing the same
                # object would silently reuse. Everything added after this mark belongs
                # to this attempt, because deepcopy only ever appends to the memo.
                memo_mark = len(payload_memo)
                try:
                    staged_meta[key] = copy.deepcopy(value, payload_memo)
                except (
                    RuntimeError,
                    TypeError,
                    ValueError,
                    NotImplementedError,
                ) as exc:
                    for stale in list(payload_memo)[memo_mark:]:
                        del payload_memo[stale]
                    # A value deepcopy cannot reach through, for example a live
                    # ShapeEnv, has to be shared rather than lose the graph its guards
                    # refer to. Log it, since sharing a mutable value here is the one
                    # case that breaks the isolation the rest of this function provides.
                    logger.warning(
                        "sharing node %r meta %r with the source program: %s",
                        node_name,
                        key,
                        exc,
                    )
                    staged_meta[key] = value
            staged_nodes[node_name].meta = staged_meta
    return staged


def stage_exported_program(exported_program: Any) -> Any:
    """Copy program structure while sharing immutable tensor and engine payloads."""
    payload_memo = _payload_sharing_memo(exported_program)
    graph_module = _stage_graph_module(exported_program.graph_module, payload_memo)
    return exported_program._update(
        graph_module,
        # The signature holds the lifted engine on CustomObjArgument.fake_val, so it
        # needs the same memo or the copy reaches the engine the graph shares.
        copy.deepcopy(exported_program.graph_signature, payload_memo),
        state_dict=dict(exported_program.state_dict),
        constants=dict(exported_program.constants),
    )


def move_constants_to_host(exported_program: Any) -> None:
    """Give a lowered program host copies of the CUDA tensors it serializes.

    ExecuTorch's emitter reads every constant the program keeps outside a delegate
    through a host pointer, so a CUDA tensor there crashes the save (SIGSEGV). Torch-
    TensorRT leaves one behind when constant folding produces a value that only an
    operator it leaves to PyTorch reads, such as a time grid read with .item(); that
    operator runs on ExecuTorch's host kernels anyway. Mutated buffers are left alone,
    since ExecuTorch plans them instead of serializing them. Only this program's
    tables change: the source program keeps its tensors.
    """
    mutated = {
        spec.target
        for spec in exported_program.graph_signature.output_specs
        if spec.kind == OutputKind.BUFFER_MUTATION
    }
    for table in (exported_program.state_dict, exported_program.constants):
        for name, value in list(table.items()):
            if name in mutated or not isinstance(value, torch.Tensor):
                continue
            if not value.is_cuda:
                continue
            host = value.detach().cpu()
            table[name] = (
                torch.nn.Parameter(host, requires_grad=value.requires_grad)
                if isinstance(value, torch.nn.Parameter)
                else host
            )


def _unique_engine_buffer_name(
    exported_program: Any, graph_module: torch.fx.GraphModule
) -> str:
    """Pick an engine buffer name free on the module and on both lifted namespaces.

    torch.export lifts buffers into ``state_dict`` and script objects and non-persistent
    tensors into ``constants``, so a name can be taken in either while ``hasattr`` on the
    module reports nothing.
    """
    from torch.fx.experimental.const_fold import get_unique_attr_name_in_module

    index = 0
    while True:
        name: str = get_unique_attr_name_in_module(graph_module, f"_trt_engine_{index}")
        if name not in exported_program.state_dict and name not in (
            exported_program.constants
        ):
            return name
        index += 1


def _remove_lifted_engine_placeholder(
    exported_program: Any, engine_node: torch.fx.Node
) -> None:
    """Remove an unused lifted engine from the graph, signature, and constants."""
    if engine_node.op != "placeholder" or engine_node.users:
        raise RuntimeError(
            f"Engine placeholder {engine_node.name!r} must be unused before cleanup."
        )

    matching_specs = [
        spec
        for spec in exported_program.graph_signature.input_specs
        if spec.kind == InputKind.CUSTOM_OBJ
        and getattr(spec.arg, "name", None) == engine_node.name
    ]
    if len(matching_specs) != 1:
        raise RuntimeError(
            f"Engine placeholder {engine_node.name!r} must have exactly one "
            f"CUSTOM_OBJ input spec; found {len(matching_specs)}."
        )

    engine_spec = matching_specs[0]
    engine_target = engine_spec.target
    if not isinstance(engine_target, str):
        raise RuntimeError(
            f"Engine placeholder {engine_node.name!r} has no constant target."
        )

    exported_program._graph_signature.input_specs = [
        spec
        for spec in exported_program.graph_signature.input_specs
        if spec is not engine_spec
    ]
    engine_node.graph.erase_node(engine_node)

    if not any(
        spec.target == engine_target
        for spec in exported_program.graph_signature.input_specs
    ):
        exported_program.constants.pop(engine_target, None)


def replace_execute_engine(
    exported_program: Any, resolved: dict[str, list[Any]] | None = None
) -> Any:
    """Replace execute_engine nodes with ExecuTorch-safe placeholder calls.

    ExecuTorch's lowering runs passes that dispatch through the C++ schema validator, and
    that validator rejects the engine argument because it arrives as a custom-object
    placeholder rather than a real script object. The replacement node carries the same
    engine information as plain strings, so the passes never see a script object.

    The engine bytes are stored as a uint8 buffer on the graph module and referenced
    through a get_attr node. That keeps the payload out of the Python source the graph
    emits, because CPython's tokenizer cannot parse a string literal larger than about
    2 GB, so an inline base64 string breaks recompilation for any engine past that size.

    ``resolved`` carries what validate_engine_program already resolved, so the engine is
    not serialized again here. A placeholder already in the program takes the output
    allocator flag from it, so without ``resolved`` a flag validation cleared stays set
    and the backend refuses that engine.
    """
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (
        ENGINE_IDX,
        REQUIRES_OUTPUT_ALLOCATOR_IDX,
        SERIALIZATION_LEN,
    )

    graph_module = exported_program.graph_module
    execute_engine_op = torch.ops.tensorrt.execute_engine.default
    no_op = torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default
    records = resolved or {}
    # A placeholder's own arguments are its record, and the backend refuses one still
    # marked as needing the output allocator that validation found it does not need.
    placeholders = [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function"
        and _schema_name(node) == "tensorrt::no_op_placeholder_for_execute_engine"
        and node.name in records
    ]
    for node in placeholders:
        node.update_arg(
            1 + REQUIRES_OUTPUT_ALLOCATOR_IDX,
            records[node.name][REQUIRES_OUTPUT_ALLOCATOR_IDX],
        )
    nodes_to_replace = [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function" and node.target is execute_engine_op
    ]
    if not nodes_to_replace:
        if placeholders:
            # update_arg edits only the graph, so the generated code keeps the old
            # flag until it is recompiled.
            graph_module.recompile()
        return exported_program

    materialized_engines: dict[torch.fx.Node, tuple[torch.fx.Node, list[str]]] = {}
    for node in nodes_to_replace:
        inputs_arg = node.args[0]
        engine_node = node.args[1]
        materialized = materialized_engines.get(engine_node)
        if materialized is None:
            # Metadata reuses what validate_engine_program already resolved (a
            # metadata-only record, empty ENGINE_IDX); the engine bytes come from
            # _resolve_engine_tensor, which re-resolves the engine itself rather than
            # reading this record's ENGINE_IDX, so the empty slot is never consumed.
            engine_info = records.get(node.name)
            if engine_info is None:
                engine_info = _resolve_engine_info(
                    exported_program, node, metadata_only=True
                )
            engine_tensor = _resolve_engine_tensor(exported_program, node)

            buffer_name = _unique_engine_buffer_name(exported_program, graph_module)
            graph_module.register_buffer(buffer_name, engine_tensor, persistent=True)
            exported_program.state_dict[buffer_name] = engine_tensor
            # Nothing reads the engine slot: engine_attr_node takes that position in
            # no_op_args below. Keep the slot so the indices around it still line up.
            str_args = [
                ("" if index == ENGINE_IDX else str(value) if value is not None else "")
                for index, value in enumerate(engine_info[:SERIALIZATION_LEN])
            ]

            # Reuse the graph's existing fake mode. A fresh one fails downstream with
            # "fake mode from input 0 doesn't match mode from input 1" as soon as a pass
            # mixes tensors from the two modes.
            from torch._guards import detect_fake_mode

            fake_mode = detect_fake_mode(
                [
                    graph_node.meta["val"]
                    for graph_node in graph_module.graph.nodes
                    if "val" in graph_node.meta
                ]
            )
            fake_engine = (
                fake_mode.from_tensor(engine_tensor)
                if fake_mode is not None
                else engine_tensor
            )
            with graph_module.graph.inserting_before(node):
                engine_attr_node = graph_module.graph.get_attr(buffer_name)
                engine_attr_node.meta["val"] = fake_engine
            materialized = (engine_attr_node, str_args)
            materialized_engines[engine_node] = materialized
        engine_attr_node, str_args = materialized

        with graph_module.graph.inserting_before(node):
            no_op_args = (
                inputs_arg,
                *str_args[:ENGINE_IDX],
                engine_attr_node,
                *str_args[ENGINE_IDX + 1 :],
            )
            no_op_node = graph_module.graph.call_function(no_op, no_op_args)
            no_op_node.meta["val"] = node.meta.get("val")

        node.replace_all_uses_with(no_op_node)
        graph_module.graph.erase_node(node)
        if engine_node.op == "get_attr" and not engine_node.users:
            graph_module.graph.erase_node(engine_node)
            from torch.fx.graph_module import _del_attr, _has_attr

            if _has_attr(graph_module, engine_node.target):
                _del_attr(graph_module, engine_node.target)
        elif engine_node.op == "placeholder" and not engine_node.users:
            _remove_lifted_engine_placeholder(exported_program, engine_node)

    graph_module.graph.eliminate_dead_code()
    graph_module.graph.lint()
    graph_module.recompile()
    return exported_program
