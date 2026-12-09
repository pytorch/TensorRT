# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# ExecuTorch TensorRT backend: serialize engines to a libtorch-free runtime blob.

import copy
import hashlib
import json
import logging
import operator
from typing import Any, Container, Iterable, List, Optional, Set, final

import tensorrt
import torch
import torch.fx
from executorch.exir._serialize._cord import FileBackedData
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import (
    BackendDetails,
    CompileSpec,
    PreprocessResult,
)
from torch.export.exported_program import ExportedProgram
from torch_tensorrt._enums import dtype
from torch_tensorrt.dynamo._exporter import _resolve_lifted_custom_obj
from torch_tensorrt.dynamo.runtime._offloaded_engines import get_offloaded_engine_path
from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (
    ALIASED_IO_IDX,
    DEVICE_IDX,
    ENGINE_IDX,
    HW_COMPATIBLE_IDX,
    INPUT_BINDING_NAMES_IDX,
    OUTPUT_BINDING_NAMES_IDX,
    SERIALIZED_METADATA_IDX,
    TARGET_PLATFORM_IDX,
    deserialize_aliased_io,
)
from torch_tensorrt.executorch._export_utils import (
    ENGINE_BYTES_ATTR,
    validate_engine_info,
)
from torch_tensorrt.executorch.serialization import (
    TensorRTBlobMetadata,
    TensorRTIOBinding,
    serialize_engine,
)

logger = logging.getLogger(__name__)

_BINDING_DELIM = "%"

_warned_engine_copy = False


def _warn_engine_copy() -> None:
    """Warn once that preprocess copies an engine instead of reusing the export's bytes.

    The export stages each engine as a tensor that remembers its ``bytes``
    (``engine_bytes_tensor``); a ``detach()`` or ``state_dict()`` along the way drops
    that, and the copy here is then a second host copy of the engine during the save.
    """
    global _warned_engine_copy
    if not _warned_engine_copy:
        _warned_engine_copy = True
        logger.warning(
            "TensorRTBackend.preprocess: an engine tensor no longer carries the bytes it "
            "was staged from (%s), so the engine is copied once more and the save holds an "
            "extra host copy of it.",
            ENGINE_BYTES_ATTR,
        )


# CompileSpec key naming the aliased outputs a delegate deliberately does not
# carry. Its value is the JSON list of those engine output binding names (see
# _serialize_elided_output_names), NOT a bare flag: only the aliased outputs
# backed by a registered buffer are elided, so the backend must exempt exactly
# those and still reject a delegate that dropped any other binding. export()
# appends a method-wide instance to signal the opt-in; TensorRTPartitioner strips
# that one and re-derives the per-engine value it puts on each delegate's
# DelegationSpec, the only channel that reaches preprocess (see
# TensorRTPartitioner._partition_elided_output_names). Without it a delegate
# short of its aliased outputs is a bug, not a zero-copy program, and stays an
# error.
ZERO_COPY_KV_COMPILE_SPEC_KEY = "zero_copy_kv"

# CompileSpec key naming the ExecuTorch data file (.ptd) that receives each engine of the
# method, so the .pte keeps only the engine's key. The value is the file name without the
# .ptd extension. Absent, every engine is stored in the .pte.
EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY = "external_engine_data"


def _schema_name(target: Any) -> str:
    """Return the qualified op schema name for an OpOverload or EdgeOpOverload."""
    if hasattr(target, "_schema"):
        return str(target._schema.name)
    return ""


_ENGINE_OP_SCHEMA_NAMES = (
    "tensorrt::execute_engine",
    "tensorrt::no_op_placeholder_for_execute_engine",
)


def _get_engine_nodes_in(nodes: Any) -> List[Any]:
    """Return the TRT engine nodes in an iterable of FX nodes (graph or partition)."""
    return [
        node
        for node in nodes
        if node.op == "call_function"
        and _schema_name(node.target) in _ENGINE_OP_SCHEMA_NAMES
    ]


def _get_engine_nodes_from_edge_program(edge_program: ExportedProgram) -> List[Any]:
    """Return all TRT engine nodes found in a lowered ExecuTorch partition."""
    return _get_engine_nodes_in(edge_program.graph_module.graph.nodes)


def _get_single_engine_node(edge_program: ExportedProgram) -> Any:
    """Return the partition's one TRT engine node, or raise if not exactly one."""
    engine_nodes = _get_engine_nodes_from_edge_program(edge_program)
    if len(engine_nodes) != 1:
        raise RuntimeError(
            "TensorRT ExecuTorch backend expects exactly 1 engine node per "
            f"partition, found {len(engine_nodes)}."
        )
    return engine_nodes[0]


def _get_engine_info_from_edge_program(edge_program: ExportedProgram) -> List[Any]:
    """Extract engine info (list of strings/bytes) from the partition's TRT node.

    Handles two cases:
    - no_op_placeholder_for_execute_engine: engine info is embedded directly as
      string args (args[1:]) — used when _replace_execute_engine_for_executorch
      converted the graph before to_edge_transform_and_lower.
    - execute_engine: engine info is read off the ScriptObject through
      :func:`get_engine_info_from_state` — fallback for graphs not yet converted.

    Uses schema name comparison (not object identity) so it works for both
    OpOverload and EdgeOpOverload targets.
    """
    return _get_engine_info_for_node(
        edge_program, _get_single_engine_node(edge_program)
    )


def _get_engine_info_for_node(
    edge_program: ExportedProgram, node: torch.fx.Node, *, metadata_only: bool = False
) -> List[Any]:
    # Engine-info extraction for a single TRT node; callable per-partition so a
    # coalesced multi-engine graph can resolve each engine without the
    # whole-program "exactly 1 engine" assumption.
    #
    # metadata_only is forwarded verbatim to get_engine_info_from_state; its docstring
    # states what that flag costs and which slot it leaves unreadable.
    gm = edge_program.graph_module
    name = _schema_name(node.target)

    if name == "tensorrt::no_op_placeholder_for_execute_engine":
        engine_info = list(node.args[1:])
        # ENGINE_IDX slot is either a `get_attr` FX node (when this runs
        # before constant-lifting) or a `placeholder` FX node (after
        # ExecuTorch's lifter rewrote the get_attr into a graph input
        # referencing the buffer). Resolve both shapes to the raw uint8
        # tensor so the rest of the backend can stay engine-format
        # agnostic.
        engine_slot = engine_info[ENGINE_IDX]
        if isinstance(engine_slot, torch.fx.Node):
            engine_tensor = None
            if engine_slot.op == "get_attr":
                engine_tensor = getattr(gm, engine_slot.target, None)
            elif engine_slot.op == "placeholder":
                # The lifter mangles the placeholder name (e.g.
                # "b__trt_engine_0" with a "b_" buffer prefix). The
                # canonical attribute target lives in
                # graph_signature.input_specs[i].target.
                target = engine_slot.target
                sig = getattr(edge_program, "graph_signature", None)
                if sig is not None:
                    for ispec in sig.input_specs:
                        arg = getattr(ispec, "arg", None)
                        if (
                            arg is not None
                            and getattr(arg, "name", None) == engine_slot.name
                        ):
                            target = ispec.target or target
                            break
                state_dict = getattr(edge_program, "state_dict", {}) or {}
                constants = getattr(edge_program, "constants", {}) or {}
                # Explicit None-check: `state_dict.get(target) or ...`
                # would call `bool(tensor)`, which raises
                # "Boolean value of Tensor with more than one element
                # is ambiguous" for any multi-element engine tensor.
                engine_tensor = state_dict.get(target)
                if engine_tensor is None:
                    engine_tensor = constants.get(target)
            else:
                raise RuntimeError(
                    f"no_op_placeholder node '{node.name}': unexpected engine "
                    f"slot op '{engine_slot.op}' (target={engine_slot.target})"
                )
            if engine_tensor is None:
                raise RuntimeError(
                    f"no_op_placeholder node '{node.name}': engine slot "
                    f"'{engine_slot.target}' (op={engine_slot.op}) did not "
                    f"resolve to a tensor in gm, state_dict, or constants"
                )
            engine_info[ENGINE_IDX] = engine_tensor
        return engine_info

    engine_node = node.args[1]
    if engine_node.op == "get_attr":
        engine_obj = getattr(gm, engine_node.target, None)
        if engine_obj is None:
            raise RuntimeError(
                f"execute_engine node '{node.name}': get_attr target "
                f"'{engine_node.target}' not found on graph module"
            )
    elif engine_node.op == "placeholder":
        engine_obj = _resolve_lifted_custom_obj(edge_program, engine_node)
        if engine_obj is None:
            raise RuntimeError(
                f"execute_engine node '{node.name}': placeholder engine "
                f"'{engine_node.name}' did not resolve to a lifted custom-object "
                f"constant (available: "
                f"{sorted(getattr(edge_program, 'constants', {}) or {})})"
            )
    else:
        raise RuntimeError(
            f"execute_engine node '{node.name}': unexpected engine arg op "
            f"'{engine_node.op}'"
        )

    from torch_tensorrt.executorch._export_utils import get_engine_info_from_state

    state: List[Any] = get_engine_info_from_state(
        engine_obj, metadata_only=metadata_only
    )
    return state


def _validate_engine_info(engine_info: List[Any]) -> None:
    if len(engine_info) <= ENGINE_IDX:
        raise RuntimeError(
            "TensorRT ExecuTorch backend received incomplete engine "
            "serialization info."
        )
    validate_engine_info(engine_info)


def _split_binding_names(value: Any) -> List[str]:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return [name for name in str(value or "").split(_BINDING_DELIM) if name]


def _parse_device_id(value: Any) -> int:
    parts = str(value or "").split(_BINDING_DELIM)
    try:
        return int(parts[0])
    except (IndexError, ValueError):
        return 0


def _reorder_input_names_for_executorch(
    edge_program: ExportedProgram, engine_node: Any, input_names: List[str]
) -> List[str]:
    """Reorder TRT binding names into executorch_call_delegate argument order.

    The runtime binds positionally (``execute()`` arg ``i`` -> input_binding_names
    ``[i]``), but ExecuTorch fusion may permute the delegate placeholders relative
    to the TRT-submodule order that produced ``input_binding_names``. The names
    can't be matched (TRT names are semantic, lowered placeholders are generic
    ``arg_N``), so recover the permutation by node identity: the engine node's
    first arg lists its input nodes in binding order, so sort the names by each
    node's slot among the graph placeholders (its runtime delegate-arg position).

    Only inputs need this. Outputs are also bound positionally, but they are
    ``getitem(engine_node, idx)`` nodes whose index order equals the engine
    output-binding order, and that order survives lowering -- though not because
    the partition is mutation-free. With aliased-I/O (KV-cache) support a TensorRT
    partition *does* produce mutation outputs, and ``arrange_graph_outputs`` does
    move buffer-mutation outputs ahead of user outputs. It stays a no-op here
    because ``_keep_mutated_buffers_above_delegate`` (``partitioner.py``) strips
    the ``delegation_tag`` from mutated buffer placeholders, so they stay out of
    the delegate's state dict and constants; ExecuTorch's ``_get_new_signature``
    then records the mutation as a plain ``USER_OUTPUT`` rather than a
    ``BUFFER_MUTATION`` (it uses the latter only when the delegate itself consumes
    the buffer). The lowered submodule therefore has no mutation specs, so
    ``arrange_graph_outputs`` computes the identity permutation and the getitem
    indices still line up with the engine's output bindings.

    That guarantee is conditional, not structural: if a mutated buffer is ever
    tagged into a delegate its spec becomes ``BUFFER_MUTATION``, the delegate's
    outputs are permuted, and they would need the same node-identity reordering as
    the inputs below. ``_validate_output_binding_order`` checks that correspondence
    on every preprocess, so it would fail loudly rather than bind wrongly.
    """
    input_nodes = list(engine_node.args[0])
    if len(input_nodes) != len(input_names):
        raise ValueError(
            "TensorRT ExecuTorch backend: engine has "
            f"{len(input_names)} input binding names but {len(input_nodes)} "
            "engine input nodes; cannot establish a reliable binding order."
        )
    slot = {
        node: i
        for i, node in enumerate(
            n for n in edge_program.graph_module.graph.nodes if n.op == "placeholder"
        )
    }
    missing = [n for n in input_nodes if n not in slot]
    if missing:
        raise ValueError(
            "TensorRT ExecuTorch backend: engine inputs "
            f"{[n.name for n in missing]} are not delegate runtime placeholders; "
            "cannot determine their argument position."
        )
    order = sorted(range(len(input_nodes)), key=lambda i: slot[input_nodes[i]])
    return [input_names[i] for i in order]


def _validate_output_binding_order(
    edge_program: ExportedProgram,
    engine_node: Any,
    output_names: List[str],
    elidable_output_names: Optional[Container[str]] = None,
) -> None:
    """Check the delegate's outputs are the engine's output bindings, in order.

    The runtime binds output ``i`` to ``output_binding_names[i]``, and nothing
    downstream re-derives that correspondence: it holds because the partition's
    outputs are ``getitem(engine_node, i)`` in index order. A pass that reordered
    them -- ``arrange_graph_outputs`` moves buffer mutations ahead of user outputs,
    which only stays a no-op here while the mutated buffers are kept above the
    delegate -- would swap the names silently. Inputs cannot rely on position at
    all and recover their order by node identity in
    ``_reorder_input_names_for_executorch``.

    ``elidable_output_names`` names the bindings the delegate is *allowed* to
    have dropped, which zero-copy KV sets to exactly the aliased outputs export
    rewired to write in place: the engine's in-place write through the aliased
    input already is the buffer update, so no argument is passed for them. Pass
    ``None`` (the default) when elision was not asked for, and the delegate must
    carry every binding. This check does not require that set to cover the
    engine's whole ``aliased_io``; ``preprocess`` requires a non-empty one to,
    because the runtime can only take all of an engine's aliased outputs as
    elided or none of them.

    A delegate that dropped its aliased outputs because nothing declared them as
    mutations looks exactly like a zero-copy one, and the runtime reads elision off
    a single argument count, so it cannot tell them apart either. That is also why
    a partial drop stays an error: the count cannot express which bindings went.
    """
    elidable_names = elidable_output_names if elidable_output_names is not None else ()
    all_indices = list(range(len(output_names)))
    unaliased_indices = [
        i for i in all_indices if output_names[i] not in elidable_names
    ]

    output_node = next(
        node for node in edge_program.graph_module.graph.nodes if node.op == "output"
    )
    out_args = list(output_node.args[0])
    if not out_args:
        # Naming every binding elidable empties unaliased_indices too, so the
        # comparison below would match. That is the zero-output delegate
        # rewire_aliased_mutations_to_buffers raises about -- nothing reads it,
        # so a later graph-wide dead-code elimination can erase the computation.
        # The rewiring's guard runs before partitioning; this is the only one
        # left after lowering. The check is unconditional because a delegate with
        # no outputs is wrong however it got that way; only the remedy below is
        # about zero-copy.
        raise ValueError(
            "TensorRT ExecuTorch backend: the delegate has no outputs at all, "
            f"but the engine declares {len(output_names)} output binding(s). A "
            "delegate nothing reads is a pure node a later dead-code elimination "
            "can erase, taking the engine with it."
            + (
                " Every one of this engine's outputs was declared elidable, so "
                "nothing was left to thread out; export this method without "
                "zero_copy_kv."
                if elidable_output_names is not None and not unaliased_indices
                else ""
            )
        )
    # A single-output engine is returned directly rather than through a getitem,
    # and one binding has no order to get wrong. The same holds under elision
    # when exactly one binding is left unaliased.
    if len(out_args) == 1 and out_args[0] is engine_node:
        if len(all_indices) != 1 and len(unaliased_indices) != 1:
            remaining = (
                f", {len(unaliased_indices)} of them after eliding the in-place "
                "outputs"
                if unaliased_indices != all_indices
                else ""
            )
            raise ValueError(
                "TensorRT ExecuTorch backend: the delegate returns the engine node "
                f"directly but the engine declares {len(output_names)} output "
                f"bindings{remaining}; only a single-output engine can be returned "
                "unwrapped."
            )
        return
    indices: List[Any] = []
    for node in out_args:
        if (
            not isinstance(node, torch.fx.Node)
            or node.op != "call_function"
            or node.target is not operator.getitem
            or node.args[0] is not engine_node
        ):
            raise ValueError(
                "TensorRT ExecuTorch backend: delegate output "
                f"{getattr(node, 'name', node)!r} is not a getitem of the engine "
                "node; cannot establish a reliable output binding order."
            )
        indices.append(node.args[1])
    if indices not in (all_indices, unaliased_indices):
        expected = (
            f"{all_indices}, or {unaliased_indices} with the in-place outputs elided"
            if unaliased_indices != all_indices
            else f"{all_indices}"
        )
        # Outputs are missing and nothing exempted them. That is what an export
        # asking for zero_copy_kv looks like when the aliased-buffer mark did not
        # reach the partitioner, so no delegate was stamped and none is exempt --
        # a failure mode with no other symptom, hence naming it here.
        unexempted_drop = elidable_output_names is None and len(indices) < len(
            all_indices
        )
        raise ValueError(
            "TensorRT ExecuTorch backend: delegate outputs map to engine output "
            f"indices {indices}, expected {expected} -- the runtime binds each "
            "output it is given in binding order, so a permuted, incomplete, or "
            "partially elided output list would bind the wrong tensors."
            + (
                " No output was declared elidable for this delegate, so if the "
                "export asked for zero_copy_kv the aliased-buffer mark did not "
                "survive lowering."
                if unexempted_drop
                else ""
            )
        )


def _validate_io_dtypes(
    engine_node: Any, input_names: List[str], output_names: List[str]
) -> None:
    """Refuse an engine input or output whose program dtype TensorRT cannot bind.

    The engine then binds that tensor as another type, float32 for a float64
    input compiled without ``truncate_double``. The PyTorch runtime and the
    native delegate refuse such a tensor when the program runs; this refuses the
    program before it is saved. ``input_names`` is in engine binding order, the
    order of the engine node's input list.
    """
    output_vals = engine_node.meta.get("val")
    if not isinstance(output_vals, (list, tuple)):
        output_vals = [output_vals]
    io = [
        ("input", name, node.meta.get("val"))
        for name, node in zip(input_names, engine_node.args[0])
    ] + [("output", name, val) for name, val in zip(output_names, output_vals)]
    for kind, name, val in io:
        if not isinstance(val, torch.Tensor):
            continue
        try:
            dtype._from(val.dtype).to(tensorrt.DataType)
        except TypeError:
            raise ValueError(
                f"TensorRT ExecuTorch backend: engine {kind} '{name}' is "
                f"{val.dtype} in the program, but TensorRT has no binding type for "
                f"{val.dtype}, so the engine was built with another type and would "
                "misread the data."
                + (
                    " Compile with truncate_double=True to cast float64 to float32 "
                    "around the engine."
                    if val.dtype == torch.float64
                    else ""
                )
            ) from None


def _serialize_elided_output_names(names: Iterable[str]) -> bytes:
    """Encode the elided aliased-output binding names for the compile spec.

    JSON, not the ``%`` / ``@`` delimiters that separate ``engine_info``'s
    binding-name and aliased_io fields, so a binding name containing one of those
    cannot corrupt the record.
    """
    return json.dumps(sorted(set(names))).encode("utf-8")


def _elided_output_names(compile_specs: List[CompileSpec]) -> Optional[Set[str]]:
    """The aliased-output binding names export declared elidable, or ``None``.

    ``None`` when no zero-copy spec is present, which keeps a missing output an
    error: only a caller who asked for zero-copy may drop the aliased outputs,
    and then only exactly the ones export rewired to write in place.

    A spec built by hand rather than by ``TensorRTPartitioner`` may carry
    anything, so the value is type-checked and the decode is caught, and both
    raise naming this key. Without that a bare ``b"1"`` comes out as an
    unattributed ``TypeError``, and -- the quieter one -- a JSON *string*
    decodes into a set of its own characters, exempting every one-character
    binding name and not the real one.

    ``_zero_copy._delegate_elided_output_names`` reads the same key on the same
    spec and takes the same shapes of value. It differs in what it does with the
    rest: where this raises, it returns the empty set, because for it an
    undecodable spec merely weakens a cross-check while here it leaves the
    backend unable to say which outputs may be missing. The one value the two
    read differently is bytes that are not valid UTF-8, replaced here and
    refused there by ``json.loads``.
    """
    for spec in compile_specs:
        if getattr(spec, "key", None) != ZERO_COPY_KV_COMPILE_SPEC_KEY:
            continue
        value = spec.value
        if not isinstance(value, (str, bytes, bytearray)):
            raise ValueError(
                "TensorRT ExecuTorch backend: compile spec "
                f"'{ZERO_COPY_KV_COMPILE_SPEC_KEY}' must hold a JSON list of "
                f"engine output binding names, not {type(value).__name__}. It is "
                "written by TensorRTPartitioner; a hand-built spec has to match."
            )
        if isinstance(value, (bytes, bytearray)):
            value = bytes(value).decode("utf-8", "replace")
        try:
            names = json.loads(value)
        except ValueError as e:
            raise ValueError(
                "TensorRT ExecuTorch backend: compile spec "
                f"'{ZERO_COPY_KV_COMPILE_SPEC_KEY}' does not decode as JSON "
                f"({e}). It holds a JSON list of engine output binding names, "
                "written by TensorRTPartitioner."
            ) from e
        if not isinstance(names, list):
            raise ValueError(
                "TensorRT ExecuTorch backend: compile spec "
                f"'{ZERO_COPY_KV_COMPILE_SPEC_KEY}' decoded to "
                f"{type(names).__name__}, not a list of engine output binding "
                "names. A JSON string would decode into its own characters and "
                "exempt every one-character binding name."
            )
        return {str(name) for name in names}
    return None


def _external_engine_tag(compile_specs: List[CompileSpec]) -> Optional[str]:
    """The .ptd file name, without the extension, that engines go to, or ``None``."""
    from torch_tensorrt.executorch.partitioner import normalize_external_engine_data

    tags = [
        spec.value
        for spec in compile_specs
        if getattr(spec, "key", None) == EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY
    ]
    if not tags:
        return None
    if len(tags) > 1:
        raise ValueError(
            "TensorRT ExecuTorch backend: compile spec "
            f"'{EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY}' must appear at most once."
        )
    value = tags[0]
    if not isinstance(value, (bytes, bytearray)):
        raise ValueError(
            "TensorRT ExecuTorch backend: compile spec "
            f"'{EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY}' must hold the file name as UTF-8 "
            f"bytes, not {type(value).__name__}."
        )
    try:
        tag = bytes(value).decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(
            "TensorRT ExecuTorch backend: compile spec "
            f"'{EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY}' is not valid UTF-8: {value!r}."
        ) from e
    normalize_external_engine_data(tag)
    return tag


def _get_str(engine_info: List[Any], index: int, default: str = "") -> str:
    if index < 0 or index >= len(engine_info):
        return default
    value = engine_info[index]
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class _TensorRTBackendImplementation:
    """Backend that serializes TensorRT engines for the native ExecuTorch runtime.

    The partition contains a single execute_engine node; we extract the engine
    and metadata, store the engine as named data (in the .pte, or with
    external_engine_data in a .ptd file), and encode its key and the metadata as a
    standalone blob. The C++ runtime
    backend parses that blob directly without the legacy Torch-TensorRT C++ runtime.
    """

    @classmethod
    def copy_exported_program_for_preprocess(
        cls, edge_program: ExportedProgram, compile_specs: List[CompileSpec]
    ) -> ExportedProgram:
        # The default deep copy also copies the engine tensor, which can be several
        # gigabytes. preprocess only reads tensors, so share them and copy the rest.
        tensor_memo = {
            id(tensor): tensor
            for values in (edge_program.state_dict, edge_program.constants)
            for tensor in values.values()
            if isinstance(tensor, torch.Tensor)
        }
        return copy.deepcopy(edge_program, tensor_memo)

    engine_family = "tensorrt"

    @classmethod
    def preprocess(
        cls,
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:
        active_family = getattr(tensorrt, "_package_name", "tensorrt")
        if active_family != cls.engine_family:
            raise ValueError(
                f"{cls.__name__} requires {cls.engine_family}, but the active compiler uses {active_family}"
            )
        engine_node = _get_single_engine_node(edge_program)
        engine_info = _get_engine_info_for_node(edge_program, engine_node)
        engine_info = list(engine_info)
        _validate_engine_info(engine_info)
        serialized_engine = engine_info[ENGINE_IDX]
        # ExecuTorch writes named data only from `bytes`, and an engine can be several
        # gigabytes, so reuse the `bytes` the export staged the engine from
        # (engine_bytes_tensor) and copy only a tensor that did not come from one.
        # An engine still in its file (compile_and_save) is streamed from the file into
        # the .pte, never read into memory.
        engine_file = get_offloaded_engine_path(serialized_engine)
        engine_bytes = getattr(serialized_engine, ENGINE_BYTES_ATTR, None)
        if engine_file is None and not isinstance(engine_bytes, bytes):
            if isinstance(serialized_engine, torch.Tensor):
                _warn_engine_copy()
                # `bytes(storage)` looks equivalent but iterates element by element in
                # Python, about two seconds per megabyte, and returns the whole backing
                # allocation rather than the tensor's own extent. `.view(torch.uint8)`
                # keeps `.numpy()` from rejecting a dtype it has no equivalent for.
                engine_bytes = (
                    serialized_engine.cpu()
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
            else:
                engine_bytes = bytes(serialized_engine)
        engine_input_names = _split_binding_names(
            _get_str(engine_info, INPUT_BINDING_NAMES_IDX)
        )
        input_names = _reorder_input_names_for_executorch(
            edge_program, engine_node, engine_input_names
        )
        output_names = _split_binding_names(
            _get_str(engine_info, OUTPUT_BINDING_NAMES_IDX)
        )
        _validate_io_dtypes(engine_node, engine_input_names, output_names)
        elidable_output_names = _elided_output_names(compile_specs)
        _validate_output_binding_order(
            edge_program,
            engine_node,
            output_names,
            elidable_output_names,
        )
        io_bindings = [
            TensorRTIOBinding(name=name, is_input=True) for name in input_names
        ] + [TensorRTIOBinding(name=name, is_input=False) for name in output_names]

        # Carry the KV-cache / user aliasing (out->in, kind) into the blob so the
        # C++ backend binds each aliased output to its aliased input's tensor
        # (in-place) and reflects the update back into the delegate output.
        aliased_io = deserialize_aliased_io(_get_str(engine_info, ALIASED_IO_IDX))
        if elidable_output_names and set(elidable_output_names) != set(aliased_io):
            raise ValueError(
                "TensorRT ExecuTorch backend: engine "
                f"'{engine_node.name}' aliases the outputs {sorted(aliased_io)}, "
                f"but only {sorted(elidable_output_names)} of them are elided -- "
                "dropped from the delegate's arguments, because the engine's "
                "in-place write through the aliased input already is that "
                "output. Partial elision is not expressible by the runtime: it "
                "takes the aliased outputs as elided only when the argument "
                "count is short by the engine's whole aliased-output count, so a "
                "delegate short of only some of them reads as not elided at all "
                "and every execute() fails with an argument-count error. An "
                "output is elided when export rewired a buffer mutation to write "
                "it in place, so this engine mixes such a buffer with an aliased "
                "input that is not one -- a plain input, say. Export this method "
                "without zero_copy_kv, or keep every aliased input of this engine "
                "a mutated buffer."
            )

        engine_data: Any
        if engine_file is not None:
            # compile_and_save deletes the file after the save, so the data can own it, which lets
            # a consuming write move the engine into the program instead of copying it.
            engine_data = FileBackedData(engine_file, cleanup=True)
            engine_data_sha256 = engine_data.sha256()
        else:
            assert isinstance(engine_bytes, bytes)
            engine_data = engine_bytes
            engine_data_sha256 = hashlib.sha256(engine_bytes).digest()
        metadata = TensorRTBlobMetadata(
            io_bindings=io_bindings,
            aliased_io=aliased_io,
            hardware_compatible=_get_str(engine_info, HW_COMPATIBLE_IDX) == "1",
            device_id=_parse_device_id(engine_info[DEVICE_IDX]),
            serialized_metadata=_get_str(engine_info, SERIALIZED_METADATA_IDX),
            target_platform=_get_str(engine_info, TARGET_PLATFORM_IDX),
            tensorrt_version=tensorrt.__version__,
            engine_family=cls.engine_family,
            # Content-keyed, so identical engines in different methods share one
            # entry and different engines can never collide on a key.
            engine_key="tensorrt_engine_" + engine_data_sha256.hex(),
        )
        # The engine goes to named data by reference and is streamed into the .pte, or
        # into <external_engine_data>.ptd when set, so the delegate blob holds only the
        # header and metadata.
        named_data = NamedDataStore()
        named_data.add_named_data(
            metadata.engine_key,
            engine_data,
            alignment=16,
            external_tag=_external_engine_tag(compile_specs),
        )
        return PreprocessResult(
            processed_bytes=serialize_engine(b"", metadata),
            data_store_output=named_data.get_named_data_store_output(),
        )


@final
class TensorRTBackend(_TensorRTBackendImplementation, BackendDetails):  # type: ignore[misc]
    """Serialize standard TensorRT engines for the native TensorRT delegate."""


@final
class TensorRTRTXBackend(_TensorRTBackendImplementation, BackendDetails):  # type: ignore[misc]
    """Serialize TensorRT-RTX engines for the distinct native RTX delegate."""

    engine_family = "tensorrt_rtx"


def get_backend_id() -> str:
    """Select the delegate matching the TensorRT package used by the compiler."""
    return str(
        TensorRTRTXBackend.__name__
        if getattr(tensorrt, "_package_name", "tensorrt") == "tensorrt_rtx"
        else TensorRTBackend.__name__
    )
