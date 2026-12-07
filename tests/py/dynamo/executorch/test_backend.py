# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import ast
import base64
import operator
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

executorch = pytest.importorskip("executorch.exir")

import tensorrt  # noqa: E402
import torch  # noqa: E402
from executorch.exir.backend.compile_spec_schema import CompileSpec  # noqa: E402
from torch.export.graph_signature import InputKind  # noqa: E402
from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (  # noqa: E402
    ALIASED_IO_IDX,
    DEVICE_IDX,
    ENGINE_IDX,
    INPUT_BINDING_NAMES_IDX,
    OUTPUT_BINDING_NAMES_IDX,
    REQUIRES_OUTPUT_ALLOCATOR_IDX,
    SERIALIZATION_LEN,
    SERIALIZED_METADATA_IDX,
)
from torch_tensorrt.executorch.backend import (  # noqa: E402
    TensorRTBackend,
    _get_engine_info_from_edge_program,
)
from torch_tensorrt.executorch.serialization import (  # noqa: E402
    TENSORRT_MAGIC,
    TENSORRT_MAGIC_NAMED_ENGINE,
    deserialize_engine,
)


@pytest.fixture(autouse=True)
def standard_preprocess_fixtures(monkeypatch):
    # These unit fixtures construct standard TensorRT envelopes without compiling
    # engines. Keep that independent of the installed SDK; the explicit RTX cases
    # below select RTX and check its distinct envelope and cross-family rejection.
    monkeypatch.setattr(tensorrt, "_package_name", "tensorrt")


class _SchemaTarget:
    """Callable stand-in for a tensorrt:: op overload carrying a `_schema`.

    fx `call_function` requires a callable target; the backend only reads
    `target._schema.name`, so a no-op callable with the schema attribute is
    enough to build a realistic engine node in a real fx graph.
    """

    def __init__(self, name):
        self._schema = SimpleNamespace(name=name)
        self.__name__ = name.replace("::", "_")

    def __call__(self, *args, **kwargs):  # pragma: no cover - never executed
        raise AssertionError("engine op target is not meant to be called")


_ENGINE_OP = _SchemaTarget("tensorrt::no_op_placeholder_for_execute_engine")


def _build_edge_program(
    engine_info,
    input_names=("x",),
    binding_order=None,
):
    """Construct a real fx-graph-backed edge program for the backend.

    The engine node's first arg is the ordered list of input placeholder NODES
    (mirroring torch_tensorrt's inline_trt_modules), in `binding_order`, i.e. the
    TRT binding order. The graph placeholders themselves are laid out in
    `input_names` order, i.e. the fusion-arranged runtime arg order. The backend
    must recover the permutation from node identity, not from names.

    A bare `torch.fx.Graph` (not a GraphModule) is used so the nodes carry real
    fx identity (which is what the reorder logic keys on) without triggering
    GraphModule codegen of the fake engine op / raw engine tensor.
    """
    if binding_order is None:
        binding_order = tuple(input_names)

    graph = torch.fx.Graph()
    placeholders = {name: graph.placeholder(name) for name in input_names}
    engine_inputs = [placeholders[name] for name in binding_order]
    engine_node = graph.call_function(
        _ENGINE_OP,
        (engine_inputs, *engine_info),
    )
    # A multi-output engine is consumed through one getitem per output binding, in
    # index order; a single-output engine is returned unwrapped.
    out_names = [n for n in str(engine_info[OUTPUT_BINDING_NAMES_IDX]).split("%") if n]
    if len(out_names) > 1:
        graph.output(
            tuple(
                graph.call_function(operator.getitem, (engine_node, i))
                for i in range(len(out_names))
            )
        )
    else:
        graph.output((engine_node,))

    graph_signature = SimpleNamespace(
        input_specs=[
            SimpleNamespace(kind=InputKind.USER_INPUT, arg=SimpleNamespace(name=name))
            for name in input_names
        ]
    )
    return SimpleNamespace(
        graph_module=SimpleNamespace(graph=graph),
        graph_signature=graph_signature,
        constants={},
    )


def _make_multi_engine_program(engine_info):
    """An edge program whose graph contains two engine nodes (invalid)."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    n1 = graph.call_function(_ENGINE_OP, ([x], *engine_info))
    n2 = graph.call_function(_ENGINE_OP, ([x], *engine_info))
    graph.output((n1, n2))
    return SimpleNamespace(
        graph_module=SimpleNamespace(graph=graph),
        graph_signature=SimpleNamespace(
            input_specs=[
                SimpleNamespace(
                    kind=InputKind.USER_INPUT, arg=SimpleNamespace(name="x")
                )
            ]
        ),
        constants={},
    )


def _engine_tensor(payload: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8)


def _named_engine(result: Any) -> bytes:
    """The engine a preprocess result stores as named data; its blob holds none."""
    blob_engine, metadata = deserialize_engine(result.processed_bytes)
    assert blob_engine == b""
    store = result.data_store_output
    return store.buffers[store.pte_data[metadata.engine_key].buffer_index]


@pytest.mark.unit
def test_no_op_placeholder_schema_matches_serialized_engine_layout():
    meta_ops_path = (
        Path(__file__).parents[4]
        / "py/torch_tensorrt/dynamo/runtime/meta_ops/register_meta_ops.py"
    )
    module = ast.parse(meta_ops_path.read_text())
    signatures = {
        node.name: [arg.arg for arg in node.args.args]
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "no_op_placeholder_for_execute_engine",
            "fake_no_op_placeholder_for_execute_engine",
        }
    }

    expected_arg_count = SERIALIZATION_LEN + 1
    for args in signatures.values():
        assert len(args) == expected_arg_count
        assert args[ALIASED_IO_IDX + 1] == "serialized_aliased_io"
    assert len(signatures) == 2
    assert len({tuple(args) for args in signatures.values()}) == 1


@pytest.mark.unit
def test_get_engine_info_rejects_multiple_engine_nodes():
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine")
    edge_program = _make_multi_engine_program(engine_info)

    with pytest.raises(RuntimeError, match="exactly 1 engine node"):
        _get_engine_info_from_edge_program(edge_program)


@pytest.mark.unit
def test_preprocess_rejects_output_allocator():
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine")
    engine_info[REQUIRES_OUTPUT_ALLOCATOR_IDX] = "1"
    edge_program = _build_edge_program(engine_info)

    with pytest.raises(RuntimeError, match="output allocator"):
        TensorRTBackend.preprocess(edge_program, [])


@pytest.mark.unit
def test_preprocess_rejects_an_engine_with_a_pytorch_plugin():
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine")
    engine_info[SERIALIZED_METADATA_IDX] = base64.b64encode(
        pickle.dumps({"pytorch_plugin_ops": ["aten.index_put.default"]})
    ).decode("utf-8")
    edge_program = _build_edge_program(engine_info)

    with pytest.raises(RuntimeError, match="runs aten.index_put.default with TensorRT"):
        TensorRTBackend.preprocess(edge_program, [])


@pytest.mark.unit
def test_preprocess_rejects_an_engine_saved_without_the_plugin_mark():
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine")
    engine_info[SERIALIZED_METADATA_IDX] = base64.b64encode(
        pickle.dumps({"num_user_outputs": 1})
    ).decode("utf-8")
    edge_program = _build_edge_program(engine_info)

    with pytest.raises(RuntimeError, match="older Torch-TensorRT"):
        TensorRTBackend.preprocess(edge_program, [])


@pytest.mark.unit
def test_preprocess_serializes_engine_blob():
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[DEVICE_IDX] = "2%8%0%0%GPU"
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "y"
    edge_program = _build_edge_program(engine_info)

    result = TensorRTBackend.preprocess(edge_program, [])

    assert isinstance(result.processed_bytes, bytes)
    assert result.processed_bytes[:4] == TENSORRT_MAGIC_NAMED_ENGINE
    assert _named_engine(result) == b"engine-bytes"
    _, metadata = deserialize_engine(result.processed_bytes)
    assert metadata.device_id == 2
    assert metadata.tensorrt_version == tensorrt.__version__
    assert [binding.name for binding in metadata.io_bindings] == ["x", "y"]
    assert [binding.is_input for binding in metadata.io_bindings] == [True, False]


@pytest.mark.unit
def test_preprocess_serializes_only_the_engine_tensors_extent():
    # A tensor that views part of a larger buffer. Serializing the whole storage
    # instead of the tensor's own extent pads the engine with the trailing bytes.
    payload = b"engine-bytes"
    backing = torch.frombuffer(bytearray(payload + b"TRAILING"), dtype=torch.uint8)
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = backing[: len(payload)]
    engine_info[DEVICE_IDX] = "0%8%0%0%GPU"
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "y"
    edge_program = _build_edge_program(engine_info)

    result = TensorRTBackend.preprocess(edge_program, [])

    assert _named_engine(result) == payload


@pytest.mark.unit
def test_preprocess_copy_shares_tensors_and_copies_the_graph():
    # The engine reaches preprocess as a state-dict tensor, so copying every
    # tensor before preprocess would hold a second copy of a multi-gigabyte engine.
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("engine", torch.arange(16, dtype=torch.uint8))

        def forward(self, x):
            return x + self.engine.sum()

    program = torch.export.export(Module(), (torch.ones(2),), strict=True)

    copied = TensorRTBackend.copy_exported_program_for_preprocess(program, [])

    assert copied.state_dict["engine"] is program.state_dict["engine"]
    assert copied.state_dict is not program.state_dict
    assert copied.graph_module is not program.graph_module


@pytest.mark.unit
def test_preprocess_hands_the_staged_engine_bytes_to_named_data_without_copying():
    # An engine can be several gigabytes. The export stages it as a view of the
    # module's own bytes, and the .pte is written from named data by reference, so
    # the same object must come out the other end -- any copy is a whole engine more.
    from torch_tensorrt.executorch._export_utils import engine_bytes_tensor

    payload = b"engine-bytes"
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = engine_bytes_tensor(payload)
    engine_info[DEVICE_IDX] = "0%8%0%0%GPU"
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "y"
    edge_program = _build_edge_program(engine_info)

    result = TensorRTBackend.preprocess(edge_program, [])

    assert _named_engine(result) is payload


@pytest.mark.unit
def test_preprocess_warns_once_when_it_has_to_copy_an_engine(monkeypatch, caplog):
    # A tensor that lost the staged bytes (a detach() or state_dict() drops the
    # attribute) still saves, but costs a second host copy of the engine: say so once.
    import logging

    from torch_tensorrt.executorch import backend as backend_module

    monkeypatch.setattr(backend_module, "_warned_engine_copy", False)
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[DEVICE_IDX] = "0%8%0%0%GPU"
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "y"
    with caplog.at_level(logging.WARNING, logger=backend_module.__name__):
        for _ in range(2):
            result = TensorRTBackend.preprocess(_build_edge_program(engine_info), [])
    assert _named_engine(result) == b"engine-bytes"
    assert caplog.text.count("no longer carries the bytes") == 1


@pytest.mark.unit
def test_preprocess_single_input_is_identity():
    # Single-input engines have zero ordering ambiguity: the one binding maps to
    # the one placeholder regardless of name (TRT name may be semantic, the
    # runtime placeholder generic). Must never reorder or reject.
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "pixel_values"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"
    # Graph placeholder is generic ("arg_0"); the binding name differs entirely.
    edge_program = _build_edge_program(engine_info, input_names=("arg_0",))

    _, metadata = deserialize_engine(
        TensorRTBackend.preprocess(edge_program, []).processed_bytes
    )
    assert [binding.name for binding in metadata.io_bindings] == [
        "pixel_values",
        "out",
    ]


@pytest.mark.unit
def test_preprocess_reorders_by_node_identity_not_name():
    # TRT binding order is [second, first]; the engine node feeds those input
    # placeholders in that order. The graph lays the placeholders out as
    # [first, second] (the runtime delegate arg order). The backend must emit
    # the binding names permuted to runtime order: [first, second].
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "second%first"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"
    edge_program = _build_edge_program(
        engine_info,
        input_names=("first", "second"),
        binding_order=("second", "first"),
    )

    _, metadata = deserialize_engine(
        TensorRTBackend.preprocess(edge_program, []).processed_bytes
    )
    assert [binding.name for binding in metadata.io_bindings] == [
        "first",
        "second",
        "out",
    ]
    assert [binding.is_input for binding in metadata.io_bindings] == [
        True,
        True,
        False,
    ]


@pytest.mark.unit
def test_preprocess_generic_names_multi_input_permutation():
    # Realistic lowered case: TRT names are semantic, runtime placeholders are
    # generic arg_N and DO NOT match the TRT names. Reorder must still work via
    # node identity. Binding order [timesteps, prefix, x]; graph placeholder
    # (runtime) order is [arg_0=x, arg_1=timesteps, arg_2=prefix].
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "timesteps%prefix%x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"
    # runtime placeholder order:      arg_0, arg_1,     arg_2
    # semantic meaning of each:       x,     timesteps, prefix
    # engine feeds bindings in order: timesteps(arg_1), prefix(arg_2), x(arg_0)
    edge_program = _build_edge_program(
        engine_info,
        input_names=("arg_0", "arg_1", "arg_2"),
        binding_order=("arg_1", "arg_2", "arg_0"),
    )

    _, metadata = deserialize_engine(
        TensorRTBackend.preprocess(edge_program, []).processed_bytes
    )
    # Binding names are carried with their node; sorted by runtime slot the
    # result is [name-fed-by-arg_0, name-fed-by-arg_1, name-fed-by-arg_2] =
    # [x, timesteps, prefix].
    assert [binding.name for binding in metadata.io_bindings] == [
        "x",
        "timesteps",
        "prefix",
        "out",
    ]


@pytest.mark.unit
def test_preprocess_rejects_binding_count_mismatch():
    # Defensive invariant: number of binding names must equal number of engine
    # input nodes. Two names but one node -> refuse rather than corrupt.
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "a%b"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"
    edge_program = _build_edge_program(engine_info, input_names=("arg_0",))

    with pytest.raises(ValueError, match="input binding names"):
        TensorRTBackend.preprocess(edge_program, [])


@pytest.mark.unit
def test_preprocess_rejects_non_placeholder_engine_input():
    # Defensive invariant: every engine input must be a delegate runtime
    # placeholder (activation input); weights are baked into the engine blob.
    # If an engine input is not a placeholder, its runtime arg slot is unknown,
    # so refuse rather than emit a binding in the wrong order.
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "a%b"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"

    graph = torch.fx.Graph()
    p = graph.placeholder("arg_0")
    # Second engine input is a get_attr node, not a placeholder.
    attr = graph.get_attr("some_const")
    engine_node = graph.call_function(_ENGINE_OP, ([p, attr], *engine_info))
    graph.output((engine_node,))
    edge_program = SimpleNamespace(
        graph_module=SimpleNamespace(graph=graph),
        graph_signature=SimpleNamespace(
            input_specs=[
                SimpleNamespace(
                    kind=InputKind.USER_INPUT, arg=SimpleNamespace(name="arg_0")
                )
            ]
        ),
        constants={},
    )

    with pytest.raises(ValueError, match="not delegate runtime placeholders"):
        TensorRTBackend.preprocess(edge_program, [])


def _typed_edge_program(input_dtype, output_dtype):
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out"
    edge_program = _build_edge_program(engine_info)
    for node in edge_program.graph_module.graph.nodes:
        if node.op == "placeholder":
            node.meta["val"] = torch.empty(3, dtype=input_dtype)
        elif node.op == "call_function":
            node.meta["val"] = [torch.empty(3, dtype=output_dtype)]
    return edge_program


@pytest.mark.unit
@pytest.mark.parametrize(
    "input_dtype, output_dtype, message",
    [
        (torch.float32, torch.float64, "engine output 'out' is torch.float64"),
        (torch.int16, torch.float32, "engine input 'x' is torch.int16"),
    ],
)
def test_preprocess_rejects_a_dtype_tensorrt_cannot_bind(
    input_dtype, output_dtype, message
):
    # TensorRT bound such a tensor as another type, so the native runtime would
    # read the program's buffer as that type and return garbage.
    edge_program = _typed_edge_program(input_dtype, output_dtype)

    with pytest.raises(ValueError, match=message) as excinfo:
        TensorRTBackend.preprocess(edge_program, [])
    assert ("truncate_double=True" in str(excinfo.value)) == (
        torch.float64 in (input_dtype, output_dtype)
    )


@pytest.mark.unit
def test_preprocess_preserves_output_binding_order():
    # Outputs are bound positionally by the runtime too, but their order is
    # stable by construction (getitem index order == engine output-binding
    # order), so preprocess must pass output names through unchanged, after the
    # (reordered) inputs.
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "out0%out1%out2"
    edge_program = _build_edge_program(engine_info, input_names=("x",))

    _, metadata = deserialize_engine(
        TensorRTBackend.preprocess(edge_program, []).processed_bytes
    )
    assert [binding.name for binding in metadata.io_bindings] == [
        "x",
        "out0",
        "out1",
        "out2",
    ]
    assert [binding.is_input for binding in metadata.io_bindings] == [
        True,
        False,
        False,
        False,
    ]


def _engine_partition(output_indices):
    """A one-engine partition whose graph outputs are getitem(engine, i) for each i
    in `output_indices`, in that order."""
    g = torch.fx.Graph()
    x = g.placeholder("x")
    engine = g.call_function(
        torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default, ([x],)
    )
    g.output(
        tuple(g.call_function(operator.getitem, (engine, i)) for i in output_indices)
    )
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    return SimpleNamespace(graph_module=gm), engine


@pytest.mark.unit
def test_validate_output_binding_order_accepts_index_order():
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0, 1, 2])
    _validate_output_binding_order(ep, engine, ["out0", "out1", "out2"])


@pytest.mark.unit
def test_validate_output_binding_order_rejects_permuted_outputs():
    """The runtime binds output i to output_binding_names[i]. A pass that moved a
    mutation output ahead of the user outputs would rename them silently."""
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([2, 0, 1])
    with pytest.raises(ValueError, match="engine output indices"):
        _validate_output_binding_order(ep, engine, ["out0", "out1", "out2"])


@pytest.mark.unit
def test_validate_output_binding_order_rejects_dropped_output():
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0, 1])
    with pytest.raises(ValueError, match="engine output indices"):
        _validate_output_binding_order(ep, engine, ["out0", "out1", "out2"])


@pytest.mark.unit
def test_validate_output_binding_order_accepts_unwrapped_single_output():
    """A single-output engine is returned directly, not through a getitem."""
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    g = torch.fx.Graph()
    x = g.placeholder("x")
    engine = g.call_function(
        torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default, ([x],)
    )
    g.output((engine,))
    ep = SimpleNamespace(graph_module=torch.fx.GraphModule(torch.nn.Module(), g))
    _validate_output_binding_order(ep, engine, ["out"])


@pytest.mark.unit
def test_validate_output_binding_order_accepts_elided_aliased_outputs():
    """Zero-copy KV drops the in-place outputs from the delegate entirely.

    The engine still declares them as bindings -- the runtime binds them to
    their aliased input's tensor -- but no delegate argument is passed for them.
    """
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0])
    _validate_output_binding_order(ep, engine, ["out0", "kv0", "kv1"], {"kv0", "kv1"})


@pytest.mark.unit
def test_validate_output_binding_order_rejects_elision_that_was_not_requested():
    """The same graph is a bug unless the caller asked for zero-copy.

    Aliased outputs missing because nothing declared them as buffer mutations
    look identical to aliased outputs deliberately elided, here and at runtime.
    So the default stays strict and only an explicit opt-in relaxes it.

    It is also the shape a zero-copy export produces when the aliased-buffer mark
    never reaches the partitioner: nothing is stamped, so nothing is exempt. The
    message names the feature, because that failure has no other symptom.
    """
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0])
    with pytest.raises(ValueError, match="engine output indices") as excinfo:
        _validate_output_binding_order(ep, engine, ["out0", "kv0", "kv1"])
    assert "zero_copy_kv" in str(excinfo.value)


@pytest.mark.unit
def test_validate_output_binding_order_still_accepts_aliased_outputs_threaded():
    """Naming a binding elidable permits the drop, it does not require it: a
    delegate that still carries every aliased output is accepted too."""
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0, 1, 2])
    _validate_output_binding_order(ep, engine, ["out0", "kv0", "kv1"], {"kv0", "kv1"})


@pytest.mark.unit
def test_validate_output_binding_order_rejects_partially_elided_outputs():
    """Half-elision is a lost buffer update, and the runtime cannot express it:
    it infers elision from one argument count, so it is all-or-nothing."""
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([0, 1])
    with pytest.raises(ValueError, match="engine output indices") as excinfo:
        _validate_output_binding_order(
            ep, engine, ["out0", "kv0", "kv1"], {"kv0", "kv1"}
        )
    # The mark plainly did survive -- these bindings were declared elidable -- so
    # the lost-mark hint would be a wrong lead here.
    assert "zero_copy_kv" not in str(excinfo.value)


@pytest.mark.unit
def test_validate_output_binding_order_rejects_permutation_of_elided_outputs():
    """Elision removes outputs; it does not license reordering the survivors."""
    from torch_tensorrt.executorch.backend import _validate_output_binding_order

    ep, engine = _engine_partition([2, 0])
    with pytest.raises(ValueError, match="engine output indices"):
        _validate_output_binding_order(ep, engine, ["out0", "kv0", "out2"], {"kv0"})


def _aliased_edge_program(present_indices, out_names, aliased_io_map):
    """A one-engine partition declaring aliased_io whose delegate keeps only
    ``present_indices`` of its output bindings (the rest elided, as zero-copy
    export produces). One input, ``tokens``, which the aliases point at."""
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import serialize_aliased_io

    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"engine-bytes")
    engine_info[INPUT_BINDING_NAMES_IDX] = "tokens"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "%".join(out_names)
    engine_info[ALIASED_IO_IDX] = serialize_aliased_io(aliased_io_map)

    graph = torch.fx.Graph()
    tokens = graph.placeholder("tokens")
    engine_node = graph.call_function(_ENGINE_OP, ([tokens], *engine_info))
    graph.output(
        tuple(
            graph.call_function(operator.getitem, (engine_node, i))
            for i in present_indices
        )
    )
    return SimpleNamespace(
        graph_module=SimpleNamespace(graph=graph),
        graph_signature=SimpleNamespace(
            input_specs=[
                SimpleNamespace(
                    kind=InputKind.USER_INPUT, arg=SimpleNamespace(name="tokens")
                )
            ]
        ),
        constants={},
    )


@pytest.mark.unit
def test_preprocess_rejects_elided_aliased_output_without_zero_copy_spec():
    """The gate at preprocess: a delegate that dropped its aliased output is a
    bug unless a zero-copy compile spec says the drop was deliberate. Deleting
    the gate (treating the drop as always allowed) would let this pass silently.
    """
    from torch_tensorrt.executorch.backend import TensorRTBackend

    edge_program = _aliased_edge_program(
        present_indices=[0],
        out_names=["logits", "out_k"],
        aliased_io_map={"out_k": ("tokens", "kv_cache_update")},
    )
    with pytest.raises(ValueError, match="engine output indices"):
        TensorRTBackend.preprocess(edge_program, [])


@pytest.mark.unit
def test_preprocess_accepts_elided_aliased_output_with_zero_copy_spec():
    """The same delegate is accepted once the compile spec names the elided
    binding, and only then."""
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        TensorRTBackend,
        _serialize_elided_output_names,
    )

    edge_program = _aliased_edge_program(
        present_indices=[0],
        out_names=["logits", "out_k"],
        aliased_io_map={"out_k": ("tokens", "kv_cache_update")},
    )
    spec = CompileSpec(
        ZERO_COPY_KV_COMPILE_SPEC_KEY, _serialize_elided_output_names(["out_k"])
    )
    # Does not raise, and produces a valid engine blob (aliased_io present bumps
    # the blob format magic to TR02, so match the family, not the exact base).
    result = TensorRTBackend.preprocess(edge_program, [spec])
    assert isinstance(result.processed_bytes, bytes)
    assert result.processed_bytes[:2] == TENSORRT_MAGIC[:2]


@pytest.mark.unit
def test_preprocess_rejects_a_non_buffer_alias_elided_alongside_a_buffer_alias():
    """An engine mixing a buffer-backed aliased output (export rewired it and
    named it in the spec) with a non-buffer-backed one (never rewired) must not
    have the non-buffer one silently elided. The spec names only ``out_k``, so a
    delegate that also dropped ``out_v`` is rejected -- exactly as it would be
    without zero-copy."""
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        TensorRTBackend,
        _serialize_elided_output_names,
    )

    edge_program = _aliased_edge_program(
        present_indices=[0],  # both out_k (buffer) and out_v (non-buffer) dropped
        out_names=["logits", "out_k", "out_v"],
        aliased_io_map={
            "out_k": ("tokens", "kv_cache_update"),
            "out_v": ("tokens", "kv_cache_update"),
        },
    )
    spec = CompileSpec(
        ZERO_COPY_KV_COMPILE_SPEC_KEY, _serialize_elided_output_names(["out_k"])
    )
    with pytest.raises(ValueError, match="engine output indices"):
        TensorRTBackend.preprocess(edge_program, [spec])


@pytest.mark.unit
def test_preprocess_rejects_an_engine_whose_aliased_outputs_are_partly_elided():
    """Two aliased outputs, one elided: the arity the runtime reads cannot say so.

    ``out_v`` is still a delegate output, so the binding-order check above is
    satisfied and only the whole-set comparison refuses this. The runtime takes
    the aliased outputs as elided only when the argument count is short by the
    engine's whole aliased-output count, so a delegate short of one of two reads
    as not elided at all and every ``execute()`` fails on the argument count. The
    same clause is reached from the zero-copy suite through the partitioner's own
    derivation; this pins it beside the other ``preprocess`` refusals.
    """
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        TensorRTBackend,
        _serialize_elided_output_names,
    )

    edge_program = _aliased_edge_program(
        present_indices=[0, 2],  # logits and out_v kept, only out_k dropped
        out_names=["logits", "out_k", "out_v"],
        aliased_io_map={
            "out_k": ("tokens", "kv_cache_update"),
            "out_v": ("tokens", "kv_cache_update"),
        },
    )
    spec = CompileSpec(
        ZERO_COPY_KV_COMPILE_SPEC_KEY, _serialize_elided_output_names(["out_k"])
    )
    with pytest.raises(ValueError, match="Partial elision is not expressible"):
        TensorRTBackend.preprocess(edge_program, [spec])


@pytest.mark.unit
def test_preprocess_rejects_a_delegate_with_no_outputs_at_all():
    """Naming every binding elidable leaves an empty expected index list, which
    an empty delegate output list matches. That is the zero-output delegate the
    rewiring pass raises about -- nothing reads it, so a later graph-wide
    dead-code elimination can erase the engine with it -- and the rewiring's
    guard runs before partitioning, so this is the only check left after
    lowering."""
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        TensorRTBackend,
        _serialize_elided_output_names,
    )

    edge_program = _aliased_edge_program(
        present_indices=[],
        out_names=["out_k", "out_v"],
        aliased_io_map={
            "out_k": ("tokens", "kv_cache_update"),
            "out_v": ("tokens", "kv_cache_update"),
        },
    )
    spec = CompileSpec(
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        _serialize_elided_output_names(["out_k", "out_v"]),
    )
    with pytest.raises(ValueError, match="no outputs at all"):
        TensorRTBackend.preprocess(edge_program, [spec])


# Values a hand-built zero-copy spec may carry that neither decoder can read.
# Applied to both decoders below: what each does with an unreadable value is the
# whole of the documented difference between them.
_unreadable_spec_values = pytest.mark.parametrize(
    "value",
    [1, True, None, b"", b"kv0", b'"kv0"', b"[1, 2", b"\xff\xfe"],
    ids=[
        "int",
        "bool",
        "none",
        "empty-bytes",
        "bare-name",
        "json-string",
        "truncated-json",
        "invalid-utf8",
    ],
)


def _delegate_graph_with_specs(compile_specs):
    """A one-node lowered graph whose delegate carries ``compile_specs``."""
    from executorch.exir.delegate import executorch_call_delegate

    graph = torch.fx.Graph()
    lowered = graph.get_attr("lowered_module_0")
    delegate = graph.call_function(executorch_call_delegate, (lowered,))
    graph.output((delegate,))
    root = torch.nn.Module()
    root.lowered_module_0 = SimpleNamespace(
        backend_id="TensorRTBackend", compile_specs=compile_specs
    )
    return torch.fx.GraphModule(root, graph), delegate


@pytest.mark.unit
@_unreadable_spec_values
def test_elided_output_names_refuses_a_value_it_cannot_read(value):
    """A hand-built spec may carry anything, and every shape has to name the key.

    Two of these are the interesting ones. ``1`` is the obvious value for a key
    that reads like a flag, and without a type check it surfaces as an
    unattributed ``TypeError``. ``'"kv0"'`` is the quiet one: a JSON *string*
    decodes into a set of its own characters, so nothing raises, the real binding
    name is not exempted and every one-character binding name is.
    """
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        _elided_output_names,
    )

    specs = [CompileSpec(ZERO_COPY_KV_COMPILE_SPEC_KEY, value)]

    with pytest.raises(ValueError, match=ZERO_COPY_KV_COMPILE_SPEC_KEY):
        _elided_output_names(specs)


@pytest.mark.unit
@_unreadable_spec_values
def test_zero_copy_twin_reads_an_unreadable_value_as_cannot_tell(value):
    """``_zero_copy``'s decoder on the same values the backend twin refuses.

    Where the backend raises, this returns the empty set, which its callers read
    as "cannot tell" and answer by demanding at least one marked buffer. Drifting
    to a raise here would abort an export these cross-checks only weaken.
    """
    from torch_tensorrt.executorch._zero_copy import _delegate_elided_output_names
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY

    graph_module, delegate = _delegate_graph_with_specs(
        [CompileSpec(ZERO_COPY_KV_COMPILE_SPEC_KEY, value)]
    )

    assert _delegate_elided_output_names(graph_module, delegate) == set()


@pytest.mark.unit
def test_zero_copy_twin_reads_a_missing_spec_as_cannot_tell():
    """A delegate carrying no zero-copy spec at all is the other "cannot tell".

    The one shape the two decoders do not share: for the backend a missing spec
    is ``None`` and keeps a missing output an error, while here it joins the
    values above. The second half is the control, so the empty sets are the
    fallbacks and not a decoder that never answers.
    """
    from torch_tensorrt.executorch._zero_copy import _delegate_elided_output_names
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        _serialize_elided_output_names,
    )

    graph_module, delegate = _delegate_graph_with_specs([])
    assert _delegate_elided_output_names(graph_module, delegate) == set()

    graph_module, delegate = _delegate_graph_with_specs(
        [
            CompileSpec(
                ZERO_COPY_KV_COMPILE_SPEC_KEY,
                _serialize_elided_output_names(["out_k"]),
            )
        ]
    )
    assert _delegate_elided_output_names(graph_module, delegate) == {"out_k"}


@pytest.mark.unit
def test_elided_output_names_reads_the_list_the_partitioner_writes():
    """The control for the refusals above, so they cannot pass vacuously."""
    from torch_tensorrt.executorch.backend import (
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
        _elided_output_names,
        _serialize_elided_output_names,
    )

    specs = [
        CompileSpec(
            ZERO_COPY_KV_COMPILE_SPEC_KEY, _serialize_elided_output_names(["kv0"])
        )
    ]

    assert _elided_output_names(specs) == {"kv0"}
    assert _elided_output_names([]) is None


def _external_engine_spec(tag=b"engines"):
    from torch_tensorrt.executorch.backend import EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY

    return CompileSpec(EXTERNAL_ENGINE_DATA_COMPILE_SPEC_KEY, tag)


def _simple_engine_program(engine):
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = engine
    engine_info[DEVICE_IDX] = "0%8%0%0%GPU"
    engine_info[INPUT_BINDING_NAMES_IDX] = "x"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "y"
    return _build_edge_program(engine_info)


@pytest.mark.unit
def test_preprocess_moves_the_engine_to_the_named_data_file():
    from torch_tensorrt.executorch._export_utils import engine_bytes_tensor

    payload = b"engine-bytes"
    embedded = TensorRTBackend.preprocess(
        _simple_engine_program(engine_bytes_tensor(payload)), []
    )
    result = TensorRTBackend.preprocess(
        _simple_engine_program(engine_bytes_tensor(payload)),
        [_external_engine_spec()],
    )

    # The blob is the same as without the spec: only where the engine is written moves.
    assert result.processed_bytes == embedded.processed_bytes
    _, metadata = deserialize_engine(result.processed_bytes)
    store = result.data_store_output
    assert not store.pte_data
    assert list(store.external_data) == ["engines"]
    entry = store.external_data["engines"][metadata.engine_key]
    # The staged bytes themselves, not a copy.
    assert store.buffers[entry.buffer_index] is payload
    assert entry.alignment % 16 == 0


@pytest.mark.unit
def test_preprocess_without_the_spec_writes_no_external_data():
    result = TensorRTBackend.preprocess(
        _simple_engine_program(_engine_tensor(b"engine-bytes")), []
    )
    assert not result.data_store_output.external_data
    assert _named_engine(result) == b"engine-bytes"


@pytest.mark.unit
@pytest.mark.parametrize(
    "specs, message",
    [
        ([_external_engine_spec(), _external_engine_spec()], "at most once"),
        ([_external_engine_spec(b"")], "must use only ASCII letters"),
        ([_external_engine_spec(b"../outside")], "must use only ASCII letters"),
        ([_external_engine_spec(5)], "not int"),
        ([_external_engine_spec(b"\xff\xfe")], "not valid UTF-8"),
    ],
)
def test_preprocess_rejects_a_malformed_external_engine_spec(specs, message):
    with pytest.raises(ValueError, match=message):
        TensorRTBackend.preprocess(
            _simple_engine_program(_engine_tensor(b"engine-bytes")), specs
        )


@pytest.mark.unit
@pytest.mark.parametrize("package", [None, "tensorrt", "tensorrt_rtx"])
def test_get_backend_id_uses_the_selected_class_name(monkeypatch, package):
    from torch_tensorrt.executorch import backend as backend_module
    from torch_tensorrt.executorch.backend import TensorRTRTXBackend, get_backend_id

    if package is None:
        monkeypatch.delattr(tensorrt, "_package_name", raising=False)
    else:
        monkeypatch.setattr(tensorrt, "_package_name", package, raising=False)
    backend = TensorRTRTXBackend if package == "tensorrt_rtx" else TensorRTBackend
    selected_backend = type("SelectedBackend", (), {})
    monkeypatch.setattr(backend_module, backend.__name__, selected_backend)
    assert get_backend_id() == selected_backend.__name__


@pytest.mark.unit
def test_rtx_preprocess_uses_distinct_backend_and_blob(monkeypatch):
    from torch_tensorrt.executorch.backend import TensorRTRTXBackend, get_backend_id

    monkeypatch.setattr(tensorrt, "_package_name", "tensorrt_rtx")
    engine_info = [""] * SERIALIZATION_LEN
    engine_info[ENGINE_IDX] = _engine_tensor(b"rtx-engine")
    engine_info[DEVICE_IDX] = "0"
    engine_info[INPUT_BINDING_NAMES_IDX] = "input_0"
    engine_info[OUTPUT_BINDING_NAMES_IDX] = "output_0"
    program = _build_edge_program(engine_info)
    assert get_backend_id() == "TensorRTRTXBackend"
    result = TensorRTRTXBackend.preprocess(program, [])
    assert result.processed_bytes[:4] == b"RX03"
    _, metadata = deserialize_engine(result.processed_bytes)
    assert metadata.engine_family == "tensorrt_rtx"
    assert _named_engine(result) == b"rtx-engine"
    with pytest.raises(ValueError, match="requires tensorrt"):
        TensorRTBackend.preprocess(program, [])


@pytest.mark.unit
def test_rtx_preprocess_rejects_standard_compiler(monkeypatch):
    from torch_tensorrt.executorch.backend import TensorRTRTXBackend

    monkeypatch.setattr(tensorrt, "_package_name", "tensorrt")
    with pytest.raises(ValueError, match="requires tensorrt_rtx"):
        TensorRTRTXBackend.preprocess(None, [])
