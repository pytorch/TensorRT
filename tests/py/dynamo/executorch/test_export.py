# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import base64
import gc
import importlib
import pickle
import sys
import types
import weakref
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest

pytest.importorskip("executorch.exir")

import torch  # noqa: E402
import torch_tensorrt  # noqa: E402
from torch._library.fake_class_registry import FakeScriptObject  # noqa: E402
from torch._subclasses.fake_tensor import is_fake  # noqa: E402
from torch.export.graph_signature import (  # noqa: E402
    CustomObjArgument,
    ExportGraphSignature,
    InputKind,
    InputSpec,
    TensorArgument,
)
from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import (  # noqa: E402
    ABI_TARGET_IDX,
    ALIASED_IO_IDX,
    DEVICE_IDX,
    ENGINE_IDX,
    HW_COMPATIBLE_IDX,
    INPUT_BINDING_NAMES_IDX,
    NAME_IDX,
    OUTPUT_BINDING_NAMES_IDX,
    REQUIRES_NATIVE_MULTIDEVICE_IDX,
    REQUIRES_OUTPUT_ALLOCATOR_IDX,
    RESOURCE_ALLOCATION_STRATEGY_IDX,
    SERIALIZATION_LEN,
    SERIALIZED_METADATA_IDX,
    TARGET_PLATFORM_IDX,
)

ENGINE_BYTES = b"engine-bytes"
# _TRTEngine.__getstate__ base64-encodes the engine into a str, so that is the shape
# the rewrite sees in production; raw bytes only come from an in-memory engine info.
ENGINE_BASE64 = base64.b64encode(ENGINE_BYTES).decode("utf-8")
# The two copy-back warning tests -- one that the warning fires, one that it stays
# silent -- both key on this phrase, so a reworded warning cannot leave one of them
# keyed on text that no message contains.
COPYBACK_WARNING_ANCHOR = "are declared mutated, so ExecuTorch serializes"


class FakeExportedProgram:
    """A program stand-in carrying the graph module, signature and tensors ``export()`` reads.

    ``export()`` runs the mutation-declaration pass over every program it is handed, and
    that pass reads the graph module and signature. Nothing here is mutated, so the pass
    finds nothing to declare and hands back the same object. After lowering it also
    reads each method's ``state_dict`` and ``constants``, to give the program host
    copies of any CUDA tensors; these hold none.
    """

    def __init__(self):
        graph = torch.fx.Graph()
        graph.output((graph.placeholder("x"),))
        self.graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        self.graph_signature = SimpleNamespace(inputs_to_buffers={}, output_specs=[])
        self.state_dict = {}
        self.constants = {}


class FakeEdgeProgramManager:
    """The ``EdgeProgramManager`` stand-in ``to_edge_transform_and_lower`` returns.

    ``export()`` reads back the methods of the manager it is handed, to put each
    method's mutations in the order ExecuTorch finalizes them in. These programs
    declare no mutation, so that call finds nothing to reorder.

    ``export()`` never finalizes, whatever it was asked for, so the
    ``to_executorch`` here exists to make an accidental finalization loud rather
    than to be called. A test that needs one substitutes its own on the
    instance.
    """

    def __init__(self):
        self._programs = {"forward": FakeExportedProgram()}
        self.methods = set(self._programs)

    def exported_program(self, method_name="forward"):
        return self._programs[method_name]

    def to_executorch(self, config=None):
        raise AssertionError(
            "this stub manager does not finalize; a test that needs to must "
            "substitute its own to_executorch on the instance"
        )


class FakeTensorRTPartitioner:
    def __init__(self, compile_specs):
        self.compile_specs = compile_specs


class _EngineState:
    """A stand-in for a serialized engine.

    Every routing field carries a distinct value, because the rewrite copies them into
    the placeholder node and a blank field would hide one that got dropped.
    """

    def __init__(self, payload=ENGINE_BYTES, requires_output_allocator=False):
        self.serializations = 0
        self.info = [""] * SERIALIZATION_LEN
        self.info[ABI_TARGET_IDX] = "10"
        self.info[NAME_IDX] = "tensorrt_engine"
        self.info[DEVICE_IDX] = "0%8%6%0%NVIDIA A10G"
        self.info[ENGINE_IDX] = payload
        self.info[INPUT_BINDING_NAMES_IDX] = "x"
        self.info[OUTPUT_BINDING_NAMES_IDX] = "output0"
        self.info[HW_COMPATIBLE_IDX] = "0"
        self.info[SERIALIZED_METADATA_IDX] = base64.b64encode(
            pickle.dumps({"name": "engine-metadata", "pytorch_plugin_ops": []})
        ).decode("utf-8")
        self.info[TARGET_PLATFORM_IDX] = "linux_x86_64"
        self.info[REQUIRES_OUTPUT_ALLOCATOR_IDX] = str(int(requires_output_allocator))
        self.info[RESOURCE_ALLOCATION_STRATEGY_IDX] = "1"
        self.info[REQUIRES_NATIVE_MULTIDEVICE_IDX] = "0"
        self.info[ALIASED_IO_IDX] = "output0@x@mutation"

    def __getstate__(self):
        self.serializations += 1
        return (self.info,)


def _engine_program(
    *,
    lifted,
    execute_count=1,
    requires_output_allocator=False,
    payload=ENGINE_BYTES,
):
    graph = torch.fx.Graph()
    engine = _EngineState(
        payload=payload, requires_output_allocator=requires_output_allocator
    )
    if lifted:
        engine_node = graph.placeholder("obj_engine")
        root = torch.nn.Module()
        engine_target = "engine_fqn"
        input_specs = [
            InputSpec(
                kind=InputKind.CUSTOM_OBJ,
                arg=CustomObjArgument(name=engine_node.name, class_fqn=""),
                target=engine_target,
            )
        ]
        constants = {engine_target: engine}
    else:
        root = torch.nn.Module()
        root.engine = engine
        engine_node = graph.get_attr("engine")
        input_specs = []
        constants = {}

    input_node = graph.placeholder("x")
    input_specs.append(
        InputSpec(
            kind=InputKind.USER_INPUT,
            arg=TensorArgument(name=input_node.name),
            target=None,
        )
    )
    results = [
        graph.call_function(
            torch.ops.tensorrt.execute_engine.default,
            ([input_node], engine_node),
        )
        for _ in range(execute_count)
    ]
    graph.output(results[0] if len(results) == 1 else tuple(results))
    graph_module = torch.fx.GraphModule(root, graph)
    signature = ExportGraphSignature(input_specs=input_specs, output_specs=[])
    program = SimpleNamespace(
        graph_module=graph_module,
        graph_signature=signature,
        _graph_signature=signature,
        state_dict={},
        constants=constants,
    )
    return program, engine_node, input_node, engine


class _SerializingEngine:
    """A stand-in for a TensorRT engine, whose deepcopy serializes the payload."""

    def __init__(self):
        self.serializations = 0

    def __getstate__(self):
        self.serializations += 1
        return {}


class _StageableProgram(SimpleNamespace):
    """The parts of ExportedProgram that stage_exported_program uses."""

    def _update(self, graph_module, graph_signature, *, state_dict, constants):
        return _StageableProgram(
            graph_module=graph_module,
            graph_signature=graph_signature,
            state_dict=state_dict,
            constants=constants,
        )


def _lifted_engine_program():
    """A program whose engine is lifted, so it arrives as a FakeScriptObject."""
    engine = _SerializingEngine()
    fake_engine = FakeScriptObject(
        wrapped_obj=object(), script_class_name="tensorrt.Engine", x=None
    )
    object.__setattr__(fake_engine, "real_obj", engine)

    graph = torch.fx.Graph()
    engine_node = graph.placeholder("obj_engine")
    engine_node.meta["val"] = fake_engine
    input_node = graph.placeholder("x")
    graph.output(input_node)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    signature = ExportGraphSignature(
        input_specs=[
            InputSpec(
                kind=InputKind.CUSTOM_OBJ,
                arg=CustomObjArgument(
                    name=engine_node.name,
                    class_fqn="tensorrt.Engine",
                    fake_val=fake_engine,
                ),
                target="engine_fqn",
            ),
            InputSpec(
                kind=InputKind.USER_INPUT,
                arg=TensorArgument(name=input_node.name),
                target=None,
            ),
        ],
        output_specs=[],
    )
    program = _StageableProgram(
        graph_module=graph_module,
        graph_signature=signature,
        state_dict={},
        constants={"engine_fqn": fake_engine},
    )
    return program, engine_node, engine, fake_engine


def _use_cpu_default_device(monkeypatch):
    """Materialize Input specs on the CPU so a test unrelated to devices needs no GPU."""
    monkeypatch.setattr(
        "torch_tensorrt.dynamo._defaults.default_device", lambda: torch.device("cpu")
    )


def _patch_lowering(monkeypatch, engine_counts=None):
    import executorch.exir
    import torch_tensorrt.executorch as executorch_api
    import torch_tensorrt.executorch._export_utils as export_utils

    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    engine_counts = engine_counts or {}
    lower = MagicMock(return_value=FakeEdgeProgramManager())
    monkeypatch.setattr(executorch.exir, "to_edge_transform_and_lower", lower)
    monkeypatch.setattr(executorch_api, "TensorRTPartitioner", FakeTensorRTPartitioner)
    monkeypatch.setattr(executorch_api, "get_edge_compile_config", lambda: "default")
    monkeypatch.setattr(export_module, "ExportedProgram", FakeExportedProgram)
    monkeypatch.setattr(
        export_utils,
        "validate_engine_program",
        lambda program, resolved=None: engine_counts.get(program, 1),
    )
    monkeypatch.setattr(export_utils, "stage_exported_program", lambda program: program)
    monkeypatch.setattr(
        export_utils,
        "replace_execute_engine",
        lambda program, resolved=None: ("rewritten", program),
    )
    return export_module, lower


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
@pytest.mark.parametrize("lifted", [False, True])
@pytest.mark.parametrize(
    "payload", [ENGINE_BYTES, ENGINE_BASE64], ids=["bytes", "base64"]
)
def test_validate_and_replace_execute_engine(lifted, payload):
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, engine_node, input_node, engine = _engine_program(
        lifted=lifted, payload=payload
    )

    assert export_utils.validate_engine_program(program) == 1
    rewritten = export_utils.replace_execute_engine(program)

    assert rewritten is program
    nodes = list(program.graph_module.graph.nodes)
    assert not any(
        node.target is torch.ops.tensorrt.execute_engine.default for node in nodes
    )
    no_op_nodes = [
        node
        for node in nodes
        if node.target
        is torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default
    ]
    assert len(no_op_nodes) == 1
    engine_args = no_op_nodes[0].args[1:]
    assert [arg for index, arg in enumerate(engine_args) if index != ENGINE_IDX] == [
        value for index, value in enumerate(engine.info) if index != ENGINE_IDX
    ]
    buffer_node = engine_args[ENGINE_IDX]
    engine_buffer = getattr(program.graph_module, buffer_node.target)
    assert engine_buffer.dtype == torch.uint8
    assert engine_buffer.device.type == "cpu"
    assert bytes(engine_buffer.tolist()) == ENGINE_BYTES
    assert program.state_dict[buffer_node.target] is engine_buffer
    assert engine_node not in nodes
    assert input_node in nodes

    if lifted:
        assert program.graph_signature.inputs_to_lifted_custom_objs == {}
        assert program.constants == {}
        assert [spec.arg.name for spec in program.graph_signature.input_specs] == [
            input_node.name
        ]
    else:
        assert not hasattr(program.graph_module, "engine")


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
@pytest.mark.parametrize("lifted", [False, True])
def test_replace_execute_engine_cleans_shared_engine_after_last_use(lifted):
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, engine_node, input_node, _ = _engine_program(
        lifted=lifted, execute_count=2
    )

    assert export_utils.validate_engine_program(program) == 2
    export_utils.replace_execute_engine(program)

    nodes = list(program.graph_module.graph.nodes)
    no_op_nodes = [
        node
        for node in nodes
        if node.target
        is torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default
    ]
    assert len(no_op_nodes) == 2
    buffer_nodes = {node.args[1 + ENGINE_IDX] for node in no_op_nodes}
    assert len(buffer_nodes) == 1
    assert set(program.state_dict) == {next(iter(buffer_nodes)).target}
    assert engine_node not in nodes
    assert input_node in nodes
    if lifted:
        assert program.graph_signature.inputs_to_lifted_custom_objs == {}
        assert program.constants == {}
    else:
        assert not hasattr(program.graph_module, "engine")


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_replace_execute_engine_keeps_a_lifted_buffer_of_the_same_name():
    """A lifted buffer lives in state_dict, where hasattr on the module cannot see it."""
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, _, _, _ = _engine_program(lifted=True)
    lifted_buffer = torch.ones(1)
    program.state_dict["_trt_engine_0"] = lifted_buffer

    export_utils.replace_execute_engine(program)

    assert program.state_dict["_trt_engine_0"] is lifted_buffer
    engine_buffers = set(program.state_dict) - {"_trt_engine_0"}
    assert len(engine_buffers) == 1
    engine_buffer_name = next(iter(engine_buffers))
    assert (
        program.graph_module.get_buffer(engine_buffer_name)
        is program.state_dict[engine_buffer_name]
    )


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_replace_execute_engine_keeps_a_constant_of_the_same_name():
    """torch.export lifts into constants too, and hasattr cannot see those either."""
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, _, _, _ = _engine_program(lifted=True)
    lifted_constant = torch.ones(1)
    program.constants["_trt_engine_0"] = lifted_constant

    export_utils.replace_execute_engine(program)

    assert program.constants["_trt_engine_0"] is lifted_constant
    assert "_trt_engine_0" not in program.state_dict
    assert len(program.state_dict) == 1


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_validate_engine_program_counts_both_engine_ops_and_nothing_else():
    """A graph an earlier rewrite already touched carries engine info as node args."""
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, _, input_node, engine = _engine_program(lifted=False)
    graph = program.graph_module.graph
    execute_node = next(
        node
        for node in graph.nodes
        if node.target is torch.ops.tensorrt.execute_engine.default
    )
    rewritten_info = _EngineState().info
    with graph.inserting_before(execute_node):
        no_op_node = graph.call_function(
            torch.ops.tensorrt.no_op_placeholder_for_execute_engine.default,
            ([input_node], *rewritten_info),
        )
        graph.call_function(torch.ops.aten.relu.default, (input_node,))
    resolved = {}

    assert export_utils.validate_engine_program(program, resolved) == 2

    assert set(resolved) == {execute_node.name, no_op_node.name}
    assert resolved[no_op_node.name] == rewritten_info
    assert resolved[execute_node.name] == engine.info


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_validate_engine_program_serializes_a_shared_engine_once():
    """Serializing an engine costs a copy of its bytes, so do it once per engine."""
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, _, _, engine = _engine_program(lifted=True, execute_count=3)
    resolved = {}

    assert export_utils.validate_engine_program(program, resolved) == 3

    assert engine.serializations == 1
    assert len(resolved) == 3
    assert len({id(engine_info) for engine_info in resolved.values()}) == 1


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_validate_engine_program_rejects_output_allocator_without_mutation():
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, engine_node, _, engine = _engine_program(
        lifted=True, requires_output_allocator=True
    )
    original_nodes = list(program.graph_module.graph.nodes)
    original_specs = list(program.graph_signature.input_specs)

    with pytest.raises(RuntimeError, match="output allocator"):
        export_utils.validate_engine_program(program)

    assert list(program.graph_module.graph.nodes) == original_nodes
    assert program.graph_signature.input_specs == original_specs
    assert program.constants == {"engine_fqn": engine}
    assert engine_node.users
    assert program.state_dict == {}


@pytest.mark.unit
def test_validate_engine_program_keeps_the_output_shape_error_as_the_cause():
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, _, input_node, engine = _engine_program(
        lifted=False, requires_output_allocator=True
    )
    input_node.meta["val"] = torch.empty(2, 3)
    error = RuntimeError("Unable to create TensorRT execution context")
    engine.infer_outputs = MagicMock(side_effect=error)

    with pytest.raises(RuntimeError, match="output allocator") as refusal:
        export_utils.validate_engine_program(program)

    assert refusal.value.__cause__ is error


@pytest.mark.unit
def test_export_returns_edge_and_forwards_all_options(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    program = FakeExportedProgram()
    extra_a = object()
    extra_b = object()
    compile_spec = object()
    transform_pass = object()
    edge_config = object()
    constant_methods = {"get_vocab_size": 256}
    partitioners = [extra_a, extra_b]
    compile_specs = [compile_spec]

    result = export_module.export(
        program,
        transform_passes=[transform_pass],
        partitioners=partitioners,
        compile_specs=compile_specs,
        compile_config=edge_config,
        constant_methods=constant_methods,
        generate_etrecord=True,
    )

    assert result is lower.return_value
    assert lower.call_args.args == (("rewritten", program),)
    assert lower.call_args.kwargs["transform_passes"] == [transform_pass]
    assert lower.call_args.kwargs["compile_config"] is edge_config
    assert lower.call_args.kwargs["constant_methods"] == constant_methods
    assert lower.call_args.kwargs["generate_etrecord"] is True
    lowered_partitioners = lower.call_args.kwargs["partitioner"]
    assert isinstance(lowered_partitioners[0], FakeTensorRTPartitioner)
    assert lowered_partitioners[0].compile_specs == [compile_spec]
    assert lowered_partitioners[1:] == [extra_a, extra_b]
    assert partitioners == [extra_a, extra_b]
    assert compile_specs == [compile_spec]


def _patch_declare(monkeypatch, log=None):
    """Record the programs the declaration pass sees, and hand each one back.

    export() imports the symbol inside its own body, so the patch has to land on
    the module that owns it. The stub takes ``**kw`` because export() passes
    ``copyback_buffers=``.

    ``log`` is a shared, tagged call log. Two separate recorders would each be
    satisfied by their own calls whichever order the two passes ran in, and the
    order is the thing under test.
    """
    import torch_tensorrt.dynamo._exporter as dynamo_exporter

    seen = []

    def _declare(program, **kw):
        seen.append(program)
        if log is not None:
            log.append(("declare", program))
        return program

    monkeypatch.setattr(
        dynamo_exporter, "_declare_aliased_kv_mutations_on_ep", _declare
    )
    return seen


def _patch_rewire(monkeypatch, elided_names=("kv",), log=None):
    import torch_tensorrt.executorch._zero_copy as zero_copy

    seen = []

    def _rewire(program):
        seen.append(program)
        if log is not None:
            log.append(("rewire", program))
        return list(elided_names)

    monkeypatch.setattr(zero_copy, "rewire_aliased_mutations_to_buffers", _rewire)
    return seen


@pytest.mark.unit
def test_export_zero_copy_kv_rewires_every_method(monkeypatch):
    """The opt-in is what makes the aliased buffers zero-copy; nothing else does.

    It has to run per method and after the declaration, since it works from the
    mutations that declaration produced.
    """
    export_module, lower = _patch_lowering(monkeypatch)
    calls = []
    declared = _patch_declare(monkeypatch, log=calls)
    rewired = _patch_rewire(monkeypatch, log=calls)
    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()

    export_module.export(
        {"prefill": prefill, "decode": decode},
        partitioners={"prefill": [object()], "decode": [object()]},
        zero_copy_kv=True,
    )

    assert declared == [prefill, decode]
    assert rewired == [prefill, decode]
    # One log, so the order between the two passes is pinned and not just the
    # order within each. Rewiring works from the mutations declaration produced,
    # so running it first would find nothing to rewire.
    assert calls == [
        ("declare", prefill),
        ("declare", decode),
        ("rewire", prefill),
        ("rewire", decode),
    ]
    # The backend rejects a delegate missing its aliased outputs unless it is
    # told the omission was deliberate, and the presence of this key on the
    # partitioner is the only channel that says so. The partitioner drops the
    # spec itself and re-derives the names per engine, so its value is not read.
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY
    from torch_tensorrt.executorch.partitioner import TensorRTPartitioner

    for pipeline in lower.call_args.kwargs["partitioner"].values():
        specs = pipeline[0].compile_specs
        assert any(spec.key == ZERO_COPY_KV_COMPILE_SPEC_KEY for spec in specs)
        # The partitioner here is a stub, so what the real one makes of these
        # specs is asserted against the real one.
        real = TensorRTPartitioner(compile_specs=specs)
        assert real._zero_copy_requested
        assert not any(
            spec.key == ZERO_COPY_KV_COMPILE_SPEC_KEY
            for spec in real._base_compile_specs
        )


@pytest.mark.unit
def test_export_wires_the_reorder_and_leaves_finalization_alone(monkeypatch):
    """What export does after lowering, and what it deliberately does not, on
    the lane without a GPU.

    The reorder is wiring rather than computation, so the test of the reorder
    itself says nothing about whether export calls it, and it has to run after
    lowering because ``to_edge`` re-derives the graph signature. The manager is
    then handed back as ExecuTorch built it: nothing replaces its
    ``to_executorch``, which is the documented limitation of the two-call path
    -- a finalization that forgets ``zero_copy_backend_config`` is refused by
    nothing, and the caller owes ``check_zero_copy_kv`` on the result.
    """
    import torch_tensorrt.executorch._zero_copy as zero_copy

    export_module, lower = _patch_lowering(monkeypatch)
    _patch_declare(monkeypatch)
    _patch_rewire(monkeypatch)

    manager = FakeEdgeProgramManager()
    manager._programs = {
        "prefill": FakeExportedProgram(),
        "decode": FakeExportedProgram(),
    }
    manager.methods = set(manager._programs)
    finalized = object()

    def finalize(config=None):
        return finalized

    manager.to_executorch = finalize
    lower.return_value = manager

    reordered = []
    monkeypatch.setattr(
        zero_copy,
        "order_copyback_mutations_first",
        lambda program: (reordered.append(program), 0)[1],
    )

    result = export_module.export(
        {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
        partitioners={"prefill": [object()], "decode": [object()]},
        zero_copy_kv=True,
    )

    assert result is manager
    assert {id(program) for program in reordered} == {
        id(program) for program in manager._programs.values()
    }
    assert result.to_executorch is finalize
    assert result.to_executorch() is finalized


@pytest.mark.unit
def test_export_reorders_mutations_for_a_method_that_never_asked_for_zero_copy(
    monkeypatch,
):
    """The reorder is not gated on zero-copy, because the crossing is not either.

    Stock ``to_edge().to_executorch()`` crosses the mutation pairing on a plain
    module that writes one buffer from another buffer and a second from a user
    input, with no TensorRT and no ``zero_copy_kv``. Gating the repair on
    ``zero_copy_kv`` would leave that caller with the crossed program and would
    repair a sibling method only because another method opted in.
    """
    import torch_tensorrt.executorch._zero_copy as zero_copy

    export_module, lower = _patch_lowering(monkeypatch)
    _patch_declare(monkeypatch)

    manager = FakeEdgeProgramManager()
    lower.return_value = manager

    reordered = []
    monkeypatch.setattr(
        zero_copy,
        "order_copyback_mutations_first",
        lambda program: (reordered.append(program), 0)[1],
    )

    result = export_module.export(FakeExportedProgram(), zero_copy_kv=False)

    assert result is manager
    assert [id(program) for program in reordered] == [
        id(manager.exported_program("forward"))
    ]


@pytest.mark.unit
def test_export_does_not_exempt_a_method_that_kept_all_its_outputs(monkeypatch):
    """The exemption is per method and only where an output was actually elided.

    A method that lost an output for some other reason must still be caught by
    the backend's output-binding check.
    """
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY

    export_module, lower = _patch_lowering(monkeypatch)
    import torch_tensorrt.executorch._zero_copy as zero_copy

    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()
    elided = {prefill: [], decode: ["k0", "k1"]}
    monkeypatch.setattr(
        zero_copy, "rewire_aliased_mutations_to_buffers", lambda p: elided[p]
    )

    export_module.export(
        {"prefill": prefill, "decode": decode},
        partitioners={"prefill": [object()], "decode": [object()]},
        zero_copy_kv=True,
    )

    exempt = {
        name: any(
            spec.key == ZERO_COPY_KV_COMPILE_SPEC_KEY
            for spec in pipeline[0].compile_specs
        )
        for name, pipeline in lower.call_args.kwargs["partitioner"].items()
    }
    assert exempt == {"prefill": False, "decode": True}


@pytest.mark.unit
def test_export_zero_copy_kv_keeps_the_weight_streaming_spec(monkeypatch):
    """Both options stamp the same partitioner, and one must not displace the other.

    The zero-copy spec is appended to a copy of the method's compile specs, so a
    budget baked in earlier has to still reach the delegate.
    """
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY
    from torch_tensorrt.executorch.partitioner import (
        WEIGHT_STREAMING_BUDGET_COMPILE_SPEC_KEY,
    )

    export_module, lower = _patch_lowering(monkeypatch)
    _patch_rewire(monkeypatch)

    export_module.export(
        FakeExportedProgram(),
        zero_copy_kv=True,
        weight_streaming_budget_per_engine=1 << 20,
    )

    keys = {spec.key for spec in lower.call_args.kwargs["partitioner"][0].compile_specs}
    assert keys == {
        WEIGHT_STREAMING_BUDGET_COMPILE_SPEC_KEY,
        ZERO_COPY_KV_COMPILE_SPEC_KEY,
    }


@pytest.mark.unit
def test_export_leaves_kv_buffers_staged_by_default(monkeypatch):
    """Zero-copy is opt-in: a .pte that elides its aliased outputs cannot be run
    by a runtime that predates the feature, so export must not produce one
    unasked."""
    export_module, lower = _patch_lowering(monkeypatch)
    rewired = _patch_rewire(monkeypatch)

    export_module.export(FakeExportedProgram())

    assert rewired == []


@pytest.mark.unit
def test_export_warns_when_zero_copy_kv_has_nothing_to_do(monkeypatch, caplog):
    """Asking for zero-copy on a model with no engine-aliased buffer is not an
    error, but silently doing nothing would leave the caller expecting a speedup
    that is not coming."""
    export_module, lower = _patch_lowering(monkeypatch)
    _patch_rewire(monkeypatch, elided_names=())

    with caplog.at_level("WARNING", logger=export_module.logger.name):
        export_module.export(FakeExportedProgram(), zero_copy_kv=True)

    assert "no aliased buffer mutation was found" in caplog.text


@pytest.mark.unit
def test_export_does_not_require_the_cpp_runtime(monkeypatch):
    """Python-only builds own execute_engine in _TRTEngine, not libtorchtrt."""
    export_module, lower = _patch_lowering(monkeypatch)
    import torch_tensorrt._features as features

    monkeypatch.setattr(
        features,
        "ENABLED_FEATURES",
        features.ENABLED_FEATURES._replace(torch_tensorrt_runtime=False),
    )
    # The installed Python-only wheel supplies this real module. Stub it here so
    # this regression test can also run in a process where the C++ runtime has
    # already registered the identically named operator.
    monkeypatch.setitem(
        sys.modules,
        "torch_tensorrt.dynamo.runtime._TRTEngine",
        types.ModuleType("torch_tensorrt.dynamo.runtime._TRTEngine"),
    )

    program = FakeExportedProgram()
    result = export_module.export(program)

    assert result is lower.return_value
    assert lower.call_args.args == (("rewritten", program),)


@pytest.mark.unit
@pytest.mark.skipif(
    torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="specifically validates a Python-only wheel",
)
def test_python_only_build_can_export_a_pte(tmp_path):
    """Compile one engine and exercise the public Python-only save path end to end."""

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, 4, 4, device="cuda"),)
    exported = torch.export.export(AddOne().eval().cuda(), example)
    compiled = torch_tensorrt.dynamo.compile(
        exported,
        arg_inputs=[torch_tensorrt.Input(example[0].shape, dtype=torch.float32)],
        min_block_size=1,
    )
    output = tmp_path / "python-only.pte"

    torch_tensorrt.save(
        compiled,
        str(output),
        output_format="executorch",
        arg_inputs=example,
        retrace=False,
    )

    assert output.stat().st_size > 0


@pytest.mark.unit
@pytest.mark.skipif(
    torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="specifically validates a Python-only wheel",
)
def test_python_only_build_saves_engines_from_their_files(tmp_path):
    """With compile_and_save the exporter emits the placeholder op itself, which a
    Python-only build registers only through meta_ops."""

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, 4, 4, device="cuda"),)
    output = tmp_path / "python-only-engine-files.pte"
    torch_tensorrt.compile_and_save(
        torch.export.export(AddOne().eval().cuda(), example),
        output,
        output_format="executorch",
        arg_inputs=example,
        min_block_size=1,
    )

    assert output.stat().st_size > 0


@pytest.mark.unit
def test_engine_with_data_dependent_shape_only_inside_exports_a_pte(tmp_path):
    """The boolean mask selection has a data-dependent shape, the engine output does not."""

    class MaskedSum(torch.nn.Module):
        def forward(self, value, mask):
            return value + value[mask].sum()

    class MaskedRows(torch.nn.Module):
        def forward(self, value, mask):
            return value[mask] * 2

    value = torch.randn(10, 4, device="cuda")
    mask = torch.arange(10, device="cuda") % 3 == 0

    def save(model):
        exported = torch.export.export(model.eval().cuda(), (value, mask))
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            arg_inputs=[value, mask],
            min_block_size=1,
            pass_through_build_failures=True,
        )
        output = tmp_path / f"{type(model).__name__}.pte"
        torch_tensorrt.save(
            compiled,
            str(output),
            output_format="executorch",
            arg_inputs=(value, mask),
            retrace=False,
        )
        return output

    assert save(MaskedSum()).stat().st_size > 0
    if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx:
        # RTX partitions indexing outside the engine. The engine receives the
        # indices as an input, so its output shape is ordinary input-dependent.
        assert save(MaskedRows()).stat().st_size > 0
    else:
        # Standard TensorRT keeps indexing inside the engine, whose output
        # shape depends on data and therefore requires an output allocator.
        with pytest.raises(RuntimeError, match="output allocator"):
            save(MaskedRows())


@pytest.mark.unit
@pytest.mark.parametrize("dynamic", [False, True])
def test_save_leaves_no_lowered_program_alive(tmp_path, dynamic):
    """A saved program's delegates, and so its engines, must not outlive save()."""
    from executorch.exir.lowered_backend_module import LoweredBackendModule

    # No gc.collect() of its own: save() has to hand the memory back before it returns.
    def live_lowered_modules():
        return [o for o in gc.get_objects() if isinstance(o, LoweredBackendModule)]

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, 4, 4, device="cuda"),)
    dynamic_shapes = (
        ({0: torch.export.Dim("batch", min=1, max=8)},) if dynamic else None
    )
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(
            AddOne().eval().cuda(), example, dynamic_shapes=dynamic_shapes
        ),
        arg_inputs=example,
        min_block_size=1,
    )
    # Modules an earlier test left behind may be collected during this save too.
    before = weakref.WeakSet(live_lowered_modules())

    torch_tensorrt.save(
        compiled,
        str(tmp_path / "add_one.pte"),
        output_format="executorch",
        arg_inputs=example,
        retrace=False,
    )

    assert [m for m in live_lowered_modules() if m not in before] == []


def test_a_failed_save_leaves_no_lowered_program_alive(tmp_path, monkeypatch):
    """The caches are cleared also when writing the program fails."""
    from executorch.exir.lowered_backend_module import LoweredBackendModule

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, 4, 4, device="cuda"),)
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(AddOne().eval().cuda(), example),
        arg_inputs=example,
        min_block_size=1,
    )
    before = weakref.WeakSet(
        o for o in gc.get_objects() if isinstance(o, LoweredBackendModule)
    )
    cleared = []
    real = torch_tensorrt._compile._release_lowering_caches
    monkeypatch.setattr(
        torch_tensorrt._compile,
        "_release_lowering_caches",
        lambda program: (cleared.append(True), real(program)),
    )
    with pytest.raises(OSError):
        torch_tensorrt.save(
            compiled,
            str(tmp_path / "missing_dir" / "add_one.pte"),
            output_format="executorch",
            arg_inputs=example,
            retrace=False,
        )
    assert cleared
    gc.collect()  # the exception's traceback held the failed program's frames
    assert [
        o
        for o in gc.get_objects()
        if isinstance(o, LoweredBackendModule) and o not in before
    ] == []


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_an_engine_saved_without_the_plugin_mark_is_refused(tmp_path):
    """An engine saved before pytorch_plugin_ops existed may still hold ScatterAdd."""
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, device="cuda"),)
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(AddOne().eval().cuda(), example),
        arg_inputs=example,
        min_block_size=1,
    )
    (engine_module,) = [
        module
        for module in compiled.modules()
        if isinstance(module, TorchTensorRTModule)
    ]
    state = engine_module.get_extra_state()
    engine_info = list(state[1])
    metadata = TorchTensorRTModule.decode_metadata(engine_info[SERIALIZED_METADATA_IDX])
    del metadata["pytorch_plugin_ops"]
    engine_info[SERIALIZED_METADATA_IDX] = engine_module.encode_metadata(metadata)
    engine_module.set_extra_state((state[0], engine_info, *state[2:]))
    assert engine_module.pytorch_plugin_ops is None

    with pytest.raises(RuntimeError, match="older Torch-TensorRT"):
        torch_tensorrt.save(
            compiled,
            str(tmp_path / "older.pte"),
            output_format="executorch",
            arg_inputs=example,
            retrace=False,
        )


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_a_hand_wrapped_engine_needs_its_plugin_list(tmp_path):
    """TorchTensorRTModule without pytorch_plugin_ops cannot tell whether the engine needs PyTorch."""
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, device="cuda"),)
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(AddOne().eval().cuda(), example),
        arg_inputs=example,
        min_block_size=1,
    )
    ((name, engine_module),) = [
        (name, module)
        for name, module in compiled.named_children()
        if isinstance(module, TorchTensorRTModule)
    ]

    def wrap(**plugin_ops):
        setattr(
            compiled,
            name,
            TorchTensorRTModule(
                engine_module.serialized_engine,
                input_binding_names=engine_module.input_binding_names,
                output_binding_names=engine_module.output_binding_names,
                settings=engine_module.settings,
                symbolic_shape_expressions=engine_module.symbolic_shape_expressions,
                **plugin_ops,
            ),
        )

    wrap()
    with pytest.raises(RuntimeError, match="without pytorch_plugin_ops"):
        torch_tensorrt.save(
            compiled,
            str(tmp_path / "unknown.pte"),
            output_format="executorch",
            arg_inputs=example,
            retrace=False,
        )

    wrap(pytorch_plugin_ops=[])
    torch_tensorrt.save(
        compiled,
        str(tmp_path / "plugin_free.pte"),
        output_format="executorch",
        arg_inputs=example,
        retrace=False,
    )
    assert (
        torch_tensorrt.executorch.backend.get_backend_id().encode()
        in (tmp_path / "plugin_free.pte").read_bytes()
    )


@pytest.mark.unit
def test_program_without_inputs_exports_a_pte(tmp_path):
    """With no user inputs, lift() has only the TensorRT engine to turn into an input."""

    class Noise(torch.nn.Module):
        def forward(self):
            # The random draw stays in PyTorch, so the engine gets its result as input.
            return torch.randn(50, 32, device="cuda") * 2 + 1

    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(Noise().eval(), ()), arg_inputs=(), min_block_size=1
    )
    assert any("_run_on_acc" in name for name, _ in compiled.named_children())
    output = tmp_path / "noise.pte"

    torch_tensorrt.save(
        compiled, str(output), output_format="executorch", retrace=False
    )

    assert (
        torch_tensorrt.executorch.backend.get_backend_id().encode()
        in output.read_bytes()
    )


@pytest.mark.unit
def test_a_single_engine_module_saves_and_runs_like_the_eager_model(tmp_path):
    """compile(require_full_compilation=True) returns a fully supported graph as one
    engine module, not a GraphModule, and save() has to take that too."""
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    class AddMul(torch.nn.Module):
        def forward(self, x, y):
            return x * y + x

    model = AddMul().eval().cuda()
    inputs = (torch.randn(2, 8, device="cuda"), torch.randn(2, 8, device="cuda"))
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=inputs,
        min_block_size=1,
        require_full_compilation=True,
    )
    assert isinstance(compiled, TorchTensorRTModule)
    pte = tmp_path / "model.pte"
    with pytest.raises(ValueError, match="no graph to save without retracing"):
        torch_tensorrt.save(
            compiled, str(pte), output_format="executorch", retrace=False
        )

    with pytest.raises(ValueError, match="so it needs example inputs"):
        torch_tensorrt.save(compiled, str(pte), output_format="executorch")

    torch_tensorrt.save(
        compiled, str(pte), output_format="executorch", arg_inputs=inputs
    )

    pytest.importorskip("torch_tensorrt_executorch_runtime")
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(pte).load_method("forward")
    (actual,) = method.execute([tensor.cpu() for tensor in inputs])
    torch.testing.assert_close(actual.cpu(), model(*inputs).cpu())


@pytest.mark.unit
def test_save_refuses_a_float64_engine_compiled_without_truncate_double(tmp_path):
    """TensorRT binds a float64 input as float32, which the PyTorch runtime refuses
    when called, so the save refuses it too and truncate_double=True still saves."""

    class AffineDouble(torch.nn.Module):
        def forward(self, value):
            return value * 2 + 1

    example = (torch.ones(3, dtype=torch.float64, device="cuda"),)
    exported = torch.export.export(AffineDouble().eval(), example)
    compiled = torch_tensorrt.dynamo.compile(
        exported, arg_inputs=example, min_block_size=1
    )
    with pytest.raises(ValueError, match="engine input 'value' is torch.float64"):
        torch_tensorrt.save(
            compiled,
            str(tmp_path / "double.pte"),
            output_format="executorch",
            arg_inputs=example,
            retrace=False,
        )

    truncated = torch_tensorrt.dynamo.compile(
        exported, arg_inputs=example, min_block_size=1, truncate_double=True
    )
    output = tmp_path / "truncated.pte"
    torch_tensorrt.save(
        truncated,
        str(output),
        output_format="executorch",
        arg_inputs=example,
        retrace=False,
    )
    assert (
        torch_tensorrt.executorch.backend.get_backend_id().encode()
        in output.read_bytes()
    )


@pytest.mark.unit
def test_lowering_stores_the_staged_engine_bytes_as_named_data(monkeypatch, caplog):
    """The rewrite stages each engine as ``bytes``, and lowering must hand that same
    object to named data. A ``detach()`` or ``state_dict()`` on the way drops it,
    and preprocess then copies the engine, holding it twice during the save."""
    import logging

    from executorch.exir.lowered_backend_module import LoweredBackendModule
    from torch_tensorrt.executorch import _export_utils
    from torch_tensorrt.executorch import backend as backend_module

    staged = []
    real_engine_bytes_tensor = _export_utils.engine_bytes_tensor

    def recording(engine_bytes):
        staged.append(engine_bytes)
        return real_engine_bytes_tensor(engine_bytes)

    monkeypatch.setattr(_export_utils, "engine_bytes_tensor", recording)
    monkeypatch.setattr(backend_module, "_warned_engine_copy", False)

    class AddOne(torch.nn.Module):
        def forward(self, value):
            return value + 1

    example = (torch.randn(2, 3, 4, 4, device="cuda"),)
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(AddOne().eval().cuda(), example),
        arg_inputs=example,
        min_block_size=1,
    )
    with caplog.at_level(logging.WARNING, logger=backend_module.__name__):
        edge = torch_tensorrt.executorch.export(compiled, arg_inputs=example)

    named = [
        buffer
        for module in edge.exported_program().graph_module.modules()
        if isinstance(module, LoweredBackendModule)
        for buffer in module.named_data_store_output.buffers
    ]
    assert staged and named
    assert all(any(buffer is engine for engine in staged) for buffer in named)
    assert _export_utils.ENGINE_BYTES_ATTR not in caplog.text


@pytest.mark.unit
def test_export_preserves_independent_method_mapping(monkeypatch):
    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()
    export_module, lower = _patch_lowering(monkeypatch)
    prefill_extra = object()
    decode_extra = object()
    prefill_spec = object()
    decode_spec = object()

    export_module.export(
        {"prefill": prefill, "decode": decode},
        partitioners={"prefill": [prefill_extra], "decode": [decode_extra]},
        compile_specs={"prefill": [prefill_spec], "decode": [decode_spec]},
    )

    assert lower.call_args.args == (
        {"prefill": ("rewritten", prefill), "decode": ("rewritten", decode)},
    )
    pipelines = lower.call_args.kwargs["partitioner"]
    assert pipelines["prefill"][0].compile_specs == [prefill_spec]
    assert pipelines["prefill"][1:] == [prefill_extra]
    assert pipelines["decode"][0].compile_specs == [decode_spec]
    assert pipelines["decode"][1:] == [decode_extra]


@pytest.mark.unit
def test_export_hands_each_method_its_own_resolved_engines(monkeypatch):
    """Validation resolves every method up front, so the handoff can be misrouted.

    A swap would write one method's engine into another method's graph, and the .pte
    would still look well formed, so pin the pairing here rather than downstream.
    """
    export_module, _ = _patch_lowering(monkeypatch)
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()
    method_names = {id(prefill): "prefill", id(decode): "decode"}

    def validate(program, resolved=None):
        resolved["engine_node"] = method_names[id(program)]
        return 1

    handoffs = {}

    def rewrite(program, resolved=None):
        handoffs[method_names[id(program)]] = resolved["engine_node"]
        return ("rewritten", program)

    monkeypatch.setattr(export_utils, "validate_engine_program", validate)
    monkeypatch.setattr(export_utils, "replace_execute_engine", rewrite)

    export_module.export({"prefill": prefill, "decode": decode})

    assert handoffs == {"prefill": "prefill", "decode": "decode"}


@pytest.mark.unit
def test_export_releases_a_methods_engines_once_it_is_rewritten(monkeypatch):
    """Engine payloads are the largest values here, so a rewritten method must free them."""
    export_module, _ = _patch_lowering(monkeypatch)
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Payload:
        """A weak-referenceable stand-in for one method's engine bytes."""

    first = FakeExportedProgram()
    second = FakeExportedProgram()
    method_names = {id(first): "first", id(second): "second"}
    payloads = {}

    def validate(program, resolved=None):
        payload = Payload()
        payloads[method_names[id(program)]] = weakref.ref(payload)
        resolved["engine"] = payload
        return 1

    live_payloads = []

    def rewrite(program, resolved=None):
        gc.collect()
        live_payloads.append(
            (
                method_names[id(program)],
                sorted(name for name, ref in payloads.items() if ref() is not None),
            )
        )
        return ("rewritten", program)

    monkeypatch.setattr(export_utils, "validate_engine_program", validate)
    monkeypatch.setattr(export_utils, "replace_execute_engine", rewrite)

    export_module.export({"first": first, "second": second})

    # Every method is validated before any is rewritten, so both payloads are live
    # for the first rewrite; the first one must be gone before the second rewrite.
    assert live_payloads == [
        ("first", ["first", "second"]),
        ("second", ["second"]),
    ]


@pytest.mark.unit
def test_stage_exported_program_isolates_structure_and_shares_payloads():
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            return x + self.weight

    program = torch.export.export(Model(), (torch.ones(2),))

    class Metadata(NamedTuple):
        shape: tuple[int, ...]
        dtype: torch.dtype

    first_node = next(iter(program.graph.nodes))
    first_node.meta["nested"] = {"items": ["source"]}
    first_node.meta["tensor_meta"] = Metadata((2,), torch.float32)
    # A real tensor in node metadata is a payload, so it must survive staging as the
    # same object even though the dict around it is copied.
    payload = torch.ones(3)
    first_node.meta["payload"] = {"tensor": payload}
    program.graph_module.meta["nested"] = {"items": ["source"]}
    source_input_specs = list(program.graph_signature.input_specs)
    staged = export_utils.stage_exported_program(program)

    assert staged is not program
    assert staged.graph_module is not program.graph_module
    assert staged.graph is not program.graph
    assert staged.state_dict is not program.state_dict
    assert staged.constants is not program.constants
    assert staged.graph_signature is not program.graph_signature
    assert staged.graph_signature.input_specs is not program.graph_signature.input_specs
    assert staged.state_dict["weight"] is program.state_dict["weight"]
    assert isinstance(next(iter(staged.graph.nodes)).meta["tensor_meta"], Metadata)
    staged_payload = next(iter(staged.graph.nodes)).meta["payload"]
    assert staged_payload is not first_node.meta["payload"]
    assert staged_payload["tensor"] is payload

    staged.graph_signature.input_specs.pop()
    assert program.graph_signature.input_specs == source_input_specs
    staged.state_dict["staged_only"] = torch.zeros(1)
    staged.graph_module.meta["staged_only"] = True
    staged.graph_module.meta["nested"]["items"].append("staged")
    next(iter(staged.graph.nodes)).meta["nested"]["items"].append("staged")
    assert "staged_only" not in program.state_dict
    assert "staged_only" not in program.graph_module.meta
    assert program.graph_module.meta["nested"]["items"] == ["source"]
    assert first_node.meta["nested"]["items"] == ["source"]


@pytest.mark.unit
def test_stage_exported_program_supports_dynamic_shapes():
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.lin(x) * x.shape[0]

    batch = torch.export.Dim("batch", min=1, max=32)
    program = torch.export.export(
        Model(), (torch.randn(2, 4),), dynamic_shapes={"x": {0: batch}}
    )
    assert program.range_constraints

    staged = export_utils.stage_exported_program(program)

    # Symbolic metadata stays bound to the original ShapeEnv, so it must be shared
    # rather than copied for the staged program to remain consistent.
    # Symbolic leaves stay bound to the original ShapeEnv, so they must be shared
    # rather than copied for the staged program to remain consistent. The container
    # holding them is still copied so the caller's metadata cannot be mutated.
    source_nodes = {node.name: node for node in program.graph.nodes}
    symbolic_shared = 0
    for node in staged.graph.nodes:
        source_node = source_nodes[node.name]
        for key, source_value in source_node.meta.items():
            source_leaves = [
                leaf
                for leaf in torch.utils._pytree.tree_leaves(source_value)
                if isinstance(leaf, (torch.SymInt, torch.SymFloat, torch.SymBool))
                or (isinstance(leaf, torch.Tensor) and is_fake(leaf))
            ]
            if not source_leaves:
                continue
            staged_leaves = torch.utils._pytree.tree_leaves(node.meta[key])
            for leaf in source_leaves:
                assert any(leaf is staged_leaf for staged_leaf in staged_leaves)
            symbolic_shared += 1
    assert symbolic_shared

    assert staged.graph_module is not program.graph_module
    assert staged.state_dict["lin.weight"] is program.state_dict["lin.weight"]


@pytest.mark.unit
def test_stage_exported_program_keeps_names_shadowing_builtins():
    """Node copying renames any node named after a Python builtin.

    ``input`` is a common forward argument name, and losing it would desynchronize
    the staged graph from its signature. The rename also cascades: a placeholder
    named ``sum`` becomes ``sum_1``, which pushes the ``torch.sum`` node that already
    holds ``sum_1`` to ``sum_2``, so restoring placeholders alone is not enough.
    """
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Model(torch.nn.Module):
        def forward(self, input, sum):
            return torch.sum(input) + sum

    program = torch.export.export(Model(), (torch.randn(4), torch.randn(4)))
    source_names = [node.name for node in program.graph.nodes]
    assert {"input", "sum", "sum_1"} <= set(source_names)

    staged = export_utils.stage_exported_program(program)
    assert [node.name for node in staged.graph.nodes] == source_names
    assert [node.name for node in staged.graph.nodes if node.op == "placeholder"] == [
        spec.arg.name for spec in staged.graph_signature.input_specs
    ]

    arguments = (torch.randn(4), torch.randn(4))
    assert torch.equal(staged.module()(*arguments), program.module()(*arguments))


@pytest.mark.unit
def test_stage_exported_program_copies_containers_holding_symbolic_leaves():
    """A container in node.meta must not be shared just because it holds a leaf.

    A multi-output op stores a list of fake tensors in meta["val"]. Sharing that
    list wholesale would let an Edge transform mutate the caller's program.
    """
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Model(torch.nn.Module):
        def forward(self, x):
            first, second = torch.chunk(x, 2, dim=1)
            return first + second

    program = torch.export.export(Model(), (torch.randn(8, 4),))
    container_nodes = [
        node
        for node in program.graph.nodes
        if isinstance(node.meta.get("val"), (list, tuple))
    ]
    assert container_nodes, "expected a multi-output op with a list-valued meta"

    staged = export_utils.stage_exported_program(program)
    staged_nodes = {node.name: node for node in staged.graph.nodes}

    for source_node in container_nodes:
        source_value = source_node.meta["val"]
        staged_value = staged_nodes[source_node.name].meta["val"]
        assert staged_value is not source_value
        for source_leaf, staged_leaf in zip(source_value, staged_value):
            assert staged_leaf is source_leaf


@pytest.mark.unit
def test_stage_exported_program_discards_a_failed_copy_from_the_memo():
    """A meta value deepcopy gives up on must not corrupt the next value.

    deepcopy registers a copy in the memo before it fills the copy in, so a value
    that raises halfway leaves a truncated copy behind. Any later value reaching the
    same object would then get that truncated copy instead of a faithful one.
    """
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Uncopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("this value cannot be copied")

    graph = torch.fx.Graph()
    first = graph.placeholder("first")
    second = graph.placeholder("second")
    graph.output(first)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    shared = ["kept", Uncopyable()]
    nodes = {node.name: node for node in graph_module.graph.nodes}
    nodes["first"].meta["shared"] = shared
    nodes["second"].meta["holder"] = {"shared": shared}

    staged = export_utils._stage_graph_module(graph_module, {})

    staged_nodes = {node.name: node for node in staged.graph.nodes}
    # Both values reach the Uncopyable, so both fall back to sharing the source.
    assert staged_nodes["first"].meta["shared"] is shared
    assert staged_nodes["second"].meta["holder"]["shared"] is shared


@pytest.mark.unit
def test_stage_exported_program_clones_nested_graph_modules():
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")

    class Leaf(torch.nn.Module):
        def forward(self, x):
            return x + 1

    root = torch.fx.Graph()
    x = root.placeholder("x")
    call = root.call_module("nested", (x,))
    root.output(call)
    nested = torch.fx.symbolic_trace(Leaf())
    graph_module = torch.fx.GraphModule({"nested": nested}, root)
    nested_node = next(iter(graph_module.nested.graph.nodes))
    nested_payload = torch.ones(1)
    nested_node.meta["nested"] = {
        "items": ["source"],
        "payload": nested_payload,
    }
    payload_memo = export_utils._payload_sharing_memo(
        SimpleNamespace(graph_module=graph_module, state_dict={}, constants={})
    )
    staged = export_utils._stage_graph_module(graph_module, payload_memo)

    assert staged.nested is not graph_module.nested
    staged.nested.meta["staged_only"] = True
    next(iter(staged.nested.graph.nodes)).meta["nested"]["items"].append("staged")
    staged_nested_meta = next(iter(staged.nested.graph.nodes)).meta["nested"]
    assert staged_nested_meta["payload"] is nested_payload
    assert "staged_only" not in graph_module.nested.meta
    assert nested_node.meta["nested"]["items"] == ["source"]


@pytest.mark.unit
def test_stage_exported_program_shares_a_lifted_engine():
    """A lifted engine reaches both the graph and the signature, and must be shared.

    It arrives as a FakeScriptObject, which is not a torch.ScriptObject, and copying
    one reaches the engine it wraps: a serialize plus a deserialize per copy.
    """
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    program, engine_node, engine, fake_engine = _lifted_engine_program()

    staged = export_utils.stage_exported_program(program)

    staged_nodes = {node.name: node for node in staged.graph_module.graph.nodes}
    assert staged_nodes[engine_node.name].meta["val"] is fake_engine
    custom_obj_specs = [
        spec
        for spec in staged.graph_signature.input_specs
        if spec.kind == InputKind.CUSTOM_OBJ
    ]
    assert len(custom_obj_specs) == 1
    assert custom_obj_specs[0].arg.fake_val is fake_engine
    assert staged.constants["engine_fqn"] is fake_engine
    assert engine.serializations == 0


@pytest.mark.unit
def test_export_prepares_compiled_graph_module(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    prepared = FakeExportedProgram()
    prepare = MagicMock(return_value=prepared)
    monkeypatch.setattr(export_module, "_prepare_graph_module", prepare)
    inputs = [torch.ones(1)]

    export_module.export(graph_module, arg_inputs=inputs, retrace=False)

    prepare.assert_called_once_with(
        graph_module,
        arg_inputs=inputs,
        kwarg_inputs=None,
        dynamic_shapes=None,
        retrace=False,
        share_tensors=True,
    )
    assert lower.call_args.args == (("rewritten", prepared),)


@pytest.mark.unit
@pytest.mark.parametrize("input_option", ["inputs", "arg_inputs"])
def test_export_forwards_input_alias(monkeypatch, input_option):
    export_module, _ = _patch_lowering(monkeypatch)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    prepared = FakeExportedProgram()
    prepare = MagicMock(return_value=prepared)
    monkeypatch.setattr(export_module, "_prepare_graph_module", prepare)
    example_inputs = [torch.ones(1)]

    export_module.export(graph_module, **{input_option: example_inputs}, retrace=False)

    prepare.assert_called_once_with(
        graph_module,
        arg_inputs=example_inputs,
        kwarg_inputs=None,
        dynamic_shapes=None,
        retrace=False,
        share_tensors=True,
    )


@pytest.mark.unit
def test_export_rejects_inputs_and_arg_inputs(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())

    with pytest.raises(ValueError, match="mutually exclusive"):
        export_module.export(
            graph_module,
            inputs=[torch.ones(1)],
            arg_inputs=[torch.ones(1)],
        )

    lower.assert_not_called()


@pytest.mark.unit
def test_export_rejects_unsupported_platform(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    monkeypatch.setattr(export_module.platform, "system", lambda: "Darwin")
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())

    with pytest.raises(ValueError, match="supports Linux and Windows x86-64"):
        export_module.export(graph_module)

    lower.assert_not_called()


@pytest.mark.unit
def test_prepare_graph_module_preserves_tensor_keyword_inputs(monkeypatch):
    # Runtime gate (not a module-level skipif, which resolves at collection time and is
    # fragile on remote-GPU runners): this one needs a tensor already on the GPU.
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    exported = FakeExportedProgram()
    export_graph_module = MagicMock(return_value=exported)
    keyword_tensor = torch.ones(2, device="cuda")
    monkeypatch.setattr("torch_tensorrt.dynamo._exporter.export", export_graph_module)
    monkeypatch.setattr(
        "torch_tensorrt.dynamo._defaults.default_device",
        lambda: torch.device("cuda"),
    )

    assert (
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(),
            kwarg_inputs={"mask": keyword_tensor},
            dynamic_shapes=None,
            retrace=True,
        )
        is exported
    )
    assert (
        export_graph_module.call_args.kwargs["kwarg_inputs"]["mask"] is keyword_tensor
    )


@pytest.mark.unit
def test_export_allows_zero_engine_program(monkeypatch):
    program = FakeExportedProgram()
    export_module, lower = _patch_lowering(monkeypatch, {program: 0})

    assert export_module.export(program) is lower.return_value
    lowered_partitioners = lower.call_args.kwargs["partitioner"]
    assert len(lowered_partitioners) == 1
    assert isinstance(lowered_partitioners[0], FakeTensorRTPartitioner)


@pytest.mark.unit
def test_export_rejects_duplicate_program_identity_before_validation(monkeypatch):
    program = FakeExportedProgram()
    export_module, lower = _patch_lowering(monkeypatch)
    validate = MagicMock(return_value=1)
    monkeypatch.setattr(
        "torch_tensorrt.executorch._export_utils.validate_engine_program", validate
    )

    with pytest.raises(ValueError, match="same ExportedProgram object"):
        export_module.export({"prefill": program, "decode": program})

    validate.assert_not_called()
    lower.assert_not_called()


@pytest.mark.unit
def test_export_validates_all_methods_before_rewriting(monkeypatch):
    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()
    export_module, lower = _patch_lowering(monkeypatch)
    validate = MagicMock(side_effect=[1, RuntimeError("decode is invalid")])
    replace = MagicMock()
    monkeypatch.setattr(
        "torch_tensorrt.executorch._export_utils.validate_engine_program", validate
    )
    monkeypatch.setattr(
        "torch_tensorrt.executorch._export_utils.replace_execute_engine", replace
    )

    with pytest.raises(RuntimeError, match="decode is invalid"):
        export_module.export({"prefill": prefill, "decode": decode})

    replace.assert_not_called()
    lower.assert_not_called()


@pytest.mark.unit
def test_export_rewrite_failure_leaves_sources_unchanged(monkeypatch):
    import executorch.exir
    import torch_tensorrt.executorch as executorch_api
    import torch_tensorrt.executorch._export_utils as export_utils

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1

    prefill = torch.export.export(Model(), (torch.ones(1),))
    decode = torch.export.export(Model(), (torch.ones(1),))
    original_codes = {
        "prefill": prefill.graph_module.code,
        "decode": decode.graph_module.code,
    }
    original_state_keys = {
        "prefill": set(prefill.state_dict),
        "decode": set(decode.state_dict),
    }

    monkeypatch.setattr(
        export_utils, "validate_engine_program", lambda program, resolved=None: 1
    )
    monkeypatch.setattr(executorch_api, "TensorRTPartitioner", FakeTensorRTPartitioner)
    monkeypatch.setattr(executorch_api, "get_edge_compile_config", lambda: "default")
    lower = MagicMock()
    monkeypatch.setattr(executorch.exir, "to_edge_transform_and_lower", lower)
    call_count = 0

    def fail_second_rewrite(program, resolved=None):
        nonlocal call_count
        call_count += 1
        program.state_dict["staged_only"] = torch.zeros(1)
        program.graph_module.meta["staged_only"] = True
        if call_count == 2:
            raise RuntimeError("rewrite failed")
        return program

    monkeypatch.setattr(export_utils, "replace_execute_engine", fail_second_rewrite)

    with pytest.raises(RuntimeError, match="rewrite failed"):
        executorch_api.export({"prefill": prefill, "decode": decode})

    assert prefill.graph_module.code == original_codes["prefill"]
    assert decode.graph_module.code == original_codes["decode"]
    assert set(prefill.state_dict) == original_state_keys["prefill"]
    assert set(decode.state_dict) == original_state_keys["decode"]
    assert "staged_only" not in prefill.graph_module.meta
    assert "staged_only" not in decode.graph_module.meta
    lower.assert_not_called()


@pytest.mark.unit
def test_export_lowering_failure_leaves_source_unchanged(monkeypatch):
    import executorch.exir
    import torch_tensorrt.executorch as executorch_api
    import torch_tensorrt.executorch._export_utils as export_utils

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1

    source = torch.export.export(Model(), (torch.ones(1),))
    original_code = source.graph_module.code
    original_state_keys = set(source.state_dict)

    monkeypatch.setattr(
        export_utils, "validate_engine_program", lambda program, resolved=None: 1
    )
    monkeypatch.setattr(executorch_api, "TensorRTPartitioner", FakeTensorRTPartitioner)
    monkeypatch.setattr(executorch_api, "get_edge_compile_config", lambda: "default")

    def mutate_staged_program(program, resolved=None):
        program.state_dict["staged_only"] = torch.zeros(1)
        program.graph_module.meta["staged_only"] = True
        return program

    monkeypatch.setattr(export_utils, "replace_execute_engine", mutate_staged_program)
    monkeypatch.setattr(
        executorch.exir,
        "to_edge_transform_and_lower",
        MagicMock(side_effect=RuntimeError("lowering failed")),
    )

    with pytest.raises(RuntimeError, match="lowering failed"):
        executorch_api.export(source)

    assert source.graph_module.code == original_code
    assert set(source.state_dict) == original_state_keys
    assert "staged_only" not in source.graph_module.meta


@pytest.mark.unit
def test_export_accepts_false_retrace_for_exported_program(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    program = FakeExportedProgram()

    export_module.export(program, retrace=False)

    assert lower.call_args.args == (("rewritten", program),)


@pytest.mark.unit
def test_export_rejects_true_retrace_for_exported_program(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    program = FakeExportedProgram()

    with pytest.raises(ValueError, match="already-exported program"):
        export_module.export(program, retrace=True)

    lower.assert_not_called()


@pytest.mark.unit
def test_export_normalizes_none_per_method_values(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)
    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()

    export_module.export(
        {"prefill": prefill, "decode": decode},
        partitioners={"prefill": None},
        compile_specs={"decode": None},
    )

    pipelines = lower.call_args.kwargs["partitioner"]
    assert len(pipelines["prefill"]) == 1
    assert len(pipelines["decode"]) == 1
    assert pipelines["prefill"][0].compile_specs == []
    assert pipelines["decode"][0].compile_specs == []


@pytest.mark.unit
@pytest.mark.parametrize("as_mapping", [False, True])
def test_export_rejects_shared_method_named_partitioner(monkeypatch, as_mapping):
    """Sharing an instance whose specs name a method tags both methods alike.

    The partitioner holds its compile specs from construction, so both methods would be
    tagged with the same method name and the delegates would look up the wrong one.
    """
    export_module, lower = _patch_lowering(monkeypatch)
    shared = SimpleNamespace(
        delegation_spec=SimpleNamespace(
            compile_specs=[SimpleNamespace(key="method_name", value=b"prefill")]
        )
    )
    partitioners = {"prefill": [shared], "decode": [shared]} if as_mapping else [shared]

    # Sharing it puts it under 'decode' too, where its declared name no longer
    # matches, so the mismatch is what reports first.
    with pytest.raises(ValueError, match="name method 'prefill'"):
        export_module.export(
            {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
            partitioners=partitioners,
        )

    lower.assert_not_called()


@pytest.mark.unit
def test_export_rejects_a_partitioner_naming_another_method(monkeypatch):
    """A partitioner filed under one method must not name a different one.

    Its compile specs decide the label the delegate carries, so a mismatch emits a
    program whose delegate looks up the wrong compiled method at runtime.
    """
    export_module, lower = _patch_lowering(monkeypatch)

    def named(method):
        return SimpleNamespace(
            delegation_spec=SimpleNamespace(
                compile_specs=[
                    SimpleNamespace(key="method_name", value=method.encode())
                ]
            )
        )

    with pytest.raises(ValueError, match="name method 'decode'"):
        export_module.export(
            {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
            partitioners={"prefill": [named("decode")], "decode": [named("decode")]},
        )

    lower.assert_not_called()


@pytest.mark.unit
def test_export_rejects_a_mismatched_partitioner_for_a_single_method(monkeypatch):
    """One method can be wired incorrectly too, so the check must not need two methods."""
    export_module, lower = _patch_lowering(monkeypatch)
    wrong = SimpleNamespace(
        delegation_spec=SimpleNamespace(
            compile_specs=[SimpleNamespace(key="method_name", value=b"decode")]
        )
    )

    with pytest.raises(ValueError, match="name method 'decode'"):
        export_module.export(
            {"prefill": FakeExportedProgram()}, partitioners={"prefill": [wrong]}
        )

    lower.assert_not_called()


@pytest.mark.unit
def test_export_allows_shared_partitioner_without_a_method_name(monkeypatch):
    """A shared instance with no method name in its specs is allowed.

    ExecuTorch's own multi-method examples pass a single partitioner for several methods,
    so this must not be an error.
    """
    export_module, lower = _patch_lowering(monkeypatch)
    shared = object()

    export_module.export(
        {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
        partitioners={"prefill": [shared], "decode": [shared]},
    )

    lower.assert_called_once()


@pytest.mark.unit
def test_export_allows_shared_partitioners_for_single_method(monkeypatch):
    """A flat sequence stays valid when there is only one method to tag."""
    export_module, lower = _patch_lowering(monkeypatch)
    partitioner = object()

    export_module.export(FakeExportedProgram(), partitioners=[partitioner])

    pipeline = lower.call_args.kwargs["partitioner"]
    assert pipeline[-1] is partitioner


@pytest.mark.unit
def test_export_accepts_per_method_partitioner_instances(monkeypatch):
    """Each method keeps the partitioner instance it was given."""
    export_module, lower = _patch_lowering(monkeypatch)
    prefill_partitioner = object()
    decode_partitioner = object()

    export_module.export(
        {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
        partitioners={
            "prefill": [prefill_partitioner],
            "decode": [decode_partitioner],
        },
    )

    pipelines = lower.call_args.kwargs["partitioner"]
    assert pipelines["prefill"][-1] is prefill_partitioner
    assert pipelines["decode"][-1] is decode_partitioner


@pytest.mark.unit
def test_export_rejects_invalid_constant_method_names(monkeypatch):
    """Constant-method names are baked into the .pte, so reject unusable ones."""
    export_module, lower = _patch_lowering(monkeypatch)

    for bad_name in ("not an identifier", "1_leading_digit", ""):
        with pytest.raises(ValueError, match="valid Python identifiers"):
            export_module.export(FakeExportedProgram(), constant_methods={bad_name: 1})

    with pytest.raises(ValueError, match="valid Python identifiers"):
        export_module.export(FakeExportedProgram(), constant_methods={42: 1})

    lower.assert_not_called()


@pytest.mark.unit
def test_export_accepts_valid_constant_method_names(monkeypatch):
    export_module, lower = _patch_lowering(monkeypatch)

    export_module.export(
        FakeExportedProgram(), constant_methods={"get_vocab_size": 256}
    )

    assert lower.call_args.kwargs["constant_methods"] == {"get_vocab_size": 256}


@pytest.mark.unit
def test_export_normalizes_mapping_transform_passes_to_dict(monkeypatch):
    """ExecuTorch dispatches per-method passes on isinstance(passes, dict).

    A Mapping that is not a dict matches none of its branches and reaches a KeyError
    on the first method, so it must be normalized before being forwarded.
    """
    from collections.abc import Mapping as AbcMapping

    class CustomMapping(AbcMapping):
        def __init__(self, data):
            self._data = data

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    export_module, lower = _patch_lowering(monkeypatch)
    passes = ["a-pass"]

    export_module.export(
        {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
        transform_passes=CustomMapping({"prefill": passes}),
    )

    forwarded = lower.call_args.kwargs["transform_passes"]
    assert type(forwarded) is dict
    # "decode" is filled in because ExecuTorch deep-copies every omitted method.
    assert forwarded == {"prefill": passes, "decode": []}


@pytest.mark.unit
def test_export_normalizes_empty_transform_passes_to_none(monkeypatch):
    """An empty mapping means no passes, so it must not reach ExecuTorch as a dict.

    ExecuTorch dispatches per-method passes on a dict and then looks up every method,
    so an empty dict raises KeyError for the first method instead of running no passes.
    """
    export_module, lower = _patch_lowering(monkeypatch)

    export_module.export({"forward": FakeExportedProgram()}, transform_passes={})

    assert lower.call_args.kwargs["transform_passes"] is None


@pytest.mark.unit
def test_export_fills_in_transform_passes_for_omitted_methods(monkeypatch):
    """ExecuTorch deep-copies every method a per-method pass dict leaves out.

    That copy duplicates the method's whole engine buffer. An empty pass list runs
    nothing and returns the same program, so the gaps are filled in here.
    """
    export_module, lower = _patch_lowering(monkeypatch)
    passes = ["a-pass"]

    export_module.export(
        {"prefill": FakeExportedProgram(), "decode": FakeExportedProgram()},
        transform_passes={"prefill": passes},
    )

    assert lower.call_args.kwargs["transform_passes"] == {
        "prefill": passes,
        "decode": [],
    }


@pytest.mark.unit
@pytest.mark.parametrize("container_type", [list, tuple])
def test_prepare_graph_module_infers_nested_dynamic_shapes(monkeypatch, container_type):
    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    _use_cpu_default_device(monkeypatch)

    class NestedModule(torch.nn.Module):
        def forward(self, nested):
            return nested[0]

    graph_module = torch.fx.symbolic_trace(NestedModule())
    exported = FakeExportedProgram()
    export_graph_module = MagicMock(return_value=exported)
    dynamic_input = torch_tensorrt.Input(
        min_shape=(1, 2),
        opt_shape=(2, 2),
        max_shape=(4, 2),
        name="nested",
    )
    monkeypatch.setattr("torch_tensorrt.dynamo._exporter.export", export_graph_module)

    assert (
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(container_type([dynamic_input]),),
            kwarg_inputs={},
            dynamic_shapes=None,
            retrace=False,
        )
        is exported
    )
    nested_shapes = export_graph_module.call_args.kwargs["dynamic_shapes"]["nested"]
    assert isinstance(nested_shapes, container_type)
    assert len(nested_shapes) == 1
    assert set(nested_shapes[0]) == {0}


@pytest.mark.unit
def test_prepare_graph_module_preserves_shared_dynamic_dimensions(monkeypatch):
    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    _use_cpu_default_device(monkeypatch)

    class SharedBatchModule(torch.nn.Module):
        def forward(self, left, right):
            return left + right

    graph_module = torch.fx.symbolic_trace(SharedBatchModule())
    exported = FakeExportedProgram()
    export_graph_module = MagicMock(return_value=exported)
    monkeypatch.setattr("torch_tensorrt.dynamo._exporter.export", export_graph_module)
    inputs = tuple(
        torch_tensorrt.Input(
            min_shape=(1, 2),
            opt_shape=(2, 2),
            max_shape=(4, 2),
            name=name,
            shared_dims={0: "batch"},
        )
        for name in ("left", "right")
    )

    assert (
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=inputs,
            kwarg_inputs={},
            dynamic_shapes=None,
            retrace=False,
        )
        is exported
    )
    dynamic_shapes = export_graph_module.call_args.kwargs["dynamic_shapes"]
    assert dynamic_shapes["left"][0] is dynamic_shapes["right"][0]


@pytest.mark.unit
def test_prepare_graph_module_requires_shapes_for_mixed_dynamic_inputs(monkeypatch):
    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    _use_cpu_default_device(monkeypatch)

    class MixedModule(torch.nn.Module):
        def forward(self, dynamic, static):
            return dynamic + static

    graph_module = torch.fx.symbolic_trace(MixedModule())
    dynamic_input = torch_tensorrt.Input(
        min_shape=(1,), opt_shape=(2,), max_shape=(4,), name="dynamic"
    )
    static_input = torch.ones(2)

    with pytest.raises(ValueError, match="require explicit dynamic_shapes"):
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(dynamic_input, static_input),
            kwarg_inputs={},
            dynamic_shapes=None,
            retrace=False,
        )

    exported = FakeExportedProgram()
    export_graph_module = MagicMock(return_value=exported)
    monkeypatch.setattr("torch_tensorrt.dynamo._exporter.export", export_graph_module)
    explicit_shapes = ({0: torch.export.Dim("batch", min=1, max=4)}, None)
    assert (
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(dynamic_input, static_input),
            kwarg_inputs={},
            dynamic_shapes=explicit_shapes,
            retrace=False,
        )
        is exported
    )
    assert export_graph_module.call_args.kwargs["dynamic_shapes"] is explicit_shapes


@pytest.mark.unit
def test_prepare_graph_module_does_not_infer_shapes_without_inputs(monkeypatch):
    export_module = importlib.import_module("torch_tensorrt.executorch._export")
    graph_module = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    exported = FakeExportedProgram()
    export_graph_module = MagicMock(return_value=exported)
    infer_args = MagicMock()
    infer_kwargs = MagicMock()
    monkeypatch.setattr("torch_tensorrt.dynamo._exporter.export", export_graph_module)
    monkeypatch.setattr(
        "torch_tensorrt.dynamo._tracer.get_dynamic_shapes_args", infer_args
    )
    monkeypatch.setattr(
        "torch_tensorrt.dynamo._tracer.get_dynamic_shapes_kwargs", infer_kwargs
    )

    assert (
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(),
            kwarg_inputs={},
            dynamic_shapes=None,
            retrace=False,
        )
        is exported
    )
    infer_args.assert_not_called()
    infer_kwargs.assert_not_called()
    assert export_graph_module.call_args.kwargs["dynamic_shapes"] is None


@pytest.mark.unit
def test_export_rejects_ambiguous_sources_and_options(monkeypatch):
    export_module, _ = _patch_lowering(monkeypatch)
    program = FakeExportedProgram()

    with pytest.raises(ValueError, match="already-exported program"):
        export_module.export(program, arg_inputs=[torch.ones(1)])
    with pytest.raises(TypeError, match="Compile nn.Module inputs"):
        export_module.export(torch.nn.Linear(1, 1))
    with pytest.raises(ValueError, match="unknown methods"):
        export_module.export({"forward": program}, partitioners={"missing": [object()]})
    with pytest.raises(ValueError, match="collide"):
        export_module.export({"forward": program}, constant_methods={"forward": 1})


@pytest.mark.unit
@pytest.mark.parametrize("option_name", ["partitioners", "compile_specs"])
def test_export_rejects_string_option_sequences(monkeypatch, option_name):
    export_module, _ = _patch_lowering(monkeypatch)
    program = FakeExportedProgram()

    with pytest.raises(TypeError, match=option_name):
        export_module.export(program, **{option_name: "invalid"})

    with pytest.raises(TypeError, match=option_name):
        export_module.export(
            {"forward": program}, **{option_name: {"forward": "invalid"}}
        )


@pytest.mark.unit
def test_prepare_graph_module_rejects_argument_mismatch(monkeypatch):
    export_module = importlib.import_module("torch_tensorrt.executorch._export")

    class OneInput(torch.nn.Module):
        def forward(self, x):
            return x

    graph_module = torch.fx.symbolic_trace(OneInput())
    with pytest.raises(TypeError):
        export_module._prepare_graph_module(
            graph_module,
            arg_inputs=(
                torch_tensorrt.Input((1,), name="x"),
                torch_tensorrt.Input((1,), name="extra"),
            ),
            kwarg_inputs={},
            dynamic_shapes=None,
            retrace=False,
        )


@pytest.mark.unit
def test_export_warns_for_multiple_engines(monkeypatch, caplog):
    program = FakeExportedProgram()
    export_module, _ = _patch_lowering(monkeypatch, {program: 2})

    export_module.export(program)
    assert "contains 2 TRT engine calls" in caplog.text


@pytest.mark.unit
def test_export_warns_that_copyback_buffers_load_uninitialized(monkeypatch, caplog):
    """Declaring a copy-back buffer mutated costs it its serialized initial value, and a
    model that reads the buffer before writing it needs to know. The warning has to be
    readable from a terminal with no source in view, so it names the buffers and says
    what ExecuTorch keeps of them. ExecuTorch's own emitter tells the same user, in the
    same export, that a pass puts the value back; the warning carries that name only
    together with the one thing upstream does not say about it -- see below.

    The declaration itself is stubbed out; it has its own coverage in
    ``test_executorch_export_declares_copyback_for_every_source_shape``, and running it
    over this stub program would only exercise the stub.
    """
    import torch_tensorrt.dynamo._exporter as dynamo_exporter

    program = FakeExportedProgram()
    program.graph_module.meta["_copyback_mutation_buffers"] = ["conv_state"]
    export_module, _ = _patch_lowering(monkeypatch)
    monkeypatch.setattr(
        dynamo_exporter, "_declare_aliased_kv_mutations_on_ep", lambda ep, **kw: ep
    )

    export_module.export(program)

    assert "conv_state" in caplog.text
    assert COPYBACK_WARNING_ANCHOR in caplog.text
    # The rule is conditional, and saying it unconditionally would be wrong for a
    # caller who has already supplied the pass: with et_init_buffer set the value is
    # in the .pte.
    assert 'unless a pass marks them meta["et_init_buffer"]' in caplog.text
    assert "starts from whatever the allocation held" in caplog.text
    # InitializedMutableBufferPass is ExecuTorch's own way to put a mutated buffer's
    # initial value back, and its emitter names the pass to this same user later in
    # this same export, saying nothing about where the buffer has to live. The pass
    # sets et_init_buffer, which makes the emitter serialize the buffer by reading it
    # host-side through ctypes.cast(spec.storage.data_ptr(), ...); that read segfaults
    # the process, rather than raising, whenever the buffer is CUDA-resident, which is
    # what exporting a model on CUDA leaves behind. Withholding the name withholds the
    # caveat and not the advice, so the name is allowed here -- but only in a message
    # that carries the caveat with it.
    naming = [
        record
        for record in caplog.records
        if "InitializedMutableBufferPass" in record.getMessage()
    ]
    assert naming
    for record in naming:
        assert "segfaults the export" in record.getMessage()


@pytest.mark.unit
def test_export_is_quiet_without_copyback_buffers(monkeypatch, caplog):
    """Every export would otherwise carry a caveat about a situation it is not in."""
    export_module, _ = _patch_lowering(monkeypatch)

    export_module.export(FakeExportedProgram())

    assert COPYBACK_WARNING_ANCHOR not in caplog.text


@pytest.mark.unit
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Torch-TensorRT runtime operators are not available",
)
def test_rewrite_reuses_resolved_metadata_instead_of_reading_it_again(monkeypatch):
    """The rewrite consumes the metadata validation resolved instead of reading it again.

    Reading an engine's metadata serializes it on a runtime without the metadata
    accessor, so re-reading it in both steps would double that cost. Staging hands the
    rewrite a different program object holding the same node names, so the two programs
    here are separate instances to match that.

    The engine bytes are a separate read the tensor path owns, not part of the metadata
    handoff: the record kept in ``resolved`` is metadata-only, so its ENGINE_IDX is
    empty and the rewrite must never source the bytes from it. On this accessor-less
    fake the tensor path falls back to one more full read, which is the second call
    below; with the accessors present neither call serializes at all.
    """
    export_utils = importlib.import_module("torch_tensorrt.executorch._export_utils")
    source, _, _, _ = _engine_program(lifted=False)
    staged, _, _, _ = _engine_program(lifted=False)

    calls = []
    real_resolve = export_utils.get_engine_info_from_state

    def counting_get_engine_info_from_state(engine_obj, *, metadata_only=False):
        calls.append(metadata_only)
        return real_resolve(engine_obj, metadata_only=metadata_only)

    monkeypatch.setattr(
        export_utils, "get_engine_info_from_state", counting_get_engine_info_from_state
    )

    resolved: dict = {}
    assert export_utils.validate_engine_program(source, resolved) == 1
    assert calls == [True], "validation reads metadata only, exactly once"

    # Staging preserves node identities, which is what lets the rewrite find the earlier
    # work on a different program object.
    assert [node.name for node in staged.graph_module.graph.nodes] == [
        node.name for node in source.graph_module.graph.nodes
    ]

    export_utils.replace_execute_engine(staged, resolved)

    # The metadata handoff means the rewrite never re-reads metadata; the one extra read
    # is the tensor path fetching the bytes, which it re-resolves rather than trusting
    # the metadata-only record. Without the handoff the first entry would repeat.
    assert calls == [True, False]


@pytest.mark.unit
def test_export_rejects_caller_set_zero_copy_compile_spec(monkeypatch):
    """The zero-copy key is reserved. export() sets it itself and only for the
    outputs it elided; a hand-set value would exempt the delegate from the
    output-binding check and could drop a real KV update silently.

    A bare list of compile specs is one unnamed list, but export() still fans it
    out per method, so the message names the method it landed on.
    """
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY

    export_module, lower = _patch_lowering(monkeypatch)
    with pytest.raises(ValueError, match="reserved key") as excinfo:
        export_module.export(
            FakeExportedProgram(),
            compile_specs=[CompileSpec(ZERO_COPY_KV_COMPILE_SPEC_KEY, b"[]")],
        )
    assert "compile_specs for 'forward'" in str(excinfo.value)


@pytest.mark.unit
def test_export_rejects_caller_set_zero_copy_compile_spec_per_method(monkeypatch):
    """The reserved-key rejection also covers the per-method mapping form, and
    names the one method whose list carries the key rather than the method the
    mapping happens to start with."""
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from torch_tensorrt.executorch.backend import ZERO_COPY_KV_COMPILE_SPEC_KEY

    export_module, lower = _patch_lowering(monkeypatch)
    prefill = FakeExportedProgram()
    decode = FakeExportedProgram()
    with pytest.raises(ValueError, match="reserved key") as excinfo:
        export_module.export(
            {"prefill": prefill, "decode": decode},
            partitioners={"prefill": [object()], "decode": [object()]},
            compile_specs={
                "prefill": [],
                "decode": [CompileSpec(ZERO_COPY_KV_COMPILE_SPEC_KEY, b"[]")],
            },
        )
    assert "compile_specs for 'decode'" in str(excinfo.value)
