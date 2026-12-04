# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import gc
import importlib.util
import os
import shutil

import pytest

executorch = pytest.importorskip("executorch.exir")

import torch  # noqa: E402
from torch_tensorrt.executorch.backend import get_backend_id  # noqa: E402


def _cuda_backend_available() -> bool:
    # find_spec() imports the parent packages of a dotted path and raises
    # ModuleNotFoundError if a parent is absent (it only returns None when the
    # parent exists but the leaf module doesn't). Guard against that so collection
    # still succeeds where executorch.backends.cuda isn't packaged.
    try:
        spec = importlib.util.find_spec("executorch.backends.cuda.cuda_partitioner")
    except ModuleNotFoundError:
        return False
    return spec is not None


CUDA_BACKEND_AVAILABLE = _cuda_backend_available()


def _nvcc_available() -> bool:
    # The AOTInductor compile in the CUDA backend needs nvcc. It's on PATH in a
    # standard CUDA install, but some environments ship the toolkit via CUDA_HOME
    # and the compile resolves nvcc from there rather than PATH -- accept either.
    if shutil.which("nvcc") is not None:
        return True
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:
        CUDA_HOME = None
    for home in (CUDA_HOME, os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if home and os.path.exists(os.path.join(home, "bin", "nvcc")):
            return True
    return False


def _skip_reason():
    # Building a coalesced TRT + CUDA .pte needs a GPU, ExecuTorch's CUDA backend,
    # and a CUDA toolkit (nvcc/ptxas) for the AOTInductor compile run during export.
    if not torch.cuda.is_available():
        return "CUDA GPU required for the CUDA backend"
    if not CUDA_BACKEND_AVAILABLE:
        return "executorch.backends.cuda not installed"
    if not _nvcc_available():
        return "nvcc required for the CUDA (AOTInductor) backend compile"
    return None


@pytest.fixture(autouse=True)
def requires_cuda_backend():
    # Evaluate the GPU/backend/nvcc gate at TEST RUNTIME, not at import. A
    # module-level pytest.mark.skipif is resolved during collection; on remote-GPU
    # runners collection happens off the GPU host, so the skip would be baked in
    # and the runner would never attach a GPU for the (pre-skipped) test.
    reason = _skip_reason()
    if reason is not None:
        pytest.skip(reason)


def _cuda_partitioner():
    """A ``CudaPartitioner`` catch-all so ops TensorRT does not take route to the
    ExecuTorch CUDA (AOTInductor) backend. This is the supported, flag-free way to
    build a coalesced TensorRT + CUDA ``.pte`` via ``save(partitioners=[...])``."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner

    return CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])


def _deserialize_program(pte_path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    return deserialize_pte_binary(pte_path.read_bytes()).program


def _delegate_ids(pte_path):
    """Backend ids of every delegate in the serialized program, in order."""
    program = _deserialize_program(pte_path)
    return [
        delegate.id for plan in program.execution_plan for delegate in plan.delegates
    ]


# NOTE: these tests are COMPOSITION-ONLY. They assert the serialized .pte carries
# both a TensorRTBackend and a CudaBackend delegate (and, below, that external
# CUDA weights are persisted as a .ptd). They do NOT load or run the program.
# Execution of a coalesced program is covered by the reference runner gate, see
# examples/torchtrt_executorch_example/export_coalesced.py and the third argument
# of .github/scripts/verify-executorch-reference-runner.sh.
#
# That gate builds its runner in portable mode. A coalesced ATen-mode .pte still
# cannot be loaded at the pinned ExecuTorch: memory-planned CUDA buffers come back
# with a CPU data pointer, so Method::init fails the CUDA backend's device check
# because tensor_parser_aten hardcodes CPU. A load-run-allclose test in ATen mode
# should be added once that runtime fix lands (follow-up). The weighted test below
# is further out of reach for the runner, which passes no NamedDataMap when it
# loads a method and so cannot read an external weights file at all.


def test_erfinv_routes_to_cuda_backend(tmp_path):
    """A genuinely TRT-unsupported op (erfinv) is routed to the CUDA backend via a
    CudaPartitioner catch-all -- no torch_executed_ops pin needed."""
    import torch_tensorrt

    # tanh keeps values in erfinv's (-1, 1) domain.
    class ErfinvModel(torch.nn.Module):
        def forward(self, x):
            return torch.cos(torch.erfinv(torch.tanh(x)))

    model = ErfinvModel().eval().to("cuda")
    inputs = (torch.randn(64, 64, device="cuda"),)
    exported = torch.export.export(model, inputs)
    trt_gm = torch_tensorrt.dynamo.compile(
        exported,
        inputs=list(inputs),
        min_block_size=1,
        truncate_double=True,
    )

    out = tmp_path / "erfinv_cuda.pte"
    torch_tensorrt.save(
        trt_gm,
        str(out),
        output_format="executorch",
        retrace=False,
        arg_inputs=list(inputs),
        partitioners=[_cuda_partitioner()],
    )

    delegate_ids = _delegate_ids(out)
    assert (
        "CudaBackend" in delegate_ids
    ), f"erfinv did not route to the CUDA backend; delegates={delegate_ids}"
    assert (
        get_backend_id() in delegate_ids
    ), f"tanh/cos were not delegated to TensorRT; delegates={delegate_ids}"


class _ReshapeFallback(torch.nn.Module):
    def forward(self, x):
        return x.view(3, 8).sin()


def test_trt_view_decomposition_exports_in_cuda_partition(tmp_path):
    """TRT's view rewrite must remain exportable in an excluded module."""
    import torch_tensorrt

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fallback = _ReshapeFallback()

        def forward(self, x):
            return self.fallback(x.tanh()).cos()

    inputs = (torch.randn(2, 3, 4, device="cuda"),)
    model = Model().eval().cuda()
    trt_gm = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        inputs=list(inputs),
        min_block_size=1,
        torch_executed_modules={
            f"{_ReshapeFallback.__module__}.{_ReshapeFallback.__qualname__}"
        },
    )
    assert any(
        node.target == torch.ops.aten._reshape_copy.default
        for module in trt_gm.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
    ), "test must exercise the TRT view decomposition in a fallback region"
    source_graphs = [
        str(module.graph)
        for module in trt_gm.modules()
        if isinstance(module, torch.fx.GraphModule)
    ]
    out = tmp_path / "reshape_cuda.pte"
    torch_tensorrt.save(
        trt_gm,
        str(out),
        output_format="executorch",
        retrace=False,
        arg_inputs=list(inputs),
        partitioners=[_cuda_partitioner()],
    )
    assert {"TensorRTBackend", "CudaBackend"} <= set(_delegate_ids(out))
    assert source_graphs == [
        str(module.graph)
        for module in trt_gm.modules()
        if isinstance(module, torch.fx.GraphModule)
    ]


def test_weighted_partition_persists_external_data(tmp_path):
    """A CUDA partition that carries weights must have its external data persisted
    next to the .pte.

    The CUDA (AOTInductor) backend emits weights as external named data
    (save_data_externally). If save() only writes the .pte and not the .ptd data
    file, the blob is lost and the program cannot load. Here mm(x, w) carries a
    weight and is pinned out of TensorRT via torch_executed_ops, so it lands on the
    CudaPartitioner and its weight becomes external CUDA data; tanh/cos stay on
    TensorRT. We assert a .ptd is written alongside the .pte."""
    import torch_tensorrt

    class WeightedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(64, 64))

        def forward(self, x):
            x = torch.mm(x, self.w)
            x = torch.tanh(x)
            return torch.cos(x)

    model = WeightedModel().eval().to("cuda")
    inputs = (torch.randn(64, 64, device="cuda"),)
    exported = torch.export.export(model, inputs)
    # Pin mm out of TensorRT so its weight lands on the CudaPartitioner catch-all
    # and is emitted as external CUDA data; tanh/cos still go to TensorRT.
    trt_gm = torch_tensorrt.dynamo.compile(
        exported,
        inputs=list(inputs),
        min_block_size=1,
        truncate_double=True,
        torch_executed_ops={"torch.ops.aten.mm.default"},
    )

    out = tmp_path / "weighted_cuda.pte"
    torch_tensorrt.save(
        trt_gm,
        str(out),
        output_format="executorch",
        retrace=False,
        arg_inputs=list(inputs),
        partitioners=[_cuda_partitioner()],
    )

    assert out.exists()
    delegate_ids = _delegate_ids(out)
    assert (
        get_backend_id() in delegate_ids
    ), f"tanh/cos were not delegated to TensorRT; delegates={delegate_ids}"
    assert (
        "CudaBackend" in delegate_ids
    ), f"the pinned mm did not route to the CUDA backend; delegates={delegate_ids}"
    # Regression guard for dropped external CUDA weights: the .ptd data file must
    # be written next to the .pte.
    ptd_files = list(tmp_path.glob("*.ptd"))
    assert ptd_files, f"no external .ptd data file was written next to {out}"
    assert all(
        p.stat().st_size > 0 for p in ptd_files
    ), f"external .ptd data file is empty: {ptd_files}"


@pytest.mark.parametrize("entry_point", ["save", "executorch.export"])
def test_low_memory_cuda_partition_keeps_the_compiled_modules_weights(
    entry_point, tmp_path
):
    """In low_memory_mode the CUDA backend frees the tensors it lowers. A weight that is
    already on the GPU is moved without a copy, so the program handed to ExecuTorch has
    to own its weights, or the save frees the compiled module's."""
    import torch_tensorrt
    import torch_tensorrt.executorch
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir.backend.compile_spec_schema import CompileSpec

    class WeightedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(64, 64))

        def forward(self, x):
            return torch.cos(torch.tanh(torch.mm(x, self.w)))

    model = WeightedModel().eval().to("cuda")
    inputs = (torch.randn(64, 64, device="cuda"),)
    with torch.no_grad():
        expected = model(*inputs)
    trt_gm = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        inputs=list(inputs),
        min_block_size=1,
        torch_executed_ops={"torch.ops.aten.mm.default"},
    )
    partitioner = CudaPartitioner(
        [
            CudaBackend.generate_method_name_compile_spec("forward"),
            CompileSpec("low_memory_mode", b"ON"),
        ]
    )
    if entry_point == "save":
        torch_tensorrt.save(
            trt_gm,
            str(tmp_path / "low_memory.pte"),
            output_format="executorch",
            arg_inputs=list(inputs),
            partitioners=[partitioner],
        )
    else:
        torch_tensorrt.executorch.export(trt_gm, partitioners=[partitioner])

    assert model.w.untyped_storage().nbytes() == model.w.nbytes
    with torch.no_grad():
        torch.testing.assert_close(trt_gm(*inputs), expected, rtol=1e-2, atol=1e-2)


def test_multimethod_trt_export_preserves_methods(tmp_path):
    """Independent TRT programs remain separate delegated methods after lowering."""
    import torch_tensorrt
    import torch_tensorrt.executorch

    class Prefill(torch.nn.Module):
        def forward(self, x):
            return torch.cos(x)

    class Decode(torch.nn.Module):
        def forward(self, x):
            return torch.tanh(x)

    inputs = (torch.randn(16, 16, device="cuda"),)
    programs = {}
    source_snapshots = {}
    for name, model in (
        ("prefill", Prefill()),
        ("decode", Decode()),
    ):
        exported = torch.export.export(model.eval().to("cuda"), inputs)
        trt_gm = torch_tensorrt.dynamo.compile(
            exported,
            inputs=list(inputs),
            min_block_size=1,
            truncate_double=True,
        )
        program = torch_tensorrt.dynamo._exporter.export(
            trt_gm,
            arg_inputs=inputs,
            use_legacy_exporter=False,
        )
        programs[name] = program
        source_snapshots[name] = (
            program.graph_module.code,
            tuple(program.state_dict),
            tuple(program.constants),
            tuple(node.target for node in program.graph.nodes),
        )

    edge = torch_tensorrt.executorch.export(programs)
    out = tmp_path / "multimethod_trt.pte"
    with out.open("wb") as output:
        edge.to_executorch().write_to_file(output)

    serialized = _deserialize_program(out)
    execution_plans = serialized.execution_plan
    assert {plan.name for plan in execution_plans} == {"prefill", "decode"}
    assert all(
        any(delegate.id == get_backend_id() for delegate in plan.delegates)
        for plan in execution_plans
    )
    # deserialize_pte_binary inlines every delegate segment, so processed.index always
    # indexes backend_delegate_data here.
    trt_payloads = {
        plan.name: serialized.backend_delegate_data[delegate.processed.index].data
        for plan in execution_plans
        for delegate in plan.delegates
        if delegate.id == get_backend_id()
    }
    assert len(trt_payloads) == 2
    assert (
        len(set(trt_payloads.values())) == 2
    ), "both methods carry the same engine, so one method's payload was reused"
    for name, program in programs.items():
        assert source_snapshots[name] == (
            program.graph_module.code,
            tuple(program.state_dict),
            tuple(program.constants),
            tuple(node.target for node in program.graph.nodes),
        )
        assert not any(key.startswith("_trt_engine_") for key in program.state_dict)


def test_graph_module_export_preserves_source(tmp_path):
    import torch_tensorrt
    import torch_tensorrt.executorch

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.cos(torch.tanh(x))

    inputs = (torch.randn(16, 16, device="cuda"),)
    exported = torch.export.export(Model().eval().to("cuda"), inputs)
    trt_gm = torch_tensorrt.dynamo.compile(
        exported,
        inputs=list(inputs),
        min_block_size=1,
        truncate_double=True,
    )
    source_code = trt_gm.code
    source_state = tuple(trt_gm.state_dict())
    source_attrs = tuple(name for name, _ in trt_gm.named_modules())

    edge = torch_tensorrt.executorch.export(
        trt_gm,
        arg_inputs=inputs,
        retrace=False,
    )
    out = tmp_path / "graph_module_trt.pte"
    with out.open("wb") as output:
        edge.to_executorch().write_to_file(output)

    assert get_backend_id() in _delegate_ids(out)
    assert trt_gm.code == source_code
    assert tuple(trt_gm.state_dict()) == source_state
    assert tuple(name for name, _ in trt_gm.named_modules()) == source_attrs
    assert not any(
        name.startswith("_trt_engine_") for name, _ in trt_gm.named_buffers()
    )


def test_trt_only_writes_no_ptd(tmp_path):
    """A TRT-only program (no CudaPartitioner) carries no external data, so no
    .ptd is written -- exercises the real write_to_file / _tensor_data path."""
    import torch_tensorrt

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.cos(torch.tanh(x))

    model = Model().eval().to("cuda")
    inputs = (torch.randn(64, 64, device="cuda"),)
    exported = torch.export.export(model, inputs)
    trt_gm = torch_tensorrt.dynamo.compile(
        exported,
        inputs=list(inputs),
        min_block_size=1,
        truncate_double=True,
    )

    out = tmp_path / "trt_only.pte"
    torch_tensorrt.save(
        trt_gm,
        str(out),
        output_format="executorch",
        retrace=False,
        arg_inputs=list(inputs),
    )

    assert out.exists()
    delegate_ids = _delegate_ids(out)
    assert (
        "CudaBackend" not in delegate_ids
    ), f"unexpected CUDA delegate for a TRT-only model; delegates={delegate_ids}"
    assert not list(
        tmp_path.glob("*.ptd")
    ), "TRT-only program must not write an external .ptd"


@pytest.mark.parametrize(
    "requested,accepted",
    [
        (b"cuda", True),
        (b"cuda:0", True),
        (b"cuda:3", True),
        # The three shapes the guard's comment names as past bugs: the framework's own spelling,
        # which this used to refuse, and two that passed a check on the part before the colon and
        # failed later as something else.
        (b"CUDA", True),
        (b" cuda ", True),
        (b"cuda:", False),
        (b"cuda:abc", False),
        (b"cpu", False),
        (b"mps", False),
    ],
)
def test_the_partitioner_refuses_a_device_it_cannot_run_on(requested, accepted):
    """A processor target was taken verbatim and produced a program that died at instruction 0.

    This delegate compiles to TensorRT engines, so a target that is not a CUDA device cannot work.
    Accepting it moved the failure to run time, where the message said nothing about the request that
    caused it.
    """
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from torch_tensorrt.executorch.partitioner import TensorRTPartitioner

    specs = [CompileSpec("target_device", requested)]
    if accepted:
        TensorRTPartitioner(compile_specs=specs)
    else:
        with pytest.raises(ValueError, match="not a device this delegate runs on"):
            TensorRTPartitioner(compile_specs=specs)


def test_the_caller_keeps_its_device_across_load_run_and_free(tmp_path):
    """A program whose engine sits on another card must not move the caller.

    Loading, running and freeing all select the engine's device. Each one has to put
    the caller's device back, because a coalesced program holds several delegates on
    several cards and the thread that loads one is not doing that delegate's work.
    Needs two cards: with one there is nothing to switch to, so nothing to restore.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip(
            "needs two CUDA devices to tell a restored device from an unchanged one"
        )

    import torch_tensorrt

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.cos(torch.erfinv(torch.tanh(x)))

    engine_device = 1
    caller_device = 0

    with torch.cuda.device(engine_device):
        model = Model().eval().to(f"cuda:{engine_device}")
        inputs = (torch.randn(64, 64, device=f"cuda:{engine_device}"),)
        exported = torch.export.export(model, inputs)
        trt_gm = torch_tensorrt.dynamo.compile(
            exported, inputs=list(inputs), min_block_size=1, truncate_double=True
        )
        out = tmp_path / "other_card.pte"
        torch_tensorrt.save(
            trt_gm,
            str(out),
            output_format="executorch",
            retrace=False,
            arg_inputs=list(inputs),
            partitioners=[_cuda_partitioner()],
        )

    delegate_ids = _delegate_ids(out)
    assert get_backend_id() in delegate_ids, f"nothing went to TensorRT; {delegate_ids}"

    importlib.import_module(
        "torch_tensorrt_executorch_rtx_runtime"
        if get_backend_id() == "TensorRTRTXBackend"
        else "torch_tensorrt_executorch_runtime"
    )
    from executorch.runtime import Runtime

    torch.cuda.set_device(caller_device)

    program = Runtime.get().load_program(out)
    assert (
        torch.cuda.current_device() == caller_device
    ), "loading moved the caller's device"

    method = program.load_method("forward")
    assert torch.cuda.current_device() == caller_device, "preparing the method moved it"

    method.execute((torch.randn(64, 64, device=f"cuda:{engine_device}"),))
    assert (
        torch.cuda.current_device() == caller_device
    ), "running moved the caller's device"

    del method
    del program
    gc.collect()
    assert (
        torch.cuda.current_device() == caller_device
    ), "freeing moved the caller's device"
