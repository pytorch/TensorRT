"""Global Performance Tuning sweep for Dynamo TRT subgraphs.

Each candidate ``build_route`` is built and measured in a **spawned child
process**, matching trtexec's per-trial isolation. TensorRT / driver aborts
(SIGABRT, CUDA context death, etc.) kill only the child; the parent records
``crash=True`` and continues the sweep.
"""

from __future__ import annotations

import errno
import logging
import math
import multiprocessing
import os
import pickle
import re
import shutil
import stat
import statistics
import tempfile
import time
from dataclasses import replace
from multiprocessing.connection import Connection
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo._engine_cache import BaseEngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._conversion import SerializedInterpreterResult
from torch_tensorrt.dynamo.tuning import cache as tuning_cache
from torch_tensorrt.dynamo.tuning._capability import (
    get_all_build_routes_raw,
    require_global_perf_tuning,
)
from torch_tensorrt.dynamo.tuning.accuracy import (
    accuracy_failed,
    compute_output_losses,
)
from torch_tensorrt.dynamo.tuning.routes import (
    TWO_PHASE_SEARCHES,
    BuildRouteKnobDatabase,
    expand_build_routes,
    expand_routes_mixed,
    expand_routes_mixed_fast,
    identify_positive_knobs,
    resolve_tuning_expression,
)
from torch_tensorrt.dynamo.utils import _module_occupies_cuda, deallocate_module

_LOGGER = logging.getLogger(__name__)

_WARMUP_ITERS = 3
_BENCH_ITERS = 10
_SAMPLE_SEED = 0
_ENGINE_IO_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB
_TUNING_TMPDIR_ENV = "TORCH_TRT_GLOBAL_PERF_TUNING_TMPDIR"
_MAX_TRIAL_IO_ERROR_BYTES = 480  # One message with its header fits in POSIX PIPE_BUF.


def _inputs_to_tensors(
    inputs: Sequence[Input], device: torch.device
) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []
    for inp in inputs:
        if getattr(inp, "torch_tensor", None) is not None:
            t = inp.torch_tensor
        elif inp.shape_mode == Input._ShapeMode.STATIC:
            t = inp.example_tensor()
        else:
            t = inp.example_tensor("opt_shape")
        tensors.append(t.to(device))
    return tensors


def _materialize_sample_tensors(inputs: Sequence[Input]) -> List[torch.Tensor]:
    """Create one CPU sample set which is reused by every spawned trial."""
    # A fixed local seed makes generated Input samples reproducible across
    # continuation invocations without mutating the caller's global RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_SAMPLE_SEED)
        return [
            tensor.detach().to("cpu").clone()
            for tensor in _inputs_to_tensors(inputs, torch.device("cpu"))
        ]


def _tensor_tree_to_device(tree: Any, device: torch.device) -> Any:
    """Move a nested tensor output to a device while preserving its structure."""
    if isinstance(tree, torch.Tensor):
        return tree.detach().to(device)
    if isinstance(tree, dict):
        return {
            key: _tensor_tree_to_device(value, device) for key, value in tree.items()
        }
    if isinstance(tree, list):
        return [_tensor_tree_to_device(value, device) for value in tree]
    if isinstance(tree, tuple):
        return tuple(_tensor_tree_to_device(value, device) for value in tree)
    raise TypeError(f"Unsupported output type for accuracy: {type(tree)}")


def _compute_reference_outputs(
    module: torch.fx.GraphModule,
    sample_tensors: Sequence[torch.Tensor],
    device: torch.device,
) -> Any:
    """Compute reference outputs once and return a CPU tensor tree."""
    module = module.to(device).eval()
    sample_args = [tensor.to(device) for tensor in sample_tensors]
    with torch.no_grad():
        outputs = module(*sample_args)
    cpu_outputs = _tensor_tree_to_device(outputs, torch.device("cpu"))
    del sample_args, outputs
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cpu_outputs


def _benchmark_callable(
    fn: Any,
    args: Sequence[torch.Tensor],
    *,
    warmup: int = _WARMUP_ITERS,
    iters: int = _BENCH_ITERS,
) -> float:
    """Return median GPU latency in milliseconds."""
    for _ in range(max(0, warmup)):
        fn(*args)
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(max(1, iters)):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return float(statistics.median(times))


def _child_exit_message(exitcode: Optional[int]) -> str:
    if exitcode is None:
        return "child process did not exit"
    if exitcode < 0:
        return f"child process terminated by signal {-exitcode}"
    return f"child process exited with code {exitcode}"


def _tensor_as_cpu_empty(t: torch.Tensor) -> torch.Tensor:
    """Replace FakeTensors (unpicklable FakeTensorMode) with a real CPU tensor."""
    sizes = []
    for dim in t.shape:
        if isinstance(dim, torch.SymInt):
            hint = getattr(dim.node, "hint", None)
            sizes.append(int(hint) if hint is not None else 1)
        else:
            sizes.append(int(dim))
    return torch.empty(tuple(sizes), dtype=t.dtype, device="cpu")


def _sanitize_meta_value(value: Any) -> Any:
    """Drop or rewrite FX meta values that cannot be pickled into the child."""
    if isinstance(value, torch.SymInt):
        hint = getattr(value.node, "hint", None)
        return int(hint) if hint is not None else 0
    if isinstance(value, torch.SymFloat):
        hint = getattr(value.node, "hint", None)
        return float(hint) if hint is not None else 0.0
    if isinstance(value, torch.Tensor):
        if type(value) is torch.Tensor:
            return value.detach().to("cpu")
        return _tensor_as_cpu_empty(value)
    if isinstance(value, dict):
        return {
            k: _sanitize_meta_value(v)
            for k, v in value.items()
            if _meta_value_is_picklable_after_sanitize(v)
        }
    if isinstance(value, (list, tuple)):
        converted = [_sanitize_meta_value(v) for v in value]
        return type(value)(converted)
    return value


def _meta_value_is_picklable_after_sanitize(value: Any) -> bool:
    try:
        pickle.dumps(_sanitize_meta_value(value))
        return True
    except Exception:
        return False


def _sanitize_meta_dict(meta: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in meta.items():
        try:
            sanitized = _sanitize_meta_value(value)
            pickle.dumps(sanitized)
        except Exception:
            _LOGGER.debug(
                "Skipping unpicklable FX meta key %s (%s)", key, type(value).__name__
            )
            continue
        out[key] = sanitized
    return out


def _snapshot_graph_meta(module: torch.fx.GraphModule) -> Dict[str, Any]:
    return {
        "module_meta": _sanitize_meta_dict(dict(getattr(module, "meta", {}) or {})),
        "node_meta_list": [
            _sanitize_meta_dict(dict(node.meta)) for node in module.graph.nodes
        ],
    }


def _snapshot_fx_meta(module: torch.fx.GraphModule) -> Dict[str, Any]:
    """FX pickle/torch.save drops ``node.meta``; snapshot picklable fields for the child.

    Node names can change across ``torch.save``/``torch.load`` (e.g. ``relu`` ->
    ``relu_default``), so metas are stored in graph order rather than by name. The
    graphs ``module`` holds, such as the branches of a torch.cond, are built into the
    same engine, so their metas are kept too, by submodule name.
    """
    snapshot = _snapshot_graph_meta(module)
    snapshot["submodules"] = {
        name: _snapshot_graph_meta(submodule)
        for name, submodule in module.named_modules()
        if name and isinstance(submodule, torch.fx.GraphModule)
    }
    return snapshot


def _restore_fx_meta(module: torch.fx.GraphModule, snapshot: Dict[str, Any]) -> None:
    _restore_graph_meta(module, snapshot)
    for name, saved in snapshot["submodules"].items():
        _restore_graph_meta(module.get_submodule(name), saved)


def _restore_graph_meta(module: torch.fx.GraphModule, snapshot: Dict[str, Any]) -> None:
    module_meta = snapshot["module_meta"]
    if module_meta:
        if not hasattr(module, "meta") or module.meta is None:
            module.meta = {}
        module.meta.update(module_meta)
    node_meta_list = snapshot["node_meta_list"]
    nodes = list(module.graph.nodes)
    if len(node_meta_list) != len(nodes):
        raise ValueError(
            "FX meta snapshot node count does not match the deserialized graph: "
            f"{len(node_meta_list)} != {len(nodes)}"
        )
    for node, saved in zip(nodes, node_meta_list):
        if saved:
            node.meta.update(saved)


def _get_tuning_temp_root() -> Optional[str]:
    """Return optional user-configured scratch root for tuning IPC files."""
    custom_dir = os.environ.get(_TUNING_TMPDIR_ENV, "").strip()
    if not custom_dir:
        return None
    os.makedirs(custom_dir, exist_ok=True)
    return custom_dir


def _temporary_tuning_dir(
    prefix: str, parent_dir: Optional[str] = None
) -> tempfile.TemporaryDirectory[str]:
    root = parent_dir if parent_dir is not None else _get_tuning_temp_root()
    if root is not None:
        return tempfile.TemporaryDirectory(prefix=prefix, dir=root)
    return tempfile.TemporaryDirectory(prefix=prefix)


def _write_engine_file_atomic(engine_buf: Any, final_path: str) -> None:
    """Stream raw serialized engine bytes to ``final_path`` without extra copies."""
    tmp_path = f"{final_path}.partial.{os.getpid()}"
    try:
        with memoryview(engine_buf).cast("B") as view:
            total = view.nbytes
            with open(tmp_path, "wb") as f:
                for offset in range(0, total, _ENGINE_IO_CHUNK_BYTES):
                    f.write(view[offset : offset + _ENGINE_IO_CHUNK_BYTES])
        os.replace(tmp_path, final_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_torch_file(path: str, *, mmap: bool = False) -> Any:
    """Load a torch file on CPU without falling back to eager loading."""
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def _load_trial_payload(payload_path: str) -> Dict[str, Any]:
    """Load per-trial metadata and merge any mmap-backed shared sweep payload."""
    payload = _load_torch_file(payload_path)
    if not isinstance(payload, dict):
        raise ValueError("Trial payload is not a dictionary.")
    shared_path = payload.get("shared_payload_path")
    if shared_path is not None:
        if not isinstance(shared_path, str) or not os.path.isfile(shared_path):
            raise FileNotFoundError(
                f"Shared tuning payload file not found: {shared_path!r}"
            )
        shared_payload = _load_torch_file(shared_path, mmap=True)
        if not isinstance(shared_payload, dict):
            raise ValueError("Shared tuning payload is not a dictionary.")
        merged = dict(shared_payload)
        merged.update(payload)
        return merged
    return payload


class _SweepIPCWorkspace:
    """Sweep-scoped scratch directory for shared trial inputs and the winning engine.

    Large subgraphs carry multi-gigabyte weights and produce multi-gigabyte
    TensorRT engines. Writing ``shared_payload.pt`` once per sweep (loaded with
    ``mmap=True`` in each child) and keeping only the current best raw engine on
    disk avoids ``O(num_trials * model_size)`` serialization traffic and parent
    RAM spikes while remaining compatible with small ``/dev/shm`` containers.
    """

    def __init__(self) -> None:
        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._shared_payload_path: Optional[str] = None
        self._staged_engine_path: Optional[str] = None
        self._best_engine_path: Optional[str] = None

    def __enter__(self) -> _SweepIPCWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()

    @property
    def root_dir(self) -> str:
        if self._temp_dir is None:
            self._temp_dir = _temporary_tuning_dir(prefix="torch_trt_tune_sweep_")
        return self._temp_dir.name

    def ensure_shared_payload(
        self,
        *,
        module: torch.fx.GraphModule,
        inputs: Sequence[Input],
        sample_tensors: Sequence[torch.Tensor],
        input_binding_names: Optional[Sequence[str]],
        output_binding_names: Optional[Sequence[str]],
        reference_outputs: Optional[Any],
    ) -> str:
        """Serialize immutable sweep inputs once and reuse across all trials."""
        if self._shared_payload_path is not None and os.path.isfile(
            self._shared_payload_path
        ):
            return self._shared_payload_path

        shared_path = os.path.join(self.root_dir, "shared_payload.pt")
        partial_path = f"{shared_path}.partial.{os.getpid()}"
        shared_payload = {
            "module": module,
            "fx_meta": _snapshot_fx_meta(module),
            "inputs": list(inputs),
            "sample_tensors": list(sample_tensors),
            "reference_outputs": reference_outputs,
            "input_binding_names": (
                list(input_binding_names) if input_binding_names is not None else None
            ),
            "output_binding_names": (
                list(output_binding_names) if output_binding_names is not None else None
            ),
        }
        try:
            torch.save(shared_payload, partial_path)
            os.replace(partial_path, shared_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write shared tuning payload to {shared_path} ({exc}). "
                f"Ensure sufficient disk space or set {_TUNING_TMPDIR_ENV} / TMPDIR "
                "to a local directory with enough free capacity."
            ) from exc
        finally:
            if os.path.exists(partial_path):
                os.remove(partial_path)

        self._shared_payload_path = shared_path
        return shared_path

    def stage_trial_engine(self, src_engine_path: str) -> str:
        """Atomically move a trial's engine into sweep storage without reading it."""
        staged_path = os.path.join(self.root_dir, "staged_trial.engine")
        os.replace(src_engine_path, staged_path)
        self._staged_engine_path = staged_path
        return staged_path

    def discard_staged_engine(self) -> None:
        if self._staged_engine_path is not None:
            if os.path.exists(self._staged_engine_path):
                os.remove(self._staged_engine_path)
            self._staged_engine_path = None

    def promote_staged_engine_to_best(self, *, route: str) -> None:
        staged_path = self._staged_engine_path
        if staged_path is None:
            raise RuntimeError("No staged trial engine available to promote.")
        best_path = os.path.join(self.root_dir, "best.engine")
        try:
            os.replace(staged_path, best_path)
        except OSError as exc:
            raise _trial_io_error(
                route,
                f"Failed to promote staged engine {staged_path} to {best_path}: {exc}",
            ) from exc
        self._staged_engine_path = None
        self._best_engine_path = best_path

    def clear_best_engine(self) -> None:
        if self._best_engine_path is not None:
            if os.path.exists(self._best_engine_path):
                os.remove(self._best_engine_path)
            self._best_engine_path = None

    @property
    def best_engine_path(self) -> Optional[str]:
        return self._best_engine_path

    def load_best_engine_bytes(self, *, route: str) -> bytes:
        path = self._best_engine_path
        if path is None:
            raise RuntimeError(f"Build route {route!r}: no winning engine was staged.")
        try:
            with open(path, "rb") as f:
                return f.read()
        except OSError as exc:
            raise _trial_io_error(
                route, f"Failed to read winning engine {path}: {exc}"
            ) from exc

    def cleanup(self) -> None:
        self._shared_payload_path = None
        self._staged_engine_path = None
        self._best_engine_path = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


def _empty_trial_result(
    *, crashed: bool, error_message: str = "", gpu_time: Optional[float] = None
) -> Dict[str, Any]:
    return {
        "crashed": crashed,
        "error_message": error_message,
        "accuracy_loss": None,
        "gpu_time": gpu_time,
        "serialized_engine": None,
        "engine_omitted": False,
        "input_names": [],
        "output_names": [],
        "requires_output_allocator": False,
        "symbolic_shape_expressions": {},
        "requires_native_multidevice": False,
        "aliased_io": {},
        "num_user_outputs": None,
        "pytorch_plugin_ops": [],
    }


def _serialized_result_from_trial(
    trial: Dict[str, Any],
    *,
    allow_placeholder_engine: bool = False,
) -> Optional[SerializedInterpreterResult]:
    engine = trial.get("serialized_engine")
    if trial.get("crashed") or (engine is None and not allow_placeholder_engine):
        return None
    return SerializedInterpreterResult(
        serialized_engine=engine,
        input_names=list(trial.get("input_names") or []),
        output_names=list(trial.get("output_names") or []),
        requires_output_allocator=bool(trial.get("requires_output_allocator", False)),
        symbolic_shape_expressions=dict(trial.get("symbolic_shape_expressions") or {}),
        requires_native_multidevice=bool(
            trial.get("requires_native_multidevice", False)
        ),
        aliased_io=dict(trial.get("aliased_io") or {}),
        num_user_outputs=trial.get("num_user_outputs"),
        pytorch_plugin_ops=list(trial.get("pytorch_plugin_ops") or []),
    )


def _trial_result_validation_error(
    result: Dict[str, Any],
    *,
    best_time_so_far: Optional[float] = None,
    require_engine: bool = True,
    engine_staged: bool = False,
) -> Optional[str]:
    """This is a sanity check to ensure the result will not crash the parent process."""
    if not isinstance(result.get("crashed"), bool):
        return "'crashed' is not a bool"
    if not isinstance(result.get("error_message", ""), str):
        return "'error_message' is not a string"
    gpu_time = result.get("gpu_time")
    if gpu_time is not None and (
        isinstance(gpu_time, bool) or not isinstance(gpu_time, (int, float))
    ):
        return "'gpu_time' is not numeric"
    losses = result.get("accuracy_loss")
    if losses is not None and (
        not isinstance(losses, dict)
        or any(
            not isinstance(name, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            for name, value in losses.items()
        )
    ):
        return "'accuracy_loss' is malformed"
    engine = result.get("serialized_engine")
    if engine is not None and not isinstance(engine, bytes):
        return "'serialized_engine' is not bytes"
    engine_omitted = result.get("engine_omitted", False)
    if not isinstance(engine_omitted, bool):
        return "'engine_omitted' is not a bool"
    successful = not result["crashed"] and not result.get("error_message")
    if successful and engine is None:
        valid_omitted = (
            engine_omitted
            and not require_engine
            and (
                gpu_time is None
                or not math.isfinite(gpu_time)
                or gpu_time <= 0.0
                or (best_time_so_far is not None and gpu_time >= best_time_so_far)
            )
        )
        if not (engine_staged or valid_omitted):
            return "successful result has no serialized engine"
    for field in ("input_names", "output_names", "pytorch_plugin_ops"):
        names = result.get(field)
        if not isinstance(names, list) or any(
            not isinstance(name, str) for name in names
        ):
            return f"'{field}' is not a list of strings"
    for field in ("requires_output_allocator", "requires_native_multidevice"):
        if not isinstance(result.get(field), bool):
            return f"'{field}' is not a bool"
    num_user_outputs = result.get("num_user_outputs")
    if num_user_outputs is not None and (
        isinstance(num_user_outputs, bool) or not isinstance(num_user_outputs, int)
    ):
        return "'num_user_outputs' is not an int"
    symbolic_shapes = result.get("symbolic_shape_expressions")
    if not isinstance(symbolic_shapes, dict) or any(
        not isinstance(name, str)
        or not isinstance(expressions, list)
        or any(not isinstance(expression, dict) for expression in expressions)
        for name, expressions in symbolic_shapes.items()
    ):
        return "'symbolic_shape_expressions' is malformed"
    aliased_io = result.get("aliased_io")
    if not isinstance(aliased_io, dict) or any(
        not isinstance(output_name, str)
        or not isinstance(alias, (tuple, list))
        or len(alias) != 2
        or any(not isinstance(value, str) for value in alias)
        for output_name, alias in aliased_io.items()
    ):
        return "'aliased_io' is malformed"
    return None


def _execute_route_trial(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build, check accuracy, and bench one route. Runs in the child process."""
    from torch_tensorrt.dynamo.conversion._conversion import (
        _interpret_module_to_result_impl,
    )
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    settings: CompilationSettings = payload["settings"]
    inputs: Sequence[Input] = payload["inputs"]
    module: torch.fx.GraphModule = payload["module"]
    _restore_fx_meta(module, payload["fx_meta"])
    route: str = payload["route"]
    iter_idx: int = payload["iter_idx"]
    gpu_id = payload.get("gpu_id")
    best_time_so_far: Optional[float] = payload.get("best_time_so_far")
    require_engine: bool = bool(payload.get("require_engine", True))
    stream_engine_to_file: bool = bool(payload.get("_stream_engine_to_file", False))
    device = torch.device(f"cuda:{gpu_id}" if gpu_id is not None else "cuda")
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    if settings.offload_module_to_cpu:
        module = module.eval()
    else:
        module = module.to(device).eval()
    sample_args = [tensor.to(device) for tensor in payload["sample_tensors"]]
    reference_outputs = None
    if settings.accuracy_threshold is not None:
        reference_outputs = _tensor_tree_to_device(payload["reference_outputs"], device)

    result = _interpret_module_to_result_impl(
        module,
        inputs,
        settings,
        engine_cache=None,
        input_binding_names=payload.get("input_binding_names"),
        output_binding_names=payload.get("output_binding_names"),
    )
    trt_mod = TorchTensorRTModule(
        serialized_engine=result.serialized_engine,
        input_binding_names=list(result.input_names),
        output_binding_names=list(result.output_names),
        name=f"tune_iter_{iter_idx}",
        settings=settings,
        requires_output_allocator=result.requires_output_allocator,
        requires_native_multidevice=result.requires_native_multidevice,
        symbolic_shape_expressions=result.symbolic_shape_expressions,
        aliased_io=result.aliased_io,
        num_user_outputs=result.num_user_outputs,
        pytorch_plugin_ops=result.pytorch_plugin_ops,
    )
    trt_mod.eval()
    error_message = ""
    accuracy_loss = None
    gpu_time: Optional[float] = None
    with torch.no_grad():
        actual = trt_mod(*sample_args)
        if settings.accuracy_threshold is not None:
            assert reference_outputs is not None
            accuracy_loss = compute_output_losses(
                actual,
                reference_outputs,
                algorithm=settings.accuracy_algorithm,
                atol=settings.accuracy_atol,
                rtol=settings.accuracy_rtol,
            )
            if accuracy_failed(accuracy_loss, settings.accuracy_threshold):
                error_message = f"accuracy threshold exceeded: {accuracy_loss}"
            else:
                gpu_time = _benchmark_callable(trt_mod, sample_args)
        else:
            gpu_time = _benchmark_callable(trt_mod, sample_args)
    del trt_mod
    torch.cuda.empty_cache()

    include_engine = (
        not error_message
        and gpu_time is not None
        and math.isfinite(gpu_time)
        and gpu_time > 0.0
        and (require_engine or best_time_so_far is None or gpu_time < best_time_so_far)
    )
    serialized_engine: Any = None
    if include_engine:
        serialized_engine = (
            result.serialized_engine
            if stream_engine_to_file
            else bytes(result.serialized_engine)
        )

    return {
        "crashed": False,
        "error_message": error_message,
        "accuracy_loss": accuracy_loss,
        "gpu_time": gpu_time,
        "serialized_engine": serialized_engine,
        "engine_omitted": not bool(error_message) and not include_engine,
        "input_names": list(result.input_names),
        "output_names": list(result.output_names),
        "requires_output_allocator": result.requires_output_allocator,
        "symbolic_shape_expressions": result.symbolic_shape_expressions,
        "requires_native_multidevice": result.requires_native_multidevice,
        "aliased_io": result.aliased_io,
        "num_user_outputs": result.num_user_outputs,
        "pytorch_plugin_ops": result.pytorch_plugin_ops,
        "route": route,
        "iter_idx": iter_idx,
    }


def _send_trial_io_error(
    error_conn: Connection, operation: str, error: Exception
) -> None:
    # The parent waits for the child to exit before reading; keep this message
    # small enough not to block, even when the temporary filesystem is full.
    message = f"{operation}: {error}".encode("utf-8", errors="replace")
    error_conn.send_bytes(message[:_MAX_TRIAL_IO_ERROR_BYTES])


def _trial_io_error(route: str, message: str) -> RuntimeError:
    return RuntimeError(
        f"Build route {route!r}: {message}. "
        f"Check {_TUNING_TMPDIR_ENV} / TMPDIR and retry the sweep."
    )


def _is_trial_file(path: str) -> bool:
    """Distinguish a missing child file from a filesystem error inspecting it."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except FileNotFoundError:
        return False


_PERSISTED_WINNER_INFIX = ".best."
_PERSISTED_WINNER_ENGINE_SUFFIX = ".engine"
_PERSISTED_WINNER_META_SUFFIX = ".pt"
_PERSISTED_WINNER_VERSION = 2
_PERSISTED_WINNER_FILENAME = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:engine|pt)(?:\.partial\.[1-9][0-9]*)?"
)


def _persisted_winner_paths(cache_file: str, iter_idx: int) -> Tuple[str, str]:
    prefix = f"{cache_file}{_PERSISTED_WINNER_INFIX}{iter_idx}"
    return (
        f"{prefix}{_PERSISTED_WINNER_ENGINE_SUFFIX}",
        f"{prefix}{_PERSISTED_WINNER_META_SUFFIX}",
    )


def _remove_file_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _link_or_copy_file_atomic(src_path: str, final_path: str) -> None:
    """Atomically publish ``src_path`` at ``final_path`` (hardlink if same FS, else streamed copy)."""
    parent = os.path.dirname(final_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{final_path}.partial.{os.getpid()}"
    try:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        try:
            os.link(src_path, tmp_path)
        except OSError as exc:
            if exc.errno not in {
                errno.EXDEV,
                errno.EPERM,
                errno.EMLINK,
                errno.ENOSYS,
                errno.EACCES,
            }:
                raise
            with open(src_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=_ENGINE_IO_CHUNK_BYTES)
        os.replace(tmp_path, final_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _prune_persisted_winner_files(cache_file: str, *, keep_iter: Optional[int]) -> None:
    """Remove superseded or uncommitted ``<cache_file>.best.*`` sidecar files."""
    cache_dir = os.path.dirname(cache_file) or "."
    if not os.path.isdir(cache_dir):
        return
    prefix = f"{os.path.basename(cache_file)}{_PERSISTED_WINNER_INFIX}"
    keep_names = set()
    if keep_iter is not None:
        engine_path, meta_path = _persisted_winner_paths(cache_file, keep_iter)
        keep_names = {os.path.basename(engine_path), os.path.basename(meta_path)}
    try:
        entries = os.listdir(cache_dir)
    except OSError:
        return
    for name in entries:
        if (
            name.startswith(prefix)
            and _PERSISTED_WINNER_FILENAME.fullmatch(name[len(prefix) :])
            and name not in keep_names
        ):
            _remove_file_quietly(os.path.join(cache_dir, name))


def _checkpoint_winner_generation(
    cache_file: str,
    *,
    iter_idx: int,
    route: str,
    result: SerializedInterpreterResult,
    workspace: _SweepIPCWorkspace,
) -> None:
    """Persist ``<cache_file>.best.<iter>.{engine,pt}`` before appending the cache row.

    Matches ``trtexec`` ``checkpointBestEngine``: each new winner writes to its own
    iteration-keyed files so the previous winner stays intact until the JSONL row
    is recorded, avoiding non-deterministic TensorRT engine rebuilds on ``--continue``.
    """
    engine_path, meta_path = _persisted_winner_paths(cache_file, iter_idx)
    meta_tmp = f"{meta_path}.partial.{os.getpid()}"
    meta = {
        "version": _PERSISTED_WINNER_VERSION,
        "iter": iter_idx,
        "build_route": route,
        "input_names": list(result.input_names),
        "output_names": list(result.output_names),
        "requires_output_allocator": bool(result.requires_output_allocator),
        "symbolic_shape_expressions": dict(result.symbolic_shape_expressions),
        "requires_native_multidevice": bool(result.requires_native_multidevice),
        "aliased_io": dict(result.aliased_io),
        "num_user_outputs": result.num_user_outputs,
        "pytorch_plugin_ops": list(result.pytorch_plugin_ops),
    }
    try:
        if result.serialized_engine is not None:
            with memoryview(result.serialized_engine) as view:
                engine_size = view.nbytes
            parent = os.path.dirname(engine_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            _write_engine_file_atomic(result.serialized_engine, engine_path)
        else:
            src_engine = workspace.best_engine_path
            if src_engine is None:
                raise RuntimeError("no winning engine staged in workspace")
            engine_size = os.path.getsize(src_engine)
            _link_or_copy_file_atomic(src_engine, engine_path)
        if engine_size == 0 or os.path.getsize(engine_path) != engine_size:
            raise RuntimeError("empty or incomplete winning engine")
        meta["engine_size"] = engine_size
        torch.save(meta, meta_tmp)
        os.replace(meta_tmp, meta_path)
    except Exception as exc:
        _remove_file_quietly(meta_tmp)
        _remove_file_quietly(engine_path)
        _remove_file_quietly(meta_path)
        raise _trial_io_error(
            route,
            f"Failed to checkpoint winning engine to {engine_path}: {exc}",
        ) from exc


def _load_persisted_winner(
    cache_file: str,
    *,
    expected_route: str,
    expected_iter: int,
) -> Optional[SerializedInterpreterResult]:
    """Load a checkpointed winner for ``(expected_iter, expected_route)``, or ``None`` if unavailable."""
    engine_path, meta_path = _persisted_winner_paths(cache_file, expected_iter)
    try:
        if not _is_trial_file(meta_path) or not _is_trial_file(engine_path):
            return None
        meta = _load_torch_file(meta_path)
        if (
            not isinstance(meta, dict)
            or meta.get("version") != _PERSISTED_WINNER_VERSION
            or meta.get("iter") != expected_iter
            or meta.get("build_route") != expected_route
        ):
            return None
        engine_size = meta.get("engine_size")
        if type(engine_size) is not int or engine_size <= 0:
            return None
        with open(engine_path, "rb") as f:
            if os.fstat(f.fileno()).st_size != engine_size:
                return None
            engine_bytes = f.read()
        if len(engine_bytes) != engine_size:
            return None
        synthetic_trial: Dict[str, Any] = {
            "crashed": False,
            "error_message": "",
            "gpu_time": 1.0,
            "accuracy_loss": None,
            "serialized_engine": engine_bytes,
            "engine_omitted": False,
            "input_names": meta.get("input_names"),
            "output_names": meta.get("output_names"),
            "requires_output_allocator": meta.get("requires_output_allocator"),
            "symbolic_shape_expressions": meta.get("symbolic_shape_expressions"),
            "requires_native_multidevice": meta.get("requires_native_multidevice"),
            "aliased_io": meta.get("aliased_io"),
            "num_user_outputs": meta.get("num_user_outputs"),
            "pytorch_plugin_ops": meta.get("pytorch_plugin_ops"),
        }
        if _trial_result_validation_error(synthetic_trial) is not None:
            return None
        return _serialized_result_from_trial(synthetic_trial)
    except Exception as exc:
        _LOGGER.debug(
            "Saved winner engine at %s unavailable (%s); falling back to rebuild.",
            engine_path,
            exc,
        )
        return None


def _tuning_trial_entry(
    payload_path: str, result_path: str, error_conn: Connection
) -> None:
    """Spawn target: must be a top-level function so ``spawn`` can pickle it."""
    try:
        payload = _load_trial_payload(payload_path)
    except Exception as exc:
        _send_trial_io_error(error_conn, "Failed to load tuning payload", exc)
        return

    payload["_stream_engine_to_file"] = True
    try:
        out = _execute_route_trial(payload)
    except Exception as exc:
        out = _empty_trial_result(crashed=True, error_message=str(exc))
    else:
        engine_buf = out.get("serialized_engine")
        if engine_buf is not None:
            engine_path = f"{result_path}.engine"
            try:
                _write_engine_file_atomic(engine_buf, engine_path)
            except Exception as exc:
                _send_trial_io_error(error_conn, "Failed to write trial engine", exc)
                return
            out["serialized_engine"] = None
            out["_engine_file"] = os.path.basename(engine_path)
            del engine_buf
    tmp_partial_path = f"{result_path}.partial.{os.getpid()}"
    try:
        torch.save(out, tmp_partial_path)
        os.replace(tmp_partial_path, result_path)
    except Exception as exc:
        # The parent removes the trial directory, including any partial result.
        _send_trial_io_error(error_conn, "Failed to publish trial result", exc)


def _spawn_route_trial(
    *,
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    sample_tensors: Sequence[torch.Tensor],
    trial_settings: CompilationSettings,
    route: str,
    iter_idx: int,
    input_binding_names: Optional[Sequence[str]],
    output_binding_names: Optional[Sequence[str]],
    reference_outputs: Optional[Any] = None,
    best_time_so_far: Optional[float] = None,
    require_engine: bool = True,
    workspace: Optional[_SweepIPCWorkspace] = None,
) -> Dict[str, Any]:
    """Run one trial in a spawned child and return its result dict."""
    # spawn (not fork): CUDA is already initialized in the parent.
    ctx = multiprocessing.get_context("spawn")
    parent_dir: Optional[str] = None
    if workspace is not None:
        # This is shared setup, not a route failure. Raise before recording the
        # trial so continuation can retry it after the workspace is fixed.
        shared_payload_path = workspace.ensure_shared_payload(
            module=module,
            inputs=inputs,
            sample_tensors=sample_tensors,
            input_binding_names=input_binding_names,
            output_binding_names=output_binding_names,
            reference_outputs=reference_outputs,
        )
        parent_dir = workspace.root_dir
        payload: Dict[str, Any] = {
            "shared_payload_path": shared_payload_path,
            "settings": trial_settings,
            "route": route,
            "iter_idx": iter_idx,
            "gpu_id": trial_settings.device.gpu_id,
            "best_time_so_far": best_time_so_far,
            "require_engine": require_engine,
        }
    else:
        payload = {
            "module": module,
            "fx_meta": _snapshot_fx_meta(module),
            "inputs": list(inputs),
            "sample_tensors": list(sample_tensors),
            "reference_outputs": reference_outputs,
            "settings": trial_settings,
            "route": route,
            "iter_idx": iter_idx,
            "input_binding_names": (
                list(input_binding_names) if input_binding_names is not None else None
            ),
            "output_binding_names": (
                list(output_binding_names) if output_binding_names is not None else None
            ),
            "gpu_id": trial_settings.device.gpu_id,
            "best_time_so_far": best_time_so_far,
            "require_engine": require_engine,
        }

    with _temporary_tuning_dir(prefix="torch_trt_tune_", parent_dir=parent_dir) as tmp:
        payload_path = os.path.join(tmp, "payload.pt")
        result_path = os.path.join(tmp, "result.pt")
        try:
            torch.save(payload, payload_path)
        except Exception as exc:
            # torch.save can report disk failures as RuntimeError. No child has
            # run this route yet, so do not write a completed trial record.
            raise _trial_io_error(
                route, f"Failed to write trial payload {payload_path}: {exc}"
            ) from exc
        recv_error, send_error = multiprocessing.Pipe(duplex=False)
        with recv_error, send_error:
            try:
                proc = ctx.Process(
                    target=_tuning_trial_entry,
                    args=(payload_path, result_path, send_error),
                    daemon=False,
                )
                proc.start()
            except Exception as exc:
                # No trial result was produced. Leave this route pending for resume.
                raise RuntimeError(
                    f"Build route {route!r}: Failed to start child process: {exc}"
                ) from exc
            send_error.close()
            try:
                # Matching trtexec, allow an in-flight iteration to finish; the
                # tuning_timeout_s budget is checked only between trials.
                proc.join()
            except BaseException:
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                raise
            message = None
            try:
                if recv_error.poll():
                    message = recv_error.recv_bytes().decode("utf-8", errors="replace")
            except (EOFError, BrokenPipeError):
                # An exited child can close the pipe without reporting an error.
                # Windows raises from poll() itself when its named pipe closes.
                pass
            if message is not None:
                raise _trial_io_error(route, message)
            if proc.exitcode != 0:
                return _empty_trial_result(
                    crashed=True, error_message=_child_exit_message(proc.exitcode)
                )
        try:
            if not _is_trial_file(result_path):
                return _empty_trial_result(
                    crashed=True, error_message="child exited without a result file"
                )
            result = torch.load(result_path, map_location="cpu", weights_only=False)
        except OSError as exc:
            raise _trial_io_error(
                route, f"Failed to read trial result {result_path}: {exc}"
            ) from exc
        except Exception as exc:
            return _empty_trial_result(
                crashed=True,
                error_message=f"failed to load child result: {exc}",
            )
        if not isinstance(result, dict):
            return _empty_trial_result(
                crashed=True, error_message="child result is not a dictionary"
            )
        if "_staged_in_workspace" in result:
            return _empty_trial_result(
                crashed=True,
                error_message="malformed child result: '_staged_in_workspace' is parent-only",
            )
        engine_staged = False
        engine_filename = result.pop("_engine_file", None)
        if engine_filename is not None:
            engine_path = f"{result_path}.engine"
            if not isinstance(
                engine_filename, str
            ) or engine_filename != os.path.basename(engine_path):
                return _empty_trial_result(
                    crashed=True,
                    error_message="malformed child result: invalid '_engine_file'",
                )
            try:
                if not _is_trial_file(engine_path):
                    return _empty_trial_result(
                        crashed=True,
                        error_message="malformed child result: missing engine file",
                    )
                if workspace is not None:
                    workspace.stage_trial_engine(engine_path)
                    engine_staged = True
                else:
                    with open(engine_path, "rb") as f:
                        result["serialized_engine"] = f.read()
            except OSError as exc:
                operation = "stage" if workspace is not None else "read"
                raise _trial_io_error(
                    route, f"Failed to {operation} trial engine {engine_path}: {exc}"
                ) from exc
        validation_error = _trial_result_validation_error(
            result,
            best_time_so_far=best_time_so_far,
            require_engine=require_engine,
            engine_staged=engine_staged,
        )
        if validation_error:
            if workspace is not None:
                workspace.discard_staged_engine()
            return _empty_trial_result(
                crashed=True,
                error_message=f"malformed child result: {validation_error}",
            )
        if engine_staged:
            result["_staged_in_workspace"] = True
        return result


def validate_tuning_options(settings: CompilationSettings) -> None:
    """Validate Global Performance Tuning-related CompilationSettings."""
    if settings.tune_build_routes and settings.tune_build_route_file:
        raise ValueError(
            "Cannot specify both tune_build_routes and tune_build_route_file."
        )
    if settings.tuning_continue:
        if not settings.tuning_cache_file:
            raise ValueError("tuning_continue requires tuning_cache_file.")
        if (
            settings.tune_build_routes
            or settings.tune_build_route_file
            or settings.tuning_dry_run
        ):
            raise ValueError(
                "tuning_continue cannot be combined with tune_build_routes, "
                "tune_build_route_file, or tuning_dry_run; recover the sweep "
                "from tuning_cache_file."
            )
    search: str = settings.tuning_search.lower()
    if search not in {"fast", "full"} and search not in TWO_PHASE_SEARCHES:
        raise ValueError(
            f"Unknown tuning_search={settings.tuning_search!r}; "
            "expected 'fast', 'full', 'mixed', or 'mixed-fast'."
        )
    if settings.tuning_dry_run:
        if not (settings.tune_build_routes or settings.tune_build_route_file):
            raise ValueError(
                "tuning_dry_run requires tune_build_routes or tune_build_route_file."
            )
        if search in TWO_PHASE_SEARCHES:
            raise ValueError(
                f"tuning_dry_run is incompatible with tuning_search={search!r}."
            )
    if settings.accuracy_threshold is not None and (
        not math.isfinite(settings.accuracy_threshold)
        or settings.accuracy_threshold < 0
    ):
        raise ValueError("accuracy_threshold must be finite and non-negative.")
    if (
        not math.isfinite(settings.accuracy_atol)
        or settings.accuracy_atol < 0
        or not math.isfinite(settings.accuracy_rtol)
        or settings.accuracy_rtol < 0
    ):
        raise ValueError(
            "accuracy_atol and accuracy_rtol must be finite and non-negative."
        )
    algo: str = settings.accuracy_algorithm.lower()
    if algo not in {"l0", "l1", "l2", "linf", "linfinity", "cos", "cosine"}:
        raise ValueError(
            f"Unknown accuracy_algorithm={settings.accuracy_algorithm!r}; "
            "expected one of 'l0', 'l1', 'l2', 'linf', 'cos'."
        )
    if settings.accuracy_atol != 1e-5 or settings.accuracy_rtol != 1e-5:
        if algo != "l0":
            raise ValueError(
                "accuracy_atol/accuracy_rtol are only valid when accuracy_algorithm='l0'."
            )


def should_run_tuning(settings: CompilationSettings) -> bool:
    if settings.tuning_continue or settings.tuning_dry_run:
        return True
    if settings.tune_build_routes or settings.tune_build_route_file:
        return True
    return False


def tune_subgraph(
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    settings: CompilationSettings,
    engine_cache: Optional[BaseEngineCache] = None,
    *,
    input_binding_names: Optional[Sequence[str]] = None,
    output_binding_names: Optional[Sequence[str]] = None,
) -> SerializedInterpreterResult:
    """Sweep build routes and return the best SerializedInterpreterResult."""
    require_global_perf_tuning("Global Performance Tuning sweep")
    validate_tuning_options(settings)

    db = BuildRouteKnobDatabase()
    raw = get_all_build_routes_raw()
    if not db.load_from_json(raw):
        raise RuntimeError("Failed to load Global Performance Tuning knob database.")

    sample_tensors = _materialize_sample_tensors(inputs)
    user_cache_file = settings.tuning_cache_file
    cache_file = tuning_cache.resolve_partition_tuning_cache_path(
        user_cache_file, module
    )
    if cache_file and cache_file != user_cache_file:
        _LOGGER.info(
            f"Using per-partition tuning cache {cache_file} (from {user_cache_file})",
        )

    effective_settings = settings
    cached_rows: List[Dict[str, Any]] = []
    if settings.tuning_continue:
        assert cache_file is not None
        header, cached_rows = tuning_cache.read_cache_for_resume(cache_file)
        if header.tuner_version != db.tuner_version:
            raise ValueError(
                "Tuning cache tuner version mismatch: "
                f"{header.tuner_version!r} != {db.tuner_version!r}"
            )
        expression = header.tuning_expr
        effective_settings = replace(
            settings,
            tuning_search=header.searching_algorithm,
            accuracy_algorithm=header.accuracy_algorithm,
            accuracy_threshold=header.accuracy_threshold,
            accuracy_atol=header.accuracy_atol,
            accuracy_rtol=header.accuracy_rtol,
        )
        validate_tuning_options(effective_settings)
        _LOGGER.info(
            f"Resuming tuning from {cache_file} with {len(cached_rows)} completed trials",
        )
    else:
        resolved_expression = resolve_tuning_expression(
            settings.tune_build_routes, settings.tune_build_route_file
        )
        if not resolved_expression:
            raise ValueError("tune_build_routes expression is empty.")
        expression = resolved_expression

    search: str = effective_settings.tuning_search.lower()
    exprs, routes = expand_build_routes(
        expression,
        search,
        db,
        dry_run=effective_settings.tuning_dry_run,
    )
    route_count = getattr(routes, "total_routes", None)
    if route_count is None:
        route_count = len(routes)

    if effective_settings.tuning_dry_run:
        for i, route in enumerate(routes):
            _LOGGER.info(f"[Tuning Dry Run] iter={i} BuildRoute = '{route}'")
        raise RuntimeError(
            f"tuning_dry_run enumerated {route_count} build routes; "
            "no engines were built."
        )

    if cache_file and not settings.tuning_continue:
        _prune_persisted_winner_files(cache_file, keep_iter=None)
        tuning_cache.write_header(
            cache_file,
            {
                "tuner_version": db.tuner_version,
                "accuracy_algorithm": effective_settings.accuracy_algorithm,
                "accuracy_parameter": {
                    "atol": effective_settings.accuracy_atol,
                    "rtol": effective_settings.accuracy_rtol,
                    "epsilon": effective_settings.accuracy_threshold,
                },
                "searching_algorithm": search,
                "tuning_expr": expression,
                "default_build_route": db.build_default_path(),
                "partition_key": tuning_cache.subgraph_partition_key(module),
                "user_tuning_cache_file": user_cache_file,
            },
        )

    reference_outputs = None
    if effective_settings.accuracy_threshold is not None:
        gpu_id = effective_settings.device.gpu_id
        device = torch.device(f"cuda:{gpu_id}" if gpu_id is not None else "cuda")
        if gpu_id is not None:
            torch.cuda.set_device(gpu_id)
        was_on_cuda = _module_occupies_cuda(module)
        reference_outputs = _compute_reference_outputs(module, sample_tensors, device)
        if effective_settings.offload_module_to_cpu or not was_on_cuda:
            deallocate_module(module)

    best_result: Optional[SerializedInterpreterResult] = None
    best_time: Optional[float] = None
    best_route = ""
    best_result_route = ""
    candidates: Dict[Tuple[str, int], Tuple[float, str, int]] = {}  # successful trials
    completed_trials: set[Tuple[str, int]] = (
        set()
    )  # trials that have tried (might be crashed)
    timeout_s: int = effective_settings.tuning_timeout_s

    with _SweepIPCWorkspace() as workspace:

        def _trial(
            route: str,
            iter_idx: int,
            *,
            phase: str,
            phase_iter: int,
            record_cache: bool = True,
            select_winner: bool = True,
        ) -> Tuple[Optional[float], Optional[SerializedInterpreterResult]]:
            """Run a single trial and return its result."""
            nonlocal best_result, best_time, best_route, best_result_route
            _LOGGER.info(f"&&&& TASK_BEGIN [iter={iter_idx}] BuildRoute = '{route}'")
            trial_settings = replace(
                effective_settings,
                build_route=route,
                tune_build_routes=None,
                tune_build_route_file=None,
                tuning_continue=False,
                tuning_dry_run=False,
                reuse_cached_engines=False,
                cache_built_engines=False,
            )
            require_engine = not select_winner
            trial = _spawn_route_trial(
                module=module,
                inputs=inputs,
                sample_tensors=sample_tensors,
                trial_settings=trial_settings,
                route=route,
                iter_idx=iter_idx,
                input_binding_names=input_binding_names,
                output_binding_names=output_binding_names,
                reference_outputs=reference_outputs,
                best_time_so_far=None if require_engine else best_time,
                require_engine=require_engine,
                workspace=workspace,
            )
            staged_in_workspace = bool(trial.get("_staged_in_workspace"))
            crashed = bool(trial.get("crashed"))
            error_message = trial.get("error_message") or ""
            accuracy_loss = trial.get("accuracy_loss")
            gpu_time = trial.get("gpu_time")
            # Matching trtexec selectTopPositiveKnobs: only positive finite latencies
            # can be valid trial measurements.
            if gpu_time is not None and (
                not math.isfinite(gpu_time) or gpu_time <= 0.0
            ):
                error_message = f"non-positive or non-finite gpu_time: {gpu_time}"
                gpu_time = None
            result = _serialized_result_from_trial(
                trial, allow_placeholder_engine=staged_in_workspace
            )
            if error_message:
                result = None
            if crashed:
                _LOGGER.warning(
                    f"&&&& TASK_ABORT [iter={iter_idx}] BuildRoute = '{route}': {error_message}"
                )
            elif error_message:
                _LOGGER.warning(
                    f"iter={iter_idx} route failed accuracy: {error_message}",
                )
            else:
                _LOGGER.info(f"&&&& TASK_END [iter={iter_idx}] BuildRoute = '{route}'")

            is_new_winner = (
                select_winner
                and gpu_time is not None
                and not crashed
                and not error_message
                and result is not None
                and (best_time is None or gpu_time < best_time)
            )
            keep_rebuilt_engine = (
                not select_winner
                and gpu_time is not None
                and not crashed
                and not error_message
                and result is not None
            )
            if staged_in_workspace:
                if is_new_winner or keep_rebuilt_engine:
                    workspace.promote_staged_engine_to_best(route=route)
                else:
                    workspace.discard_staged_engine()
            elif is_new_winner or keep_rebuilt_engine:
                workspace.clear_best_engine()

            if record_cache and cache_file and is_new_winner:
                assert result is not None
                _checkpoint_winner_generation(
                    cache_file,
                    iter_idx=iter_idx,
                    route=route,
                    result=result,
                    workspace=workspace,
                )

            if record_cache and cache_file:
                # An exception here can arrive after the row is already on disk.
                # Keep both generations; on resume only recorded iterations can win.
                tuning_cache.append_iteration(
                    cache_file,
                    iter_idx=iter_idx,
                    build_route=route,
                    crashed=crashed,
                    error_message=error_message,
                    accuracy_loss=accuracy_loss,
                    gpu_time_ms=gpu_time,
                )
                if is_new_winner:
                    _prune_persisted_winner_files(cache_file, keep_iter=iter_idx)
            elif not record_cache and keep_rebuilt_engine and cache_file:
                assert result is not None
                try:
                    _checkpoint_winner_generation(
                        cache_file,
                        iter_idx=iter_idx,
                        route=route,
                        result=result,
                        workspace=workspace,
                    )
                    _prune_persisted_winner_files(cache_file, keep_iter=iter_idx)
                except Exception as exc:
                    _LOGGER.debug(
                        "Skipping best-effort winner checkpoint after rebuild (%s)",
                        exc,
                    )

            if is_new_winner:
                best_time = gpu_time
                best_result = result
                best_route = route
                best_result_route = route
            if record_cache:
                completed_trials.add((phase, phase_iter))
            if gpu_time is not None and not crashed and not error_message:
                candidates[(phase, phase_iter)] = (gpu_time, route, iter_idx)
            del trial
            return (gpu_time if not crashed and not error_message else None), result

        phase_rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for row in cached_rows:
            iter_idx = row.get("iter")
            if (
                isinstance(iter_idx, bool)
                or not isinstance(iter_idx, int)
                or iter_idx < 0
                or not isinstance(row.get("build_route"), str)
            ):
                raise ValueError("Invalid tuning cache iteration")
            key = (
                ("phase1", iter_idx)
                if iter_idx < route_count
                else ("phase2", iter_idx - route_count)
            )
            if key in phase_rows:
                raise ValueError(f"Duplicate tuning cache iteration {key}")
            phase_rows[key] = row
            completed_trials.add(key)
            gpu_time = row.get("gpu_time")
            if (
                not row.get("crash")
                and not row.get("error_message")
                and isinstance(gpu_time, (int, float))
                and not isinstance(gpu_time, bool)
                and math.isfinite(gpu_time)
                and gpu_time > 0.0
            ):
                candidates[key] = (float(gpu_time), row["build_route"], row["iter"])
                if best_time is None or gpu_time < best_time:
                    best_time = float(gpu_time)
                    best_route = row["build_route"]

        for (phase, phase_iter), row in phase_rows.items():
            if phase == "phase1":
                expected_routes = routes
                expected_count = route_count
            elif search in TWO_PHASE_SEARCHES:
                continue
            else:
                raise ValueError("Non-mixed tuning cache contains phase2 records")
            if phase_iter < 0 or phase_iter >= expected_count:
                raise ValueError(f"Invalid {phase} iteration index {phase_iter}")
            if phase == "phase1" and row["iter"] != phase_iter:
                raise ValueError(
                    f"Invalid global iteration for phase1 iteration {phase_iter}"
                )
            if row["build_route"] != expected_routes[phase_iter]:
                raise ValueError(
                    f"Tuning cache route mismatch for {phase} iteration {phase_iter}"
                )

        sweep_start = time.monotonic()

        def _timeout_reached() -> bool:
            return timeout_s >= 0 and time.monotonic() - sweep_start >= timeout_s

        # Only two-phase searches need phase-1 timings; in ``full`` mode
        # ``route_count`` can be arbitrarily large so never pre-allocate ``[None] * route_count``.
        phase1_times: List[Optional[float]] = (
            [None] * route_count if search in TWO_PHASE_SEARCHES else []
        )
        i = 0
        while i < route_count:
            existing = phase_rows.get(("phase1", i))
            if existing is not None:
                if search in TWO_PHASE_SEARCHES:
                    value = existing.get("gpu_time")
                    if (
                        not existing.get("crash")
                        and not existing.get("error_message")
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        and value > 0.0
                    ):
                        phase1_times[i] = float(value)
                i += 1
                continue
            if _timeout_reached():
                _LOGGER.info(
                    f"Tuning timeout reached; stopping before phase1 iter {i}",
                )
                break
            route = routes[i]
            trial_time, trial_result = _trial(route, i, phase="phase1", phase_iter=i)
            if search in TWO_PHASE_SEARCHES:
                phase1_times[i] = trial_time
            del trial_result
            i += 1

        phase1_completed_count = sum(
            1 for phase, _ in completed_trials if phase == "phase1"
        )
        phase1_complete = phase1_completed_count == route_count
        if not phase1_complete and any(phase == "phase2" for phase, _ in phase_rows):
            raise ValueError(
                "Tuning cache contains phase2 records before phase1 completed"
            )
        if search in TWO_PHASE_SEARCHES and phase1_complete:
            if search == "mixed-fast":
                phase2 = expand_routes_mixed_fast(exprs, db, phase1_times)
            else:
                positive = identify_positive_knobs(exprs, phase1_times, db)
                phase2 = expand_routes_mixed(exprs, db, positive)
            phase2_count = getattr(phase2, "total_routes", None)
            if phase2_count is None:
                phase2_count = len(phase2)
            for (phase, phase_iter), row in phase_rows.items():
                if phase != "phase2":
                    continue
                if phase_iter < 0 or phase_iter >= phase2_count:
                    raise ValueError(f"Invalid phase2 iteration index {phase_iter}")
                if row["iter"] != route_count + phase_iter:
                    raise ValueError(
                        f"Invalid global iteration for phase2 iteration {phase_iter}"
                    )
                if row["build_route"] != phase2[phase_iter]:
                    raise ValueError(
                        f"Tuning cache route mismatch for phase2 iteration {phase_iter}"
                    )
            j = 0
            while j < phase2_count:
                if ("phase2", j) in phase_rows:
                    j += 1
                    continue
                if _timeout_reached():
                    _LOGGER.info(
                        f"Tuning timeout reached; stopping before {search} phase2 iter {j}",
                    )
                    break
                route = phase2[j]
                _trial(
                    route,
                    route_count + j,
                    phase="phase2",
                    phase_iter=j,
                )
                j += 1

        # Only the current winner's engine is retained on disk during the sweep.
        # On resume, reuse the checkpointed winner sidecar next to ``cache_file``
        # when available (matching trtexec ``recoverBestEngine``), falling back to
        # a single rebuild only if the saved engine file is missing or unreadable.
        while candidates:
            # Find the best candidate (lowest gpu_time, earliest iter on tie)
            _, (candidate_time, candidate_route, candidate_iter) = min(
                candidates.items(),
                key=lambda item: (item[1][0], item[1][2]),
            )
            best_time = candidate_time
            best_route = candidate_route
            if best_result is not None and best_result_route == candidate_route:
                break
            if cache_file:
                recovered = _load_persisted_winner(
                    cache_file,
                    expected_route=candidate_route,
                    expected_iter=candidate_iter,
                )
                if recovered is not None:
                    _LOGGER.info(
                        f"Reusing saved winner engine from iter {candidate_iter}",
                    )
                    _prune_persisted_winner_files(cache_file, keep_iter=candidate_iter)
                    best_result = recovered
                    best_result_route = candidate_route
                    break
            _LOGGER.info(
                f"Rebuilding historical best route from iter {candidate_iter} "
                "(saved winner engine unavailable)",
            )
            _, rebuilt = _trial(
                candidate_route,
                candidate_iter,
                phase="phase1",
                phase_iter=0,
                record_cache=False,
                select_winner=False,
            )
            if rebuilt is not None:
                best_result = rebuilt
                best_result_route = candidate_route
                break
            candidates = {
                key: value
                for key, value in candidates.items()
                if value[1] != candidate_route
            }

        if best_result is not None and best_result.serialized_engine is None:
            best_result = best_result._replace(
                serialized_engine=workspace.load_best_engine_bytes(route=best_route)
            )

    if best_result is None or best_result.serialized_engine is None:
        raise RuntimeError(
            "Global Performance Tuning sweep completed without a valid engine "
            "(all routes crashed or failed accuracy checks)."
        )

    _LOGGER.info(
        f"Selected best build route '{best_route}' with gpu_time={best_time if best_time is not None else float('nan'):.3f} ms"
    )
    settings.build_route = best_route
    if settings.cache_built_engines and engine_cache is not None:
        import tensorrt as trt
        from torch_tensorrt._features import ENABLED_FEATURES
        from torch_tensorrt.dynamo.conversion._conversion import (
            insert_engine_to_cache,
        )
        from torch_tensorrt.dynamo.conversion._TRTInterpreter import (
            TRTInterpreterResult,
        )
        from torch_tensorrt.logging import TRT_LOGGER

        winner_settings = replace(settings, build_route=best_route)
        if not ENABLED_FEATURES.refit:
            _LOGGER.warning(
                "Refit feature is not available, so the tuned engine will not be cached"
            )
        elif winner_settings.immutable_weights:
            _LOGGER.warning(
                "The engine weights are immutable, so the tuned engine will not be cached"
            )
        else:
            runtime = trt.Runtime(TRT_LOGGER)
            engine = runtime.deserialize_cuda_engine(best_result.serialized_engine)
            if engine is None:
                _LOGGER.warning(
                    "Failed to deserialize the tuned winner for engine caching"
                )
            else:
                hash_val = engine_cache.get_hash(module, inputs, winner_settings)
                insert_engine_to_cache(
                    hash_val,
                    TRTInterpreterResult(
                        engine=engine,
                        input_names=best_result.input_names,
                        output_names=best_result.output_names,
                        requires_output_allocator=best_result.requires_output_allocator,
                        requires_native_multidevice=best_result.requires_native_multidevice,
                        aliased_io=best_result.aliased_io,
                        num_user_outputs=best_result.num_user_outputs,
                        pytorch_plugin_ops=best_result.pytorch_plugin_ops,
                    ),
                    engine_cache,
                    winner_settings,
                    inputs,
                )
    return best_result
