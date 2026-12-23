# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime settings + the TRTRuntimeConfig shim + the ``runtime_config`` CM.

This module groups three closely related concepts together:

* :class:`RuntimeSettings` -- the user-facing, frozen dataclass of runtime-only
  knobs sampled at IExecutionContext creation (cuda_graph_strategy,
  dynamic_shapes_kernel_specialization_strategy, runtime_cache).
* :class:`TRTRuntimeConfig` -- the engine-internal shim that owns a
  :class:`RuntimeSettings` and the live ``trt.IRuntimeConfig`` derived from
  it. All ``ENABLED_FEATURES.tensorrt_rtx`` branching lives inside; callers in
  ``_TRTEngine`` and ``_TorchTensorRTModule`` stay uniform. Mirrors the C++
  ``torch_tensorrt::core::runtime::TRTRuntimeConfig`` struct.
* :func:`runtime_config` -- the runtime-mode context manager that toggles
  settings on every TRT submodule under a target for the duration of a
  ``with`` block.
* :func:`apply_runtime_settings` -- permanent apply to every TRT engine under a
  target, including engines loaded without a :class:`TorchTensorRTModule`.

Two ways to use ``RuntimeSettings``:

1. **Runtime context manager** -- toggle settings inside a ``with`` block.
2. **Permanent apply** -- call :func:`apply_runtime_settings` on any compiled
   module, :class:`ExportedProgram`, or AOT-loaded ``GraphModule``.

``RuntimeSettings`` is intentionally NOT part of ``CompilationSettings`` and is
NOT serialized into the engine tuple. It's purely an in-memory initialization
parameter / runtime override state.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt.dynamo._defaults import (
    CUDA_GRAPH_STRATEGY,
    DYNAMIC_SHAPES_KERNEL_SPECIALIZATION_STRATEGY,
    RUNTIME_CACHE_PATH,
)

if TYPE_CHECKING:
    from torch_tensorrt.runtime._runtime_cache import RuntimeCache

logger = logging.getLogger(__name__)

# Validation maps for the dataclass post-init. The TRT enum mappings live
# inside ``TRTRuntimeConfig._apply_settings`` so non-RTX imports don't trip
# over RTX-only enum symbols at module load time.
_DYNAMIC_SHAPES_KERNEL_STRATEGY_MAP: Dict[str, int] = {
    "lazy": 0,
    "eager": 1,
    "none": 2,
}
_CUDA_GRAPH_STRATEGY_MAP: Dict[str, int] = {
    "disabled": 0,
    "whole_graph_capture": 1,
}
_TORCHBIND_ENGINE_FQN = "__torch__.torch.classes.tensorrt.Engine"


@dataclass(frozen=True)
class RuntimeSettings:
    """Per-engine runtime-only knobs sampled at IExecutionContext creation.

    Fields:
        dynamic_shapes_kernel_specialization_strategy: ``"lazy" | "eager" | "none"``.
            TRT-RTX-only; no-op on standard TensorRT.
        cuda_graph_strategy: ``"disabled" | "whole_graph_capture"``. TRT-RTX-only.
        runtime_cache: ``None``, a disk path string, or a
            :class:`RuntimeCache`. ``None`` ⇒ no cache attached. A string is
            resolved by :class:`TorchTensorRTModule`, which builds the
            engine-implicit :class:`RuntimeCache`, owns it, and saves it on
            ``__del__``; engines themselves only ever receive ``None`` or a
            handle. A handle is the shared-cache form, typically obtained from
            :func:`torch_tensorrt.runtime.runtime_cache` -- multiple engines
            attaching the same handle share one ``IRuntimeCache``.
            For engines without a :class:`TorchTensorRTModule` (e.g. loaded
            via :func:`torch_tensorrt.load`), only ``None`` or a
            :class:`RuntimeCache` is accepted; a path string raises
            ``TypeError`` at the :func:`apply_runtime_settings` call site.
            TRT-RTX-only. The default is ``None`` on standard TensorRT, and
            :class:`TorchTensorRTModule` ignores a path string there.

    Equality compares all fields; for ``runtime_cache``, handle equality is
    by identity (same handle ⇒ same cache).

    Note on the default disk path: on TRT-RTX, the default ``runtime_cache``
    points at ``runtime_cache.bin`` in the Torch-TensorRT cache directory
    (``$TORCHTRT_HOME``, ``~/.cache/torch_tensorrt`` by default; see
    ``torch_tensorrt.dynamo._defaults.RUNTIME_CACHE_PATH``).
    Concurrent processes for the same user share that file via filelock --
    that prevents corruption, but **not** lost-update races (process A's
    save can clobber kernels process B just generated). For
    multi-process / CI / hyperparameter-sweep workloads where lost kernels
    materially slow you down, either give each worker its own
    ``runtime_cache="..."`` path or pass ``runtime_cache=None`` to opt out.
    """

    dynamic_shapes_kernel_specialization_strategy: str = (
        DYNAMIC_SHAPES_KERNEL_SPECIALIZATION_STRATEGY
    )
    cuda_graph_strategy: str = CUDA_GRAPH_STRATEGY
    runtime_cache: Optional[Union[str, "RuntimeCache"]] = field(  # noqa: F821
        default_factory=lambda: (
            RUNTIME_CACHE_PATH if ENABLED_FEATURES.tensorrt_rtx else None
        )
    )

    def __post_init__(self) -> None:
        if (
            self.dynamic_shapes_kernel_specialization_strategy
            not in _DYNAMIC_SHAPES_KERNEL_STRATEGY_MAP
        ):
            raise ValueError(
                "Invalid dynamic_shapes_kernel_specialization_strategy: "
                f"{self.dynamic_shapes_kernel_specialization_strategy!r}. "
                f"Expected one of {list(_DYNAMIC_SHAPES_KERNEL_STRATEGY_MAP)}."
            )
        if self.cuda_graph_strategy not in _CUDA_GRAPH_STRATEGY_MAP:
            raise ValueError(
                f"Invalid cuda_graph_strategy: {self.cuda_graph_strategy!r}. "
                f"Expected one of {list(_CUDA_GRAPH_STRATEGY_MAP)}."
            )
        # RuntimeSettings only takes effect on TRT-RTX builds. On standard
        # TensorRT, warn only for a non-default value: every module builds
        # the default settings, and the user did not ask for them. Callers
        # that want once-per-process behavior can filter via
        # ``warnings.simplefilter("once", UserWarning)``.
        if not ENABLED_FEATURES.tensorrt_rtx and self._has_non_default_value():
            warnings.warn(
                "RuntimeSettings is only honored on TRT-RTX builds; "
                "a non-default setting has no effect on standard TensorRT.",
                UserWarning,
                stacklevel=2,
            )

    def _has_non_default_value(self) -> bool:
        """Return True if a field differs from its default on standard TensorRT.

        There, the ``runtime_cache`` default is ``None``. An empty string also
        means no cache.
        """
        no_cache = self.runtime_cache is None or (
            isinstance(self.runtime_cache, str) and not self.runtime_cache
        )
        return (
            self.dynamic_shapes_kernel_specialization_strategy
            != DYNAMIC_SHAPES_KERNEL_SPECIALIZATION_STRATEGY
            or self.cuda_graph_strategy != CUDA_GRAPH_STRATEGY
            or not no_cache
        )

    def merge(self, **overrides: Any) -> "RuntimeSettings":
        """Return a new ``RuntimeSettings`` with ``overrides`` applied on top of self."""
        unknown = set(overrides) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise TypeError(
                f"Unknown RuntimeSettings field(s): {sorted(unknown)}. "
                f"Valid fields: {[f.name for f in dataclasses.fields(self)]}."
            )
        return dataclasses.replace(self, **overrides)


class TRTRuntimeConfig:
    """Owns ``RuntimeSettings`` + the live ``trt.IRuntimeConfig`` for one engine.

    All TRT-RTX feature-flag branching lives in this class -- callers in
    ``_TRTEngine`` and ``_TorchTensorRTModule`` stay uniform. Mirrors the C++
    ``TRTRuntimeConfig`` struct.

    On non-RTX builds, ``self._live`` stays ``None`` and the strategy /
    runtime-cache plumbing is short-circuited; ``create_execution_context``
    picks the legacy ``cuda_engine.create_execution_context(strategy)``
    overload.
    """

    def __init__(self, settings: Optional[RuntimeSettings] = None) -> None:
        self._settings: RuntimeSettings = settings or RuntimeSettings(
            runtime_cache=None
        )
        # Live trt.IRuntimeConfig (RTX) or None (non-RTX / pre-init).
        self._live: Any = None

    @property
    def settings(self) -> RuntimeSettings:
        """The current ``RuntimeSettings``. Mutate only via :meth:`set_settings`."""
        return self._settings

    def set_settings(self, new: RuntimeSettings) -> bool:
        """Apply ``new`` settings. Returns True iff the value actually changed.

        On change, invalidates the live ``IRuntimeConfig`` and signals callers
        to recreate the ``IExecutionContext``. Disk persistence of any prior
        implicit cache handle is the module's responsibility (see
        ``TorchTensorRTModule._set_managed_handle``); this method is a
        pure-execution swap.
        """
        if new == self._settings:
            return False
        self._settings = new
        self.reset()
        return True

    def ensure_initialized(self, cuda_engine: Any) -> None:
        """Lazy-create the live ``trt.IRuntimeConfig`` and apply settings.

        No-op on non-TRT-RTX builds, where there is no ``IRuntimeConfig`` to
        configure.
        """
        if not ENABLED_FEATURES.tensorrt_rtx:
            return
        if self._live is not None:
            return
        self._live = cuda_engine.create_runtime_config()
        try:
            self._apply_settings()
        except Exception:
            # Reset the live config so a later ensure_initialized rebuilds it
            # instead of short-circuiting on the guard above.
            self._live = None
            raise

    def reset(self) -> None:
        """Drop the live ``IRuntimeConfig``; the next ``ensure_initialized`` rebuilds."""
        self._live = None

    def create_execution_context(
        self,
        cuda_engine: Any,
        allocation_strategy: Any,
    ) -> Any:
        """Lazy-init + create a fresh ``IExecutionContext``.

        Picks the right ``cuda_engine.create_execution_context`` overload
        (``IRuntimeConfig`` vs ``ExecutionContextAllocationStrategy``) so
        callers stay free of any ``ENABLED_FEATURES.tensorrt_rtx`` branching.
        """
        if ENABLED_FEATURES.tensorrt_rtx:
            self.ensure_initialized(cuda_engine)
            assert self._live is not None
            self._live.set_execution_context_allocation_strategy(allocation_strategy)
            return cuda_engine.create_execution_context(self._live)
        return cuda_engine.create_execution_context(allocation_strategy)

    def uses_internal_capture(self, cudagraphs_enabled: bool) -> bool:
        """Returns True if TRT-RTX owns capture/replay for the current settings.

        Caller should then bypass its own ``torch.cuda.CUDAGraph`` capture
        around ``execute_async_v3``. Always False on non-RTX builds.
        """
        if not ENABLED_FEATURES.tensorrt_rtx:
            return False
        return self._settings.cuda_graph_strategy != "disabled" or cudagraphs_enabled

    def is_monolithic_capturable(
        self,
        has_dynamic_inputs: bool,
        context: Any,
        stream: Any,
    ) -> bool:
        """Returns True iff this engine can be safely wrapped by an outer monolithic capture.

        Mirrors C++ ``TRTRuntimeConfig::is_monolithic_capturable``. Non-RTX
        builds always return True.
        """
        if not ENABLED_FEATURES.tensorrt_rtx:
            return True
        if not context.is_stream_capturable(stream.cuda_stream):
            return False
        # "lazy" kernel specialization swaps specialized kernels mid-run when an
        # input has a dynamic dimension; for static-shape engines the kernels
        # are fixed at setup and the captured graph stays valid.
        return not (
            self._settings.dynamic_shapes_kernel_specialization_strategy == "lazy"
            and has_dynamic_inputs
        )

    # ------------------------------------------------------------------
    # Internal: apply self._settings to self._live
    # ------------------------------------------------------------------

    def _apply_settings(self) -> None:
        """Apply ``self._settings`` to the live ``trt.IRuntimeConfig``.

        Resolves ``runtime_cache``, which must be ``None`` or a
        :class:`RuntimeCache` -- something that *owns* what it points at. A
        ``RuntimeCache``'s ``ensure_cache`` materializes the inner
        ``IRuntimeCache`` on first use and drains any pending warm bytes loaded
        into the handle's pending buffer at construction time (by
        ``_TorchTensorRTModule._resolve_runtime_cache`` for engine-implicit
        handles, or by the ``runtime_cache`` CM for shared ones).

        Path strings are resolved upstream by ``TorchTensorRTModule`` and are
        rejected here: a string owns nothing, so honoring one would mean
        building a handle this method does not outlive, handing its
        ``IRuntimeCache`` to ``_live``, and letting it be collected on return.
        """
        # Deferred imports: trt is import-aliased to tensorrt_rtx on RTX builds,
        # and _runtime_cache imports this module's RuntimeSettings.
        import tensorrt as trt
        from torch_tensorrt.runtime._runtime_cache import RuntimeCache

        self._live.dynamic_shapes_kernel_specialization_strategy = (
            self._to_trt_ds_strategy(trt)
        )
        logger.info(
            "Dynamic shapes kernel specialization strategy: "
            f"{self._settings.dynamic_shapes_kernel_specialization_strategy}"
        )
        self._live.cuda_graph_strategy = self._to_trt_cg_strategy(trt)
        logger.info(f"CUDA graph strategy: {self._settings.cuda_graph_strategy}")

        rc = self._settings.runtime_cache
        if rc is None:
            logger.debug("Runtime cache disabled (no RuntimeCache provided).")
        elif isinstance(rc, RuntimeCache):
            self._live.set_runtime_cache(rc.ensure_cache(self._live))
        else:
            raise TypeError(
                f"runtime_cache must be None or a RuntimeCache by the time it "
                f"reaches TRTRuntimeConfig; got {type(rc).__name__}. Path "
                f"strings are resolved by TorchTensorRTModule -- an engine "
                f"used without one must be given a RuntimeCache explicitly."
            )
        logger.info("TensorRT-RTX runtime config configured")

    def _to_trt_ds_strategy(self, trt: Any) -> Any:
        return {
            "lazy": trt.DynamicShapesKernelSpecializationStrategy.LAZY,
            "eager": trt.DynamicShapesKernelSpecializationStrategy.EAGER,
            "none": trt.DynamicShapesKernelSpecializationStrategy.NONE,
        }[self._settings.dynamic_shapes_kernel_specialization_strategy]

    def _to_trt_cg_strategy(self, trt: Any) -> Any:
        return {
            "disabled": trt.CudaGraphStrategy.DISABLED,
            "whole_graph_capture": trt.CudaGraphStrategy.WHOLE_GRAPH_CAPTURE,
        }[self._settings.cuda_graph_strategy]


# ---------------------------------------------------------------------------
# runtime_config(...) CM and factory
# ---------------------------------------------------------------------------


class _RuntimeConfigContextManager:
    """Pool CM that applies ``RuntimeSettings`` overrides to every TRT submodule.

    Walks ``named_modules()`` once on enter, snapshots prior settings per
    engine, sets ``mod.runtime_settings = merged`` per engine. Restores on
    exit using the same snapshot dict.

    Yields the target (or tuple of targets) so users can write
    ``with runtime_config(model, ...) as m: m(*inputs)``.
    """

    def __init__(
        self,
        target_or_targets: Union["torch.nn.Module", Sequence["torch.nn.Module"]],
        **overrides: Any,
    ) -> None:
        # Validate keys against RuntimeSettings field names (typo => raise here,
        # not silently no-op later).
        valid_fields = {f.name for f in dataclasses.fields(RuntimeSettings)}
        unknown = set(overrides) - valid_fields
        if unknown:
            raise TypeError(
                f"Unknown RuntimeSettings field(s): {sorted(unknown)}. "
                f"Valid fields: {sorted(valid_fields)}."
            )

        if isinstance(target_or_targets, torch.nn.Module):
            self._targets: Tuple[torch.nn.Module, ...] = (target_or_targets,)
            self._yield_tuple = False
        else:
            self._targets = tuple(target_or_targets)
            self._yield_tuple = True
        self._overrides = overrides
        # Engine ↔ prior RuntimeSettings snapshot; populated on enter.
        self._saved: Dict[Any, RuntimeSettings] = {}

    def __enter__(self) -> Union["torch.nn.Module", Tuple["torch.nn.Module", ...]]:
        # Drain the traversal before mutating; raise on unsupported engines
        # before any settings are changed.
        engines = list(_iter_trt_engines(self._targets))

        if any(owner is None for owner, _ in engines):
            raise TypeError(
                "runtime_config() encountered module-less TRT engine(s) that it "
                "cannot snapshot and restore on exit. "
                "Use apply_runtime_settings() for engines loaded without a "
                "TorchTensorRTModule (e.g. via torch_tensorrt.load())."
            )

        for owner, _ in engines:
            if owner in self._saved:
                # The same TRTModule appears under multiple targets in the
                # list (or the tree contains a cycle). Don't snapshot twice.
                continue
            current = owner.runtime_settings
            self._saved[owner] = current
            merged = current.merge(**self._overrides)
            owner.runtime_settings = merged

        return self._targets if self._yield_tuple else self._targets[0]

    def __exit__(self, *args: Any) -> None:
        for mod, prior in self._saved.items():
            mod.runtime_settings = prior


def runtime_config(
    target_or_targets: Union["torch.nn.Module", Sequence["torch.nn.Module"]],
    **overrides: Any,
) -> _RuntimeConfigContextManager:
    """Context manager that applies ``RuntimeSettings`` overrides to all TRT
    engines under ``target_or_targets`` for the duration of the ``with`` block.

    Accepts the same kwargs as :class:`RuntimeSettings` fields. The pool
    semantics collapse N knob changes into one ``update_runtime_settings`` call
    per engine, which means exactly two ``IExecutionContext`` recreates per
    engine (one on enter, one on exit) regardless of how many overrides are
    passed.

    Yields the target module (single form) or a tuple of targets (list form),
    by-reference -- same object the caller passed in.
    """
    return _RuntimeConfigContextManager(target_or_targets, **overrides)


# ---------------------------------------------------------------------------
# Sugar wrappers for the two strategy knobs
# ---------------------------------------------------------------------------


def set_dynamic_shapes_kernel_strategy(
    target_or_targets: Union["torch.nn.Module", Sequence["torch.nn.Module"]],
    strategy: str,
) -> _RuntimeConfigContextManager:
    """Context manager that sets the dynamic-shapes kernel specialization
    strategy on all TRT engines under ``target_or_targets``.

    Accepts ``"lazy"``, ``"eager"``, or ``"none"``. Delegates to
    :func:`runtime_config`.
    """
    return runtime_config(
        target_or_targets, dynamic_shapes_kernel_specialization_strategy=strategy
    )


def _send_settings_to_engine(engine: Any, rs: RuntimeSettings) -> None:
    """Push ``rs`` to whichever TRT engine flavor is attached.

    Dispatches on engine flavor: Python ``TRTEngine`` uses the native
    ``update_runtime_settings`` method; torchbind engines expect int-valued
    strategies and a torchbind handle rather than the Python facade.
    """
    from torch_tensorrt.dynamo.runtime._TRTEngine import TRTEngine
    from torch_tensorrt.runtime._runtime_cache import _to_torchbind_handle

    if isinstance(engine, TRTEngine):
        engine.update_runtime_settings(rs)
    else:
        engine.update_runtime_settings(
            _DYNAMIC_SHAPES_KERNEL_STRATEGY_MAP[
                rs.dynamic_shapes_kernel_specialization_strategy
            ],
            _CUDA_GRAPH_STRATEGY_MAP[rs.cuda_graph_strategy],
            _to_torchbind_handle(rs.runtime_cache),
        )


def _is_trt_engine(obj: Any) -> bool:
    """True iff ``obj`` is a TRT engine on either runtime.

    ``isinstance(obj, torch.classes.tensorrt.Engine)`` is unusable -- it raises
    ``TypeError`` on cpp rt and ``RuntimeError`` on python-only rt.  Compare
    ``_type().qualified_name()`` on the torchbind flavor, guarded against the
    ``AttributeError`` the Python engine raises on that method.
    """
    from torch_tensorrt.dynamo.runtime._TRTEngine import TRTEngine

    if isinstance(obj, TRTEngine):
        return True
    if isinstance(obj, torch.ScriptObject):
        try:
            return bool(obj._type().qualified_name() == _TORCHBIND_ENGINE_FQN)
        except AttributeError:
            pass
    return False


def _iter_trt_engines(
    target_or_targets: Any,
) -> Any:
    """Yield ``(owner_or_None, engine)`` for every TRT engine reachable from ``target_or_targets``.

    ``owner_or_None`` is the :class:`TorchTensorRTModule` that holds the
    engine, or ``None`` for a bare engine constant (e.g. in an AOT-loaded
    ``GraphModule``).

    Accepts an ``nn.Module``, a ``torch.export.ExportedProgram``, or a
    sequence of those. Results are deduped by ``id(engine)``.
    """
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import TorchTensorRTModule

    seen: Set[int] = set()

    def _visit_ep(ep: Any) -> Any:
        for obj in ep.constants.values():
            if _is_trt_engine(obj) and id(obj) not in seen:
                seen.add(id(obj))
                yield (None, obj)

    def _visit_module(root: torch.nn.Module) -> Any:
        for _, mod in root.named_modules():
            if isinstance(mod, TorchTensorRTModule) and mod.engine is not None:
                if id(mod.engine) not in seen:
                    seen.add(id(mod.engine))
                    yield (mod, mod.engine)
            if isinstance(mod, torch.fx.GraphModule):
                for node in mod.graph.nodes:
                    if node.op == "get_attr":
                        parts = node.target.split(".")
                        obj: Any = mod
                        try:
                            for part in parts:
                                obj = getattr(obj, part)
                        except AttributeError:
                            continue
                        if _is_trt_engine(obj) and id(obj) not in seen:
                            seen.add(id(obj))
                            yield (None, obj)

    def _visit_one(t: Any) -> Any:
        if isinstance(t, torch.export.ExportedProgram):
            yield from _visit_ep(t)
        elif isinstance(t, torch.nn.Module):
            yield from _visit_module(t)
        else:
            raise TypeError(
                f"_iter_trt_engines(): each target must be an nn.Module or "
                f"ExportedProgram; got {type(t).__name__}. "
                "For a torch_tensorrt.load() result, pass the ExportedProgram "
                "directly or call .module() on it."
            )

    if isinstance(target_or_targets, (torch.nn.Module, torch.export.ExportedProgram)):
        yield from _visit_one(target_or_targets)
    elif isinstance(target_or_targets, Iterable):
        for t in target_or_targets:
            yield from _visit_one(t)
    else:
        raise TypeError(
            f"_iter_trt_engines(): target must be an nn.Module, an "
            f"ExportedProgram, or a sequence of those; got "
            f"{type(target_or_targets).__name__}."
        )


def apply_runtime_settings(
    target_or_targets: Any,
    settings: "RuntimeSettings",
) -> int:
    """Apply ``settings`` permanently to every TRT engine reachable from ``target_or_targets``.

    Returns the number of engines updated.  Raises :exc:`RuntimeError` if no
    TRT engines are found (the shape of the silent-no-op bug this function
    removes) and :exc:`TypeError` if ``settings.runtime_cache`` is a path
    string and any reachable engine has no :class:`TorchTensorRTModule` to own
    the resulting handle.

    Accepted targets:

    * :class:`torch.nn.Module` -- compiled result of
      :func:`torch_tensorrt.compile`.
    * :class:`torch.export.ExportedProgram` -- loaded result of
      :func:`torch_tensorrt.load`.
    * A sequence (list / tuple) of the above.

    **Ownership rule for module-less engines** (e.g. an AOT-loaded artifact):
    ``settings.runtime_cache`` must be ``None`` or a :class:`RuntimeCache` you
    own.  A path string is accepted only where a :class:`TorchTensorRTModule`
    can own the result and save it on ``__del__``.  If you pass
    ``RuntimeSettings()`` on TRT-RTX (whose default ``runtime_cache`` is a
    path string there), you will get a :exc:`TypeError`.  Pass
    ``RuntimeSettings(runtime_cache=None)`` or supply a
    :class:`RuntimeCache` explicitly.

    **Warm-load is also the caller's responsibility.**  On TRT-RTX, when a
    :class:`TorchTensorRTModule` is present it calls :meth:`RuntimeCache.load`
    automatically (via ``_resolve_runtime_cache``), so cached kernels are
    available from the first execute without any caller action.  For module-less
    engines there is no equivalent hook — the caller must call
    :meth:`RuntimeCache.load` (or :meth:`RuntimeCache.load_from_stream`) before
    passing the handle to :func:`apply_runtime_settings`, or the engine will
    start with an empty cache regardless of what is on disk.

    Settings are never serialized; they do not survive
    :func:`torch_tensorrt.save`.  Re-apply after each :func:`torch_tensorrt.load`.
    """
    if not isinstance(settings, RuntimeSettings):
        raise TypeError(
            f"apply_runtime_settings(): 'settings' must be a RuntimeSettings; "
            f"got {type(settings).__name__}."
        )

    # Drain traversal before mutating (validate-then-apply).
    engines = list(_iter_trt_engines(target_or_targets))

    if not engines:
        raise RuntimeError(
            "apply_runtime_settings(): no TRT engines found under the target(s). "
            "If the model fell back entirely to PyTorch (no TRT subgraphs were "
            "compiled), no engines exist to configure."
        )

    # A path string needs a module to own the resulting RuntimeCache and save
    # it on __del__.  Module-less engines have no such owner.
    if isinstance(settings.runtime_cache, str):
        module_less_count = sum(1 for owner, _ in engines if owner is None)
        if module_less_count:
            raise TypeError(
                f"apply_runtime_settings(): settings.runtime_cache is a path "
                f"string ({settings.runtime_cache!r}), but {module_less_count} "
                "engine(s) in the target have no TorchTensorRTModule to own the "
                "resulting RuntimeCache and persist it on __del__. "
                "Pass runtime_cache=None (no JIT cache) or a RuntimeCache "
                "you own and save explicitly."
            )

    for owner, engine in engines:
        if owner is not None:
            owner.runtime_settings = settings
        else:
            _send_settings_to_engine(engine, settings)

    return len(engines)
