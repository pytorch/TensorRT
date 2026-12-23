# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import itertools
import logging
import os
import uuid
import warnings
from datetime import datetime
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import tensorrt as trt
import torch
import torch.fx
from torch.fx.experimental.proxy_tensor import unset_fake_temporarily
from torch.fx.node import _get_qualified_name
from torch.fx.passes.shape_prop import TensorMetadata
from torch.utils._python_dispatch import _disable_current_modes
from torch_tensorrt import ENABLED_FEATURES
from torch_tensorrt._enums import dtype
from torch_tensorrt._Input import Input
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo._engine_cache import EngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS as CONVERTERS,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    CallingConvention,
)
from torch_tensorrt.dynamo.conversion._TRTBuilderMonitor import (
    EventBuilderMonitor,
    TRTBulderMonitor,
)
from torch_tensorrt.dynamo.conversion.converter_utils import (
    UINT8_COMPARISONS,
    UINT8_DATA_MOVEMENT_OPS,
    get_node_io,
    get_node_name,
    get_trt_tensor,
    makes_uint8_tensor,
    node_dtype,
    to_torch,
    widen_uint8,
    wrap_to_uint8,
)
from torch_tensorrt.dynamo.debug._DebuggerConfig import DebuggerConfig
from torch_tensorrt.dynamo.debug._supports_debugger import cls_supports_debugger
from torch_tensorrt.dynamo.observer import Observer
from torch_tensorrt.dynamo.utils import (
    DYNAMIC_DIM,
    deallocate_module,
    get_cpu_memory_usage,
    validate_optimization_profiles,
)
from torch_tensorrt.logging import TRT_LOGGER
from torch_tensorrt.reporting import current_emitter

_LOGGER: logging.Logger = logging.getLogger(__name__)

_UINT8_VALUE_PICKING_OPS = {
    torch.ops.aten.index.Tensor,
    torch.ops.aten.gather.default,
}

TRT_INTERPRETER_CALL_PRE_OBSERVER: Observer[Callable[[torch.fx.GraphModule], None]] = (
    Observer("TRT_INTERPRETER_CALL_PRE_OBSERVER")
)


class UnsupportedOperatorException(RuntimeError):
    pass


class TRTInterpreterResult(NamedTuple):
    engine: trt.ICudaEngine
    input_names: List[str]
    output_names: List[str]
    requires_output_allocator: bool
    requires_native_multidevice: bool
    # Per-output aliasing info. Map of engine output binding name -> tuple of
    # (input binding name, alias-kind string). The kind is "kv_cache_update"
    # for TRT-enforced aliasing (IKVCacheUpdateLayer) or "user" for
    # Torch-TensorRT-declared aliasing. The runtime uses this to bind aliased
    # outputs to their input device pointers and skip fresh allocation.
    #
    # The interpreter appends hidden mutation outputs after user outputs.
    # num_user_outputs preserves this boundary even for aliased user returns.
    aliased_io: dict[str, tuple[str, str]] = {}
    # Explicit count: a user return may itself be an aliased output.
    num_user_outputs: Optional[int] = None
    pytorch_plugin_ops: List[str] = []


def _named_compute_capability(major: int, minor: int) -> "trt.ComputeCapability":
    """Map a compute capability to the TensorRT-RTX enum member naming it.

    The return annotation is quoted: ``ComputeCapability`` exists only in the
    TensorRT-RTX bindings, and an unquoted annotation is evaluated at import time on
    every backend.

    Raises when TensorRT-RTX does not name the architecture: an explicit request for an
    unsupported target is a user error and should stay loud.
    """
    name = f"SM{major}{minor}"
    if (compute_capability := getattr(trt.ComputeCapability, name, None)) is None:
        supported = [m for m in dir(trt.ComputeCapability) if m.startswith("SM")]
        raise ValueError(
            f"TensorRT-RTX has no compute capability {name} for requested "
            f"target ({major}, {minor}). Supported: {supported}"
        )
    return compute_capability


def _set_declared_compute_capabilities(
    builder_config: trt.IBuilderConfig,
    declared: Sequence[Tuple[int, int]],
) -> None:
    """Declare the architectures the artifact is built for, by name."""
    builder_config.num_compute_capabilities = len(declared)
    for idx, (major, minor) in enumerate(declared):
        if not builder_config.set_compute_capability(
            _named_compute_capability(major, minor), idx
        ):
            raise RuntimeError(
                f"Failed to set TensorRT-RTX compute capability SM{major}{minor}"
            )
    _LOGGER.info(f"Targeting TensorRT-RTX compute capabilities {declared}")


def _set_current_compute_capability(builder_config: trt.IBuilderConfig) -> None:
    """Declare the current device, for a build that named no targets.

    ComputeCapability.CURRENT rather than an SM<major><minor> lookup: TensorRT-RTX names
    only a subset of architectures, and the implicit path must not start failing on
    hosts that build fine today.
    """
    builder_config.num_compute_capabilities = 1
    if not builder_config.set_compute_capability(trt.ComputeCapability.CURRENT, 0):
        raise RuntimeError(
            "Failed to set the TensorRT-RTX compute capability of the current device"
        )
    _LOGGER.info("Targeting the TensorRT-RTX compute capability of the current device")


def set_rtx_compute_capabilities(
    builder_config: trt.IBuilderConfig,
    declared: Optional[Sequence[Tuple[int, int]]],
) -> None:
    """Tell the TensorRT-RTX builder which architectures to build for.

    An undeclared target is resolved rather than skipped: the builder default leaves
    num_compute_capabilities at 0, and a refittable graph then fails with "Compatible
    cubin or ptx module for device target '75' not found".
    """
    if declared:
        _set_declared_compute_capabilities(builder_config, declared)
    else:
        _set_current_compute_capability(builder_config)


@cls_supports_debugger
class TRTInterpreter(torch.fx.Interpreter):  # type: ignore[misc]
    def __init__(
        self,
        module: torch.fx.GraphModule,
        input_specs: Sequence[Input],
        output_dtypes: Optional[Sequence[dtype]] = None,
        compilation_settings: CompilationSettings = CompilationSettings(),
        engine_cache: Optional[EngineCache] = None,
        *,
        input_binding_names: Optional[Sequence[str]] = None,
        output_binding_names: Optional[Sequence[str]] = None,
        _debugger_config: Optional[DebuggerConfig] = None,
        skip_conversion_validation: bool = False,
    ):
        super().__init__(module)

        self.logger = TRT_LOGGER
        self.builder = trt.Builder(self.logger)
        self._debugger_config = _debugger_config
        flag = 0
        # rtx build has strongly typed enabled by default at the network level
        if not ENABLED_FEATURES.tensorrt_rtx:
            STRONGLY_TYPED = 1 << (int)(
                trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
            )
            flag |= STRONGLY_TYPED

        self.ctx = ConversionContext(
            self.builder.create_network(flag), compilation_settings
        )

        self.compilation_settings = compilation_settings
        # Always update the global converter registry with the current compilation
        # settings.  The registry is a process-global singleton; without an
        # unconditional update, torch_executed_ops set by one compilation leak
        # into subsequent compilations in the same process (e.g. across tests in
        # an xdist worker), making those ops incorrectly appear as disallowed.
        CONVERTERS.set_compilation_settings(compilation_settings)
        self.validate_compile_settings()
        # compile_module already walked CONVERTERS via get_graph_converter_support.
        # When that count was complete under require_full_compilation, this extra
        # get() pass cannot find missing ops; skip it.
        if not skip_conversion_validation:
            missing_ops = self.validate_conversion()
            if missing_ops:
                warnings.warn(
                    "Interpretation will fail due to missing operations \n"
                    + "\n".join(f"{i}" for i in missing_ops)
                )

        # Optimization profiles. Profiles are an ordered list on
        # ``Input.profiles``; profile index i is built from each input's
        # ``profiles[i]``. The count is derived from the input specs (submodule
        # inputs inherit the same number of profiles via propagation). It is
        # ``0`` when no input declares ``profiles``, in which case we fall back
        # to the historical behavior: a single profile for dynamic inputs and
        # none for fully static engines.
        self.optimization_profile_count: int = validate_optimization_profiles(
            input_specs
        )
        has_dynamic_input = any(
            input_spec.shape_mode == Input._ShapeMode.DYNAMIC
            for input_spec in input_specs
        )
        num_profiles = (
            self.optimization_profile_count
            if self.optimization_profile_count
            else (1 if has_dynamic_input else 0)
        )
        self.optimization_profiles: Optional[List[trt.IOptimizationProfile]] = (
            [self.builder.create_optimization_profile() for _ in range(num_profiles)]
            if num_profiles > 0
            else None
        )

        self.input_specs = input_specs
        self.input_specs_iter = 0
        self._cur_node_name: Optional[str] = None
        self._cur_node: Optional[torch.fx.Node] = None
        self._input_names: List[str] = []
        self._output_names: List[str] = []
        # Per-output binding aliasing: output_name -> (input_binding_name, kind_str).
        # `kind_str` is "kv_cache_update" or "user". Populated by aliased
        # converters and reconciled with engine.get_aliased_input_tensor.
        self._aliased_io: Dict[str, Tuple[str, str]] = {}

        # User-supplied binding-name overrides (engine-converter API only).
        # The caller has already validated these against the exported
        # program's in_spec / out_spec, so the lists are guaranteed to have
        # one entry per placeholder / output in FX's flattened order.  The
        # interpreter just indexes into them positionally.
        self._user_input_binding_names: Optional[List[str]] = (
            list(input_binding_names) if input_binding_names is not None else None
        )
        self._user_output_binding_names: Optional[List[str]] = (
            list(output_binding_names) if output_binding_names is not None else None
        )
        self._itensor_to_tensor_meta: Dict[trt.tensorrt.ITensor, TensorMetadata] = (
            dict()
        )

        # Data types for TRT Module output Tensors
        self.output_dtypes = (
            [dtype._from(o) for o in output_dtypes] if output_dtypes else None
        )

        # Mapping of constants to shapes and dtypes
        self.const_mapping: Dict[str, Tuple[Sequence[int], str]] = {}

        # Engine cache for storing and reusing TRT engines
        self.engine_cache = engine_cache

    def validate_conversion(self) -> Set[str]:
        missing_converters: Set[str] = set()

        for node in self.module.graph.nodes:
            if node.op == "call_function" and CONVERTERS.get(node) is None:
                missing_converters.add(f"{node.op} {_get_qualified_name(node.target)}")
            elif node.op == "call_method" and CONVERTERS.get(node) is None:
                missing_converters.add(f"{node.op} torch.Tensor.{node.target}")
            elif node.op == "call_module":
                submod = self.fetch_attr(node.target)
                submod_type = getattr(submod, "_base_class_origin", type(submod))
                if CONVERTERS.get(node) is None:
                    missing_converters.add(f"{node.op} {torch.typename(submod_type)}")

        return missing_converters

    @staticmethod
    def _args_str(args: List[Any]) -> str:
        def clean_repr(x: Any, depth: int = 0) -> Any:
            if isinstance(x, trt.ITensor):
                return f"{x.name} <tensorrt.ITensor [shape={x.shape}, dtype={x.dtype}]>"
            elif isinstance(x, torch.Tensor):
                return f"<torch.Tensor [shape={x.shape}, dtype={x.dtype}]>"
            elif isinstance(x, np.ndarray):
                return (
                    f"<torch.Tensor as np.ndarray [shape={x.shape}, dtype={x.dtype}]>"
                )
            elif isinstance(x, Sequence) and not isinstance(x, str):
                if depth < 3:
                    return type(x)([clean_repr(i, depth=depth + 1) for i in x])  # type: ignore[call-arg]
                else:
                    return "(...)"
            else:
                return f"{x} <{type(x).__name__}>"

        str_args = [clean_repr(a) for a in args]
        return repr(tuple(str_args))

    def validate_compile_settings(self) -> None:
        pass

    def _populate_trt_builder_config(
        self,
        strict_type_constraints: bool = False,
        tactic_sources: Optional[int] = None,
    ) -> trt.IBuilderConfig:
        builder_config = self.builder.create_builder_config()

        # Enable TRT's native multi-device runtime preview feature when the
        # Torch-TRT runtime was built with NCCL collectives support. Without
        # this, IBuilder::buildEngineWithConfig() rejects networks that contain
        # IDistCollectiveLayer with "PreviewFeature::kMULTIDEVICE_RUNTIME_10_16
        # is not enabled in the builder config".
        if ENABLED_FEATURES.native_trt_collectives and hasattr(
            trt.PreviewFeature, "MULTIDEVICE_RUNTIME_10_16"
        ):
            builder_config.set_preview_feature(
                trt.PreviewFeature.MULTIDEVICE_RUNTIME_10_16, True
            )

        if self._debugger_config and self._debugger_config.engine_builder_monitor:
            builder_config.progress_monitor = TRTBulderMonitor()
        elif current_emitter() is not None:
            builder_config.progress_monitor = EventBuilderMonitor()

        if self.compilation_settings.workspace_size != 0:
            builder_config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE, self.compilation_settings.workspace_size
            )

        if is_tensorrt_version_supported("8.2"):
            builder_config.profiling_verbosity = (
                trt.ProfilingVerbosity.DETAILED
                if self._debugger_config
                else trt.ProfilingVerbosity.LAYER_NAMES_ONLY
            )

        if is_tensorrt_version_supported("8.6"):
            if self.compilation_settings.max_aux_streams is not None:
                _LOGGER.info(
                    f"Setting max aux streams to {self.compilation_settings.max_aux_streams}"
                )
                builder_config.max_aux_streams = (
                    self.compilation_settings.max_aux_streams
                )
            if self.compilation_settings.version_compatible:
                _LOGGER.info("Using version compatible")
                builder_config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
                builder_config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
            if self.compilation_settings.hardware_compatible:
                _LOGGER.info("Using hardware compatible")
                builder_config.hardware_compatibility_level = (
                    trt.HardwareCompatibilityLevel.AMPERE_PLUS
                )
            if self.compilation_settings.optimization_level is not None:
                _LOGGER.info(
                    f"Using optimization level {self.compilation_settings.optimization_level}"
                )
                builder_config.builder_optimization_level = (
                    self.compilation_settings.optimization_level
                )

        builder_config.engine_capability = (
            self.compilation_settings.engine_capability.to(trt.EngineCapability)
        )
        builder_config.avg_timing_iterations = (
            self.compilation_settings.num_avg_timing_iters
        )

        if self.compilation_settings.device.device_type == trt.DeviceType.DLA:
            device_info = torch.cuda.get_device_properties(
                self.compilation_settings.device.gpu_id
            )
            assert (device_info.major == 8 and device_info.minor == 7) or (
                device_info.major == 7 and device_info.minor == 2
            ), "DLA is not available on non AGX systems"
            builder_config.DLA_core = self.compilation_settings.device.dla_core
            _LOGGER.info(f"Using DLA core {self.compilation_settings.device.dla_core}")
            builder_config.set_memory_pool_limit(
                trt.MemoryPoolType.DLA_MANAGED_SRAM,
                self.compilation_settings.dla_sram_size,
            )
            builder_config.set_memory_pool_limit(
                trt.MemoryPoolType.DLA_LOCAL_DRAM,
                self.compilation_settings.dla_local_dram_size,
            )
            builder_config.set_memory_pool_limit(
                trt.MemoryPoolType.DLA_GLOBAL_DRAM,
                self.compilation_settings.dla_global_dram_size,
            )

        if self.compilation_settings.sparse_weights:
            builder_config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)

        if self.compilation_settings.disable_tf32:
            builder_config.clear_flag(trt.BuilderFlag.TF32)

        if self.compilation_settings.immutable_weights:
            # non-refittable engine
            if self.compilation_settings.strip_engine_weights:
                _LOGGER.warning("strip_engine_weights will be ignored.")
            if self.compilation_settings.refit_identical_engine_weights:
                _LOGGER.warning("refit_identical_engine_weights will be ignored.")
        else:
            # refittable engine
            if self.compilation_settings.refit_identical_engine_weights:
                builder_config.set_flag(trt.BuilderFlag.REFIT_IDENTICAL)
            else:
                builder_config.set_flag(trt.BuilderFlag.REFIT)

            if self.compilation_settings.strip_engine_weights:
                builder_config.set_flag(trt.BuilderFlag.STRIP_PLAN)

        if strict_type_constraints:
            builder_config.set_flag(trt.BuilderFlag.STRICT_TYPES)

        if self.optimization_profiles is not None:
            if len(self.optimization_profiles) > 0:
                for optimization_profile in self.optimization_profiles:
                    builder_config.add_optimization_profile(optimization_profile)

        if tactic_sources is not None:
            builder_config.set_tactic_sources(tactic_sources=tactic_sources)

        if self.compilation_settings.enable_cross_compile_for_windows:
            builder_config.runtime_platform = trt.RuntimePlatform.WINDOWS_AMD64
            _LOGGER.info(
                "Setting runtime_platform as trt.RuntimePlatform.WINDOWS_AMD64"
            )

        if self.compilation_settings.enable_weight_streaming:
            builder_config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)

        if self.ctx.requires_aliased_plugin_io:
            aliased_io_feature = getattr(
                trt.PreviewFeature, "ALIASED_PLUGIN_IO_10_03", None
            )
            if aliased_io_feature is None:
                raise RuntimeError(
                    "An in-place QDP plugin declared aliased I/O, but this TensorRT"
                    " version does not expose PreviewFeature.ALIASED_PLUGIN_IO_10_03."
                    " TensorRT 10.3+ is required for aliased plugin I/O."
                )
            builder_config.set_preview_feature(aliased_io_feature, True)
            _LOGGER.info("Enabling preview feature ALIASED_PLUGIN_IO_10_03")

        if is_tensorrt_version_supported("10.8"):
            TilingOptimizationLevel = {
                "none": trt.TilingOptimizationLevel.NONE,
                "fast": trt.TilingOptimizationLevel.FAST,
                "moderate": trt.TilingOptimizationLevel.MODERATE,
                "full": trt.TilingOptimizationLevel.FULL,
            }
            assert (
                self.compilation_settings.tiling_optimization_level
                in TilingOptimizationLevel
            ), f"Invalid tiling optimization level: {self.compilation_settings.tiling_optimization_level}. We currently support {TilingOptimizationLevel.keys()}."
            builder_config.tiling_optimization_level = TilingOptimizationLevel[
                self.compilation_settings.tiling_optimization_level
            ]

            if self.compilation_settings.l2_limit_for_tiling != -1:
                builder_config.l2_limit_for_tiling = (
                    self.compilation_settings.l2_limit_for_tiling
                )

        if ENABLED_FEATURES.tensorrt_rtx:
            set_rtx_compute_capabilities(
                builder_config, self.compilation_settings.target_compute_capabilities
            )

        build_route = self.compilation_settings.build_route
        if build_route:
            if not hasattr(builder_config, "build_route"):
                raise RuntimeError(
                    f"build_route={build_route} was requested, but this TensorRT "
                    "build does not expose IBuilderConfig.build_route "
                    "(Global Performance Tuning unavailable). This feature is available "
                    "since TensorRT 11.1 and is currently not available in TensorRT-RTX or Windows."
                )
            all_routes = getattr(builder_config, "all_build_routes", None)
            if not all_routes or not all_routes.strip():
                raise RuntimeError(
                    f"build_route={build_route} was requested, but "
                    "IBuilderConfig.all_build_routes is empty "
                    "(Global Performance Tuning disabled on this platform/build). "
                    "This feature is available since TensorRT 11.1 and is currently "
                    "not available in TensorRT-RTX or Windows."
                )
            _LOGGER.info(f"Using TensorRT build route: {build_route}")
            builder_config.build_route = build_route

        return builder_config

    def _create_timing_cache(
        self,
        builder_config: trt.IBuilderConfig,
        timing_cache_path: str = "",
    ) -> None:
        """
        Create a timing cache to enable faster build time for TRT engines.
        A file that cannot be read is ignored with a warning.
        Skipped for TensorRT-RTX since it does not use autotuning.
        """
        if ENABLED_FEATURES.tensorrt_rtx:
            _LOGGER.info(
                "Skipping timing cache creation for TensorRT-RTX (no autotuning)"
            )
            return

        buffer = b""
        if os.path.isfile(timing_cache_path):
            # Load from existing cache
            try:
                with open(timing_cache_path, mode="rb") as timing_cache_file:
                    buffer = timing_cache_file.read()
            except OSError as e:
                _LOGGER.warning(
                    f"Could not read the timing cache {timing_cache_path} ({e}); building without it."
                )
        cache = builder_config.create_timing_cache(buffer)
        builder_config.set_timing_cache(cache, False)

    def _save_timing_cache(
        self,
        builder_config: trt.IBuilderConfig,
        timing_cache_path: str,
    ) -> None:
        """
        This is called after a TensorRT engine is built. Save the timing cache.
        The cache is optional, so failing to write it only logs a warning.
        Skipped for TensorRT-RTX since it does not use autotuning.
        """
        if ENABLED_FEATURES.tensorrt_rtx:
            return

        timing_cache = builder_config.get_timing_cache()
        # Follow a symlink, so that the rename replaces its target and not the link.
        target = os.path.realpath(timing_cache_path)
        temporary = f"{target}.{uuid.uuid4().hex}.tmp"
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # Write and rename, so another process never reads a partly written cache.
            with open(temporary, "xb") as timing_cache_file:
                timing_cache_file.write(memoryview(timing_cache.serialize()))
            os.replace(temporary, target)
        except OSError as e:
            _LOGGER.warning(
                f"Could not save the timing cache to {timing_cache_path} ({e}); later builds will not reuse its timings."
            )
        finally:
            # Only still there if the save failed or was interrupted.
            with contextlib.suppress(OSError):
                os.remove(temporary)

    def _construct_trt_network_def(self) -> None:
        """
        Run the interpreter on each node to get TRT INetwork
        """
        TRT_INTERPRETER_CALL_PRE_OBSERVER.observe(self.module)

        self.input_specs_iter = 0
        run_module_start_time = datetime.now()
        super().run()
        _LOGGER.info(
            f"TRT INetwork construction elapsed time: {datetime.now() - run_module_start_time}"
        )

    def run(
        self,
        strict_type_constraints: bool = False,
        tactic_sources: Optional[int] = None,
    ) -> TRTInterpreterResult:
        """
        Build TensorRT engine with some configs.
        Args:
            strict_type_constraints: Usually we should set it to False unless we want to control the precision of certain layer for numeric reasons.
            tactic_sources: set up tactic sources for certain layer
        Return:
            TRTInterpreterResult
        """
        self._construct_trt_network_def()
        _LOGGER.debug(
            f"CPU memory usage after network construction: {get_cpu_memory_usage()} MB"
        )

        # Report graph-to-network conversion separately from TensorRT engine build.
        # Import lazily to keep conversion usable without activating report collection.
        from torch_tensorrt.dynamo._reporting import (
            current_collector,
            stage_end,
            stage_start,
        )
        from torch_tensorrt.reporting import Stage

        if current_collector() is not None:
            stage_end(Stage.CONVERSION)
            stage_start(Stage.BUILD)

        if self.compilation_settings.offload_module_to_cpu:
            deallocate_module(self.module)

        build_engine_start_time = datetime.now()
        _LOGGER.info("Not found cached TRT engines. Start building engine.")

        builder_config = self._populate_trt_builder_config(
            strict_type_constraints, tactic_sources
        )

        self._create_timing_cache(
            builder_config, self.compilation_settings.timing_cache_path
        )

        with TRT_LOGGER.capture_errors() as build_errors:
            if (
                ENABLED_FEATURES.tensorrt_rtx
                or self.compilation_settings.version_compatible
            ):
                # TODO: When TRT-RTX matures, change it to build_engine_with_config
                serialized_engine = self.builder.build_serialized_network(
                    self.ctx.net, builder_config
                )
                cuda_engine = (
                    None
                    if serialized_engine is None
                    else trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(
                        serialized_engine
                    )
                )
            else:
                cuda_engine = self.builder.build_engine_with_config(
                    self.ctx.net, builder_config
                )
        if cuda_engine is None:
            raise RuntimeError(
                "TensorRT could not build the engine"
                + (": " + " | ".join(build_errors) if build_errors else ".")
            )

        _LOGGER.debug(
            f"CPU memory usage after engine building: {get_cpu_memory_usage()} MB"
        )

        _LOGGER.info(
            f"Build TRT engine elapsed time: {datetime.now() - build_engine_start_time}"
        )
        self.ctx.clear_cpu_weights_reference_holder()

        self._save_timing_cache(
            builder_config, self.compilation_settings.timing_cache_path
        )

        # Reconcile against the engine: TRT exposes aliasing via
        # get_aliased_input_tensor on ICudaEngine. The engine API is the
        # source of truth for KV-cache-style aliasing; our build-time records
        # are a fast cache. User-declared aliasing (kind="user") is preserved
        # as-is since TRT doesn't know about it. TRT returns None / empty
        # string for non-aliased outputs; any raised exception is a real
        # error in the engine and propagates.
        engine_aliased_io: Dict[str, Tuple[str, str]] = dict(self._aliased_io)
        for out_name in self._output_names:
            aliased_in = cuda_engine.get_aliased_input_tensor(out_name)
            if aliased_in:
                # Engine-reported aliasing is always KV-cache-update origin
                # (the only TRT-enforced aliasing API in 10.x).
                engine_aliased_io[out_name] = (aliased_in, "kv_cache_update")

        return TRTInterpreterResult(
            cuda_engine,
            self._input_names,
            self._output_names,
            self.ctx.requires_output_allocator,
            self.ctx.requires_native_multidevice,
            engine_aliased_io,
            self._num_user_outputs,
            sorted(self.ctx.pytorch_plugin_ops),
        )

    def run_node(self, n: torch.fx.Node) -> torch.fx.Node:
        self._cur_node_name = get_node_name(n)
        self._cur_node = n

        if _LOGGER.isEnabledFor(logging.DEBUG):
            _LOGGER.debug(
                f"Converting node {self._cur_node_name} (kind: {n.target}, args: {TRTInterpreter._args_str(n.args)})"
            )

        trt_node: torch.fx.Node = super().run_node(n)

        if n.op == "get_attr" and isinstance(trt_node, torch.Tensor):
            self.const_mapping[str(n)] = (tuple(trt_node.shape), str(trt_node.dtype))

        _LOGGER.info(
            f"Converted node {self._cur_node_name} [{n.target}] ({get_node_io(n, self.const_mapping)})"
        )

        if isinstance(trt_node, trt.ITensor):
            self._itensor_to_tensor_meta[trt_node] = n.meta.get("tensor_meta")
            if isinstance(n.meta.get("val"), (float, torch.SymFloat)):
                self.ctx.python_floats.add(trt_node)
            elif isinstance(n.meta.get("val"), (int, torch.SymInt)):
                self.ctx.python_ints.add(trt_node)

        return trt_node

    def _per_profile_shapes(
        self, current_input: Input
    ) -> List[Tuple[Sequence[int], Sequence[int], Sequence[int]]]:
        """Return ``(min, opt, max)`` shapes for each optimization profile index.

        - If multiple profiles are active and the input declares ``profiles``,
          each entry uses the input's range at that profile index.
        - If multiple profiles are active but the input has none (static-like
          input reused across regimes), every entry repeats the union range.
        - If no profiles are active, there is a single entry (the union range) —
          the historical single-profile behavior.
        """
        assert isinstance(current_input.shape, dict)
        union = (
            current_input.shape["min_shape"],
            current_input.shape["opt_shape"],
            current_input.shape["max_shape"],
        )
        if not self.optimization_profile_count:
            return [union]

        result: List[Tuple[Sequence[int], Sequence[int], Sequence[int]]] = []
        for i in range(self.optimization_profile_count):
            if current_input.profiles and i < len(current_input.profiles):
                prof = current_input.profiles[i]
                result.append((prof["min_shape"], prof["opt_shape"], prof["max_shape"]))
            else:
                result.append(union)
        return result

    def placeholder(self, target: str, args: Any, kwargs: Any) -> trt.ITensor:
        # Determine the binding name.  Default policy is the FX target name;
        # the engine-converter API may override via input_binding_names,
        # already validated by the caller to have one entry per placeholder
        # in FX flattening order.
        idx = self.input_specs_iter
        if self._user_input_binding_names is not None:
            binding_name = self._user_input_binding_names[idx]
        else:
            binding_name = target

        self._input_names.append(binding_name)
        current_input = self.input_specs[idx]
        self.input_specs_iter += 1
        # Set optimization profile for dynamic input shape
        shape = None
        if current_input.shape_mode == Input._ShapeMode.DYNAMIC:
            assert isinstance(current_input.shape, dict)
            shape = []
            assert self.optimization_profiles is not None

            # Build the per-profile (min, opt, max) shapes for this input. Each
            # TRT optimization profile index gets the input's corresponding
            # profile range; inputs without profiles (e.g. static tensors reused
            # across regimes) repeat their single union range in every profile.
            per_profile_shapes = self._per_profile_shapes(current_input)

            for profile_idx, opt_profile in enumerate(self.optimization_profiles):
                min_shape, opt_shape, max_shape = per_profile_shapes[profile_idx]
                assert len(min_shape) == len(opt_shape) == len(max_shape)
                if current_input.is_shape_tensor:
                    # For shape_tensors, min/opt/max_shapes correspond to actual
                    # values of the shapes provided during runtime.
                    opt_profile.set_shape_input(
                        binding_name, min_shape, opt_shape, max_shape
                    )
                else:
                    opt_profile.set_shape(binding_name, min_shape, opt_shape, max_shape)

            # The INetwork input shape uses the union envelope to mark which
            # dims are dynamic (-1). A dim is static only if it is identical
            # across every profile's min/opt/max.
            union_min = current_input.shape["min_shape"]
            union_opt = current_input.shape["opt_shape"]
            union_max = current_input.shape["max_shape"]
            if current_input.is_shape_tensor:
                shape.append(len(union_opt))
            else:
                for i in range(len(union_min)):
                    dim_is_static = all(
                        per_profile_shapes[p][0][i]
                        == per_profile_shapes[p][1][i]
                        == per_profile_shapes[p][2][i]
                        == per_profile_shapes[0][0][i]
                        for p in range(len(per_profile_shapes))
                    )
                    if dim_is_static:
                        shape.append(union_min[i])
                    else:
                        # -1 to represent the dynamic dimension
                        shape.append(DYNAMIC_DIM)
        elif (
            not current_input.is_shape_tensor
            and current_input.shape_mode == Input._ShapeMode.STATIC
        ):
            assert isinstance(current_input.shape, tuple)
            shape = list(current_input.shape)
        else:
            raise RuntimeError(
                f"Unable to access shape spec for input: {target} (got: {current_input})"
            )

        trt_input_dtype = current_input.dtype.to(trt.DataType, use_default=True)
        _LOGGER.debug(
            f"Adding input to in-progress INetwork: {binding_name} "
            f"[shape={shape}, dtype={trt_input_dtype}]"
        )

        return self.ctx.net.add_input(
            name=binding_name,
            shape=tuple(shape),
            dtype=trt_input_dtype,
        )

    def call_module(
        self, target: str, args: Any, kwargs: Any
    ) -> Any:  # Probably should be Tuple[trt.ITensor]? Case for Any?
        assert isinstance(target, str)
        submod = self.fetch_attr(target)
        submod_type = getattr(submod, "_base_class_origin", type(submod))
        converter_packet = CONVERTERS.get(self._cur_node)

        if converter_packet is None:
            raise UnsupportedOperatorException(
                f"Conversion of module of type {submod_type} not currently supported!"
            )

        converter, calling_convention, _ = converter_packet

        assert self._cur_node_name is not None

        if calling_convention is CallingConvention.LEGACY:
            return converter(self.ctx.net, submod, args, kwargs, self._cur_node_name)
        else:
            return converter(self.ctx, submod, args, kwargs, self._cur_node_name)

    def call_function(self, target: str, args: Any, kwargs: Any) -> Any:
        # TODO: Why is this stateful? We should be able to take in the inputs
        converter_packet = CONVERTERS.get(self._cur_node)
        if converter_packet is None:
            raise UnsupportedOperatorException(
                f"Conversion of function {torch.typename(target)} not currently supported!"
            )
        # The partitioners keep such a node in PyTorch. A single-engine build has no
        # fallback, and the widened int32 values would not wrap as uint8 does. An op that
        # only picks input values gives the same values from a widened input.
        if (
            makes_uint8_tensor(self._cur_node)
            and self._cur_node.target not in _UINT8_VALUE_PICKING_OPS
            and any(
                node_dtype(arg) == torch.uint8
                and isinstance(self.env.get(arg), trt.ITensor)
                and self.env[arg].dtype != trt.uint8
                for arg in self._cur_node.all_input_nodes
            )
        ):
            raise UnsupportedOperatorException(
                f"Conversion of {self._cur_node_name} not supported: it computes a uint8 "
                "result, which TensorRT cannot do inside an engine. Run it in PyTorch."
            )

        converter, calling_convention, converter_info = converter_packet
        if converter_info.get("requires_output_allocator", False):
            self.ctx.requires_output_allocator = True
            _LOGGER.debug(f"{target} requires output allocator")

        if converter_info.get("requires_native_multidevice", False):
            self.ctx.requires_native_multidevice = True
            _LOGGER.debug(f"{target} requires native multi-device support")

        if converter_info.get("requires_aliased_plugin_io", False):
            self.ctx.requires_aliased_plugin_io = True
            _LOGGER.debug(f"{target} requires aliased plugin I/O")

        if converter_info.get("requires_pytorch_plugin", False):
            self.ctx.pytorch_plugin_ops.add(CONVERTERS.qualified_name_or_str(target))
            _LOGGER.debug(f"{target} adds a plugin that runs PyTorch")

        if target in UINT8_DATA_MOVEMENT_OPS:
            names = (f"{self._cur_node_name}_uint8_{i}" for i in itertools.count())
            args = torch.fx.node.map_aggregate(
                args, lambda arg: widen_uint8(self.ctx, arg, next(names))
            )

        if target in UINT8_COMPARISONS or target == torch.ops.aten.where.self:
            assert self._cur_node is not None
            # The condition of where is not a value, so only the two values set the result type.
            first = 1 if target == torch.ops.aten.where.self else 0
            # The graph still shows a widened uint8 tensor as uint8, and a 0-d tensor as 0-d.
            operands = []
            for arg, value in zip(self._cur_node.args[first:], args[first:]):
                if isinstance(arg, torch.fx.Node):
                    meta = arg.meta.get("tensor_meta")
                    if "val" not in arg.meta and isinstance(meta, TensorMetadata):
                        # Shape propagation records a tensor_meta and no val.
                        value = torch.empty(meta.shape, dtype=meta.dtype, device="meta")
                    arg = arg.meta.get("val", value)
                operands.append(arg)
            # A symbolic number, such as a dynamic size, promotes as a Python number does.
            operands = [
                {torch.SymInt: 0, torch.SymFloat: 0.0, torch.SymBool: False}.get(
                    type(operand), operand
                )
                for operand in operands
            ]
            if any(
                getattr(operand, "dtype", None) == torch.uint8 for operand in operands
            ) and all(
                isinstance(operand, (torch.Tensor, int, float, bool))
                for operand in operands
            ):
                to_uint8 = torch.result_type(*operands) == torch.uint8
                names = (f"{self._cur_node_name}_uint8_{i}" for i in itertools.count())
                args = args[:first] + tuple(
                    (
                        wrap_to_uint8(self.ctx, target, value, next(names))
                        if to_uint8
                        and (
                            type(operand) is int
                            or getattr(operand, "dtype", None)
                            not in (None, torch.uint8, torch.bool)
                        )
                        else widen_uint8(self.ctx, value, next(names))
                    )
                    for operand, value in zip(operands, args[first:])
                )

        self.ctx.current_node = self._cur_node
        self.ctx.node_values = self.env
        if calling_convention is CallingConvention.LEGACY:
            return converter(self.ctx.net, target, args, kwargs, self._cur_node_name)
        else:
            return converter(self.ctx, target, args, kwargs, self._cur_node_name)

    def get_attr(self, target: str, args: Any, kwargs: Any) -> Any:
        with _disable_current_modes(), unset_fake_temporarily():
            frozen_attr = self.fetch_attr(target)
            # Cond (and other higher-order ops) store branch graphs as module
            # attributes. Those must be passed through to the converter.
            if isinstance(frozen_attr, torch.nn.Module):
                return frozen_attr
            if isinstance(frozen_attr, torch.nn.Parameter):
                constant_tensor = frozen_attr.data
            else:
                constant_tensor = frozen_attr

            return to_torch(constant_tensor)

    def call_method(self, target: str, args: Any, kwargs: Any) -> Any:
        assert isinstance(target, str)
        converter_packet = CONVERTERS.get(self._cur_node)

        if converter_packet is None:
            raise UnsupportedOperatorException(
                f"Conversion of method {target} not currently supported!"
            )
        converter, calling_convention, _ = converter_packet

        if calling_convention is CallingConvention.LEGACY:
            return converter(self.ctx.net, target, args, kwargs, self._cur_node_name)
        else:
            return converter(self.ctx, target, args, kwargs, self._cur_node_name)

    def _cast_output_dtype(
        self,
        output: trt.ITensor,
        output_dtype: trt.DataType,
        output_name: str,
    ) -> trt.ITensor:
        if output.dtype == output_dtype:
            return output

        layer = self.ctx.net.add_cast(output, output_dtype)
        layer.name = f"Cast output {output_name} from {output.dtype} to {output_dtype}"
        return layer.get_output(0)

    def _scalar_output_positions(self) -> Set[int]:
        """Positions in the FX output node whose value is a scalar, not a tensor.

        These are exactly the positions ``extract_symbolic_shape_expressions``
        records with ``is_scalar``, so the two stay in step.
        """
        if self._cur_node is None:
            return set()

        fx_outputs = self._cur_node.args[0]
        if not isinstance(fx_outputs, (tuple, list)):
            fx_outputs = (fx_outputs,)

        positions = set()
        for i, fx_output in enumerate(fx_outputs):
            val = (
                fx_output.meta.get("val")
                if isinstance(fx_output, torch.fx.Node)
                else fx_output
            )
            if isinstance(val, (torch.SymInt, torch.SymFloat, int, float, bool)):
                positions.add(i)
        return positions

    def _reshape_output_to_scalar(
        self, output: trt.ITensor, output_name: str
    ) -> trt.ITensor:
        if len(output.shape) == 0:
            return output

        if tuple(output.shape) != (1,):
            raise RuntimeError(
                f"Output {output_name} is a scalar in the graph but the network "
                f"produced shape {tuple(output.shape)}; expected rank 0 or a length-1 "
                f"vector. This likely indicates a bug in the converter that produced it."
            )

        layer = self.ctx.net.add_shuffle(output)
        layer.reshape_dims = ()
        layer.name = f"Reshape output {output_name} to a scalar"
        return layer.get_output(0)

    def output(self, target: str, args: Any, kwargs: Any) -> List[Any]:
        assert len(args) == 1
        if isinstance(args[0], tuple):
            outputs = args[0]
        elif isinstance(args[0], list):
            outputs = tuple(args[0])
        else:
            outputs = (args[0],)

        num_declared_outputs = len(outputs)
        self._num_user_outputs = num_declared_outputs

        # Aliased outputs (e.g. IKVCacheUpdateLayer) must be marked as network
        # outputs even if the user's source did not return them. We APPEND
        # them after the user outputs and carry the explicit number of user
        # bindings to the runtime. A user return can itself be aliased.
        user_output_ids = {id(o) for o in outputs if isinstance(o, trt.ITensor)}
        for entry in self.ctx.aliased_outputs:
            aliased_tensor = entry.output_tensor
            if id(aliased_tensor) not in user_output_ids:
                outputs = outputs + (aliased_tensor,)
                user_output_ids.add(id(aliased_tensor))
                # Extend output_dtypes so the dtype-mismatch check passes and
                # no cast is inserted (a cast would break engine-level aliasing).
                if self.output_dtypes is not None:
                    aliased_dtype = dtype._from(aliased_tensor.dtype)
                    self.output_dtypes = list(self.output_dtypes) + [aliased_dtype]
        # Map ITensor identity -> (input_binding_name, kind_str), used after
        # rename below to populate self._aliased_io keyed by final binding name.
        aliased_info_by_id = {
            id(e.output_tensor): (e.input_binding_name, e.kind.value)
            for e in self.ctx.aliased_outputs
        }

        for output_idx in range(len(outputs)):
            output = outputs[output_idx]

            if not isinstance(output, trt.ITensor):
                new_output = get_trt_tensor(self.ctx, output, target)
                outputs = (
                    outputs[:output_idx] + (new_output,) + outputs[output_idx + 1 :]
                )

        if not all(isinstance(output, trt.ITensor) for output in outputs):
            raise RuntimeError("TensorRT requires all outputs to be Tensor!")

        if self.output_dtypes is not None and len(self.output_dtypes) != len(outputs):
            raise RuntimeError(
                f"Specified output dtypes ({len(self.output_dtypes)}) differ from number of outputs ({len(outputs)})"
            )

        scalar_output_positions = self._scalar_output_positions()

        marked_outputs_ids: set[int] = set()
        for i, output in enumerate(outputs):
            # The same tensor can sit at several output positions, for example when a
            # converter returns its input as is. Each repeat gets its own copy below.
            repeated = id(output) in marked_outputs_ids
            marked_outputs_ids.add(id(output))

            # Default policy is "output{i}"; engine-converter API may override
            # via output_binding_names, already validated by the caller to
            # have one entry per output node in FX flattening order.
            if self._user_output_binding_names is not None and i < num_declared_outputs:
                name = self._user_output_binding_names[i]
            elif i >= num_declared_outputs:
                name = f"__torch_tensorrt_mutation_{i}"
            else:
                name = f"output{i}"

            if self.output_dtypes is not None:
                output_dtype = self.output_dtypes[i]
            elif any(
                op_name in output.name.split("_")
                for op_name in (
                    "eq",
                    "gt",
                    "lt",
                    "or",
                    "xor",
                    "and",
                    "not",
                    "ne",
                    "isinf",
                    "isnan",
                    "any",
                )
            ):
                output_dtype = dtype.b
            else:
                output_dtype = dtype.unknown

            # Capture identity before any cast — we use it to find aliasing.
            original_id = id(output)
            # If this output was emitted by an aliased layer (e.g.
            # IKVCacheUpdateLayer), it shares storage with its source input.
            alias_info = None if repeated else aliased_info_by_id.get(original_id)

            # Skip the dtype cast for aliased outputs: a cast inserts a new
            # layer whose output no longer shares storage with the source
            # input, which would break engine-level aliasing. Aliased outputs
            # already carry the correct dtype (they alias the input's buffer),
            # so no cast is needed.
            if alias_info is None and output_dtype is not dtype.unknown:
                output = self._cast_output_dtype(
                    output,
                    output_dtype.to(trt.DataType, use_default=True),
                    name,
                )

            # TensorRT has no scalar type, so a converter emits a graph scalar as
            # a rank-1 tensor of length 1. The engine's shape metadata is read off
            # the FX graph, where the value is rank 0, so reshape the output back
            # to rank 0 or the meta kernel and the engine report different ranks
            # for the same binding. Skipped for aliased outputs for the same
            # reason as the cast above.
            if alias_info is None and i in scalar_output_positions:
                output = self._reshape_output_to_scalar(output, name)

            # TensorRT rejects a network input that is also an output, and a tensor
            # can be marked as an output only once, so mark a copy, unless the cast or
            # reshape above already made a new tensor.
            if output.is_network_input or (repeated and id(output) == original_id):
                layer = self.ctx.net.add_identity(output)
                layer.name = f"Copy {output.name} to output {name}"
                output = layer.get_output(0)

            output.name = name
            outputs = outputs[:i] + (output,) + outputs[i + 1 :]
            self.ctx.net.mark_output(output)

            self._output_names.append(name)

            # Carry the alias to the final binding name so the runtime can bind
            # the output to its source input's storage.
            if alias_info is not None:
                aliased_input, kind_str = alias_info
                self._aliased_io[name] = (aliased_input, kind_str)
                _LOGGER.debug(
                    "Output %s aliased to input %s (kind=%s)",
                    name,
                    aliased_input,
                    kind_str,
                )

            _LOGGER.debug(
                f"Marking output {name} [shape={output.shape}, dtype={output.dtype}]"
            )

        # FX's output pytree describes user returns only. Hidden bindings are
        # network outputs, but must not be fed into graph.process_outputs.
        return list(outputs[:num_declared_outputs])
