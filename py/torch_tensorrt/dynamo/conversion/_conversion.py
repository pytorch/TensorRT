# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch_tensorrt._enums import dtype
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo._engine_cache import EngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings, settings_are_compatible
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    with_new_validator_state,
)
from torch_tensorrt.dynamo.conversion._symbolic_shape_capture import (
    extract_symbolic_shape_expressions,
)
from torch_tensorrt.dynamo.conversion._TRTInterpreter import (
    TRTInterpreter,
    TRTInterpreterResult,
)
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.dynamo.runtime._offloaded_engines import (
    defer_engine_setup_to_load,
    offload_engine,
)
from torch_tensorrt.dynamo.utils import (
    get_cpu_memory_usage,
    get_output_dtypes,
    release_host_and_device_memory,
)
from torch_tensorrt.logging import TRT_LOGGER

import tensorrt as trt  # isort: skip  # imported after torch_tensorrt for RTX alias

logger = logging.getLogger(__name__)


class SerializedInterpreterResult(NamedTuple):
    # The plan as TensorRT returned it (``tensorrt.IHostMemory``) or as bytes. It is as
    # large as the weights, so it is not copied into bytes just to change its type.
    serialized_engine: Any
    input_names: List[str]
    output_names: List[str]
    requires_output_allocator: bool
    symbolic_shape_expressions: Dict[str, List[Dict[str, Any]]]
    requires_native_multidevice: bool
    # Map of engine output binding name -> (input binding name, kind_str). The
    # kind_str distinguishes "kv_cache_update" (TRT-enforced via
    # IKVCacheUpdateLayer; reported by ICudaEngine.get_aliased_input_tensor)
    # from "user" (Torch-TensorRT-declared; runtime must enforce shape match
    # and bind the same device pointer).
    aliased_io: Dict[str, Tuple[str, str]] = {}
    num_user_outputs: Optional[int] = None
    pytorch_plugin_ops: List[str] = []


def infer_module_output_dtypes(
    module: torch.fx.GraphModule,
    truncate_double: bool = False,
) -> List[dtype]:
    """
    This function get the output dtypes from node.meta['val'] which was set during dynamo compile_module step
    and truncates them accordingly.
    """
    outputs = [node for node in module.graph.nodes if node.op == "output"]
    outputs = outputs[0].args
    return list(get_output_dtypes(outputs, truncate_double))


def insert_engine_to_cache(
    hash_val: Optional[str],
    interpreter_result: TRTInterpreterResult,
    engine_cache: EngineCache,
    settings: CompilationSettings,
    inputs: Sequence[Input],
) -> bool:
    if hash_val is None:
        logger.warning("Hash value is not provided, so the engine will not be cached")
        return False

    if not ENABLED_FEATURES.refit:
        logger.warning(
            "Refit feature is not available, so the engine cache will not be used"
        )
        return False

    # Cache the weight-stripped engine regardless of the `strip_engine_weights` setting
    serialization_config = interpreter_result.engine.create_serialization_config()
    # for TensorRT >= 10.14, we save weight-stripped engine in cache
    if hasattr(trt.SerializationFlag, "INCLUDE_REFIT"):
        serialization_config.set_flag(trt.SerializationFlag.EXCLUDE_WEIGHTS)
    serialized_engine_in_cache: bytes = interpreter_result.engine.serialize_with_config(
        serialization_config
    )

    # Insert weight-stripped engine to cache
    engine_cache.save(
        hash_val,
        (
            serialized_engine_in_cache,
            interpreter_result.input_names,
            interpreter_result.output_names,
            inputs,
            settings,
            interpreter_result.requires_output_allocator,
            interpreter_result.requires_native_multidevice,
            interpreter_result.aliased_io,
            interpreter_result.pytorch_plugin_ops,
        ),
    )
    logger.info(f"Engine with hash: {hash_val} was successfully inserted into cache")
    return True


def pull_cached_engine(
    hash_val: Optional[str],
    module: torch.fx.GraphModule,
    engine_cache: EngineCache,
    settings: CompilationSettings,
    inputs: Sequence[Input],
    symbolic_shape_expressions: Dict[str, List[Dict[str, Any]]],
    *,
    release_weights: Optional[Callable[[], int]] = None,
) -> Optional[SerializedInterpreterResult]:
    if hash_val is None:
        logger.warning(
            "Hash value is not provided, so the engine cache will not be used"
        )
        return None

    if not ENABLED_FEATURES.refit:
        logger.warning(
            "Refit feature is not available, so the engine cache will not be used"
        )
        return None

    # query the cached TRT engine
    cached_data = engine_cache.load(hash_val)
    if cached_data is not None:  # hit the cache
        (
            serialized_engine,  # weight-stripped engine
            input_names,
            output_names,
            cached_engine_inputs,
            cached_engine_compilation_settings,
            requires_output_allocator,
            requires_native_multidevice,
            aliased_io,
            pytorch_plugin_ops,
        ) = cached_data

        setting_compatibility, incompatible_settings = settings_are_compatible(
            settings, cached_engine_compilation_settings
        )
        assert (
            setting_compatibility
        ), f"Attempted to refit a cached engine with incompatible settings: {incompatible_settings}, (old_settings: {cached_engine_compilation_settings}, new_settings: {settings})"

        for i, e in enumerate(
            [Input.equivalent_spec(c, i) for c, i in zip(cached_engine_inputs, inputs)]
        ):
            assert (
                e
            ), f"Attempted to refit a cached engine built for a different input size (input: {i}, cached size: {cached_engine_inputs[i]}, new size: {inputs[i]}"

        logger.info(
            f"Found the cached engine with hash {hash_val} that corresponds to this graph. It is directly loaded."
        )

        if settings.strip_engine_weights:
            # The runtime module deserializes this plan later. Check now that this
            # system can load it, so that a bad entry is rebuilt and overwritten.
            runtime = trt.Runtime(TRT_LOGGER)
            if ENABLED_FEATURES.tensorrt_rtx:
                # TensorRT-RTX reads only the header, so the plan is still
                # deserialized only once.
                loads = len(serialized_engine) >= runtime.engine_header_size and (
                    runtime.get_engine_validity(serialized_engine)[0]
                    != trt.EngineValidity.INVALID
                )
            else:
                # Standard TensorRT has no header check, so deserialize the plan.
                loads = runtime.deserialize_cuda_engine(serialized_engine) is not None
            if not loads:
                logger.warning(
                    f"The cached engine with hash {hash_val} cannot be loaded on this system. It will be rebuilt."
                )
                return None

        # refit the cached engine with the new graph module
        if not settings.strip_engine_weights:
            runtime = trt.Runtime(TRT_LOGGER)
            # weight-stripped engine
            engine = runtime.deserialize_cuda_engine(serialized_engine)
            # A corrupt entry, or a plan that this system cannot load. Rebuild, so
            # that insert_engine_to_cache overwrites the entry.
            if engine is None:
                logger.warning(
                    f"The cached engine with hash {hash_val} could not be deserialized by this TensorRT runtime. It will be rebuilt."
                )
                return None

            from torch_tensorrt.dynamo._refit import (
                _refit_single_trt_engine_with_gm,
            )

            # weight-stripped engine --in place--> weight-included engine
            _refit_single_trt_engine_with_gm(
                new_gm=module,
                old_engine=engine,
                input_list=inputs,
                settings=settings,
            )
            # Return the freed memory before the serialize and the engine setup, as a build does: freed device
            # memory stays in PyTorch's cache and freed host memory in the heap.
            if release_weights is not None and release_weights():
                release_host_and_device_memory()

            serialization_config = engine.create_serialization_config()
            serialization_config.clear_flag(trt.SerializationFlag.EXCLUDE_WEIGHTS)
            # for TensorRT >= 10.14, we set INCLUDE_REFIT flag to make the engine refittable
            if hasattr(trt.SerializationFlag, "INCLUDE_REFIT"):
                serialization_config.set_flag(trt.SerializationFlag.INCLUDE_REFIT)
            serialized_engine = engine.serialize_with_config(serialization_config)
            # The serialization config keeps its engine alive, so free both.
            del engine, serialization_config

        serialized_interpreter_result = SerializedInterpreterResult(
            serialized_engine=serialized_engine,
            input_names=input_names,
            output_names=output_names,
            requires_output_allocator=requires_output_allocator,
            requires_native_multidevice=requires_native_multidevice,
            symbolic_shape_expressions=symbolic_shape_expressions,
            aliased_io=aliased_io,
            pytorch_plugin_ops=pytorch_plugin_ops,
            # The cached graph is identical; recover its user-output boundary
            # without changing the cache's on-disk tuple format. The interpreter
            # marks one engine output per output position.
            num_user_outputs=len(
                torch.utils._pytree.tree_leaves(
                    next(
                        node for node in module.graph.nodes if node.op == "output"
                    ).args[0]
                )
            ),
        )
        # Record a cache hit only after compatibility checks, refitting, and
        # result reconstruction have all completed successfully.
        from torch_tensorrt.dynamo._reporting import record_cache_hit

        record_cache_hit()
        return serialized_interpreter_result
    return None


# convert_module and the engine cache key run their validators through here.
@with_new_validator_state  # type: ignore[misc, unused-ignore]
def interpret_module_to_result(
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    settings: CompilationSettings = CompilationSettings(),
    engine_cache: Optional[EngineCache] = None,
    *,
    input_binding_names: Optional[Sequence[str]] = None,
    output_binding_names: Optional[Sequence[str]] = None,
    skip_conversion_validation: bool = False,
    release_weights: Optional[Callable[[], int]] = None,
) -> SerializedInterpreterResult:
    """Interpret an FX module to a TRTInterpreterResult
    Args:
        module: FX GraphModule to interpret
        inputs: It requires a sequence of FLATTENED Inputs representing inputs to the module. It should include both arg_inputs and kwarg_inputs, if applicable.
        settings: Compilation settings
        engine_cache: Engine cache instance
        skip_conversion_validation: If True, skip TRTInterpreter.validate_conversion.
            Set by compile_module when require_full_compilation already proved full converter coverage.
        release_weights: Callback that releases the source weights. Called once the engine holds its weights
            (built, or refit from the engine cache), before it is serialized. Not called by a tuning sweep,
            whose trial engines all read the same weights, nor on a cache hit with ``strip_engine_weights=True``,
            which is not refit. It returns the bytes it released.
    Returns:
        SerializedInterpreterResult
    """
    from torch_tensorrt.dynamo.tuning import (
        gpt_settings_requested,
        require_global_perf_tuning,
        should_run_tuning,
        tune_subgraph,
        validate_tuning_options,
    )

    if gpt_settings_requested(settings) or should_run_tuning(settings):
        require_global_perf_tuning("Requested Global Performance Tuning settings")
        validate_tuning_options(settings)

    if should_run_tuning(settings):
        tuned_result: SerializedInterpreterResult = tune_subgraph(
            module,
            inputs,
            settings,
            engine_cache=engine_cache,
            input_binding_names=input_binding_names,
            output_binding_names=output_binding_names,
        )
        return tuned_result

    return _interpret_module_to_result_impl(
        module,
        inputs,
        settings,
        engine_cache,
        input_binding_names=input_binding_names,
        output_binding_names=output_binding_names,
        skip_conversion_validation=skip_conversion_validation,
        release_weights=release_weights,
    )


def _interpret_module_to_result_impl(
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    settings: CompilationSettings = CompilationSettings(),
    engine_cache: Optional[EngineCache] = None,
    *,
    input_binding_names: Optional[Sequence[str]] = None,
    output_binding_names: Optional[Sequence[str]] = None,
    skip_conversion_validation: bool = False,
    release_weights: Optional[Callable[[], int]] = None,
) -> SerializedInterpreterResult:
    """Interpret an FX module to a TRTInterpreterResult (single build, no GPT sweep)."""
    from torch_tensorrt.dynamo.lowering.passes.use_fp32_pointwise import (
        use_fp32_pointwise,
    )

    symbolic_shape_expressions = extract_symbolic_shape_expressions(
        module,
        inputs=inputs,
        truncate_double=settings.truncate_double,
    )
    if symbolic_shape_expressions is None:
        raise RuntimeError(
            "Failed to extract symbolic shape expressions from source FX graph partition"
        )

    # engine_cache could be None if:
    # 1) engine_cache is not passed in when calling this function like convert_exported_program_to_serialized_trt_engine etc., or
    # 2) both cache_built_engines and reuse_cached_engines are False

    is_engine_caching_supported = (
        engine_cache is not None
        and ENABLED_FEATURES.refit
        and not settings.immutable_weights
    )
    # calculate the hash only once. It will be used in pulling and inserting the engine.
    hash_val = (
        engine_cache.get_hash(module, inputs, settings)  # type: ignore
        if is_engine_caching_supported
        and (settings.cache_built_engines or settings.reuse_cached_engines)
        else None
    )

    if settings.reuse_cached_engines:
        if engine_cache is None:
            logger.warning(
                "Engine cache is not provided, so the engine will not be reused from cache"
            )
        elif not ENABLED_FEATURES.refit:
            logger.warning(
                "Refit feature is not available, so the engine will not be reused from cache"
            )
        elif settings.immutable_weights:
            logger.warning(
                "The engine weights are immutable, so the engine will not be reused from cache"
            )
        else:
            serialized_interpreter_result = pull_cached_engine(
                hash_val,
                module,
                engine_cache,
                settings,
                inputs,
                symbolic_shape_expressions,
                release_weights=release_weights,
            )
            if serialized_interpreter_result is not None:  # hit the cache
                return serialized_interpreter_result

    # Here, where the network is built, rather than in lowering, so that code left
    # to PyTorch keeps its dtype and every cast the pass adds lands in an engine.
    original_module = module
    module = use_fp32_pointwise(module, settings)

    output_dtypes = infer_module_output_dtypes(
        module, truncate_double=settings.truncate_double
    )

    logger.debug(
        f"Extracted symbolic shape expressions: {len(symbolic_shape_expressions) if symbolic_shape_expressions else 0} outputs"
    )

    interpreter = TRTInterpreter(
        module,
        inputs,
        output_dtypes=output_dtypes,
        compilation_settings=settings,
        engine_cache=engine_cache,
        input_binding_names=input_binding_names,
        output_binding_names=output_binding_names,
        skip_conversion_validation=skip_conversion_validation,
    )

    interpreter_result = interpreter.run()
    # Delete the frozen parameters to release CPU memory. A rewritten copy shares
    # them with the module it came from.
    del interpreter
    for gm in dict.fromkeys((module, original_module)):
        for attr in dir(gm):
            if attr.startswith("_frozen_param"):
                delattr(gm, attr)
    # The built engine has its own copy of the weights, so the source copy can go before serializing.
    if release_weights is not None:
        release_weights()
    release_host_and_device_memory()
    logger.debug(
        f"CPU memory usage after clearing frozen parameters and building memory in conversion: {get_cpu_memory_usage()} MB"
    )

    if settings.cache_built_engines:
        if engine_cache is None:
            logger.warning(
                "Engine cache is not provided, so the engine will not be cached"
            )
        elif not ENABLED_FEATURES.refit:
            logger.warning(
                "Refit feature is not available, so the engine will not be cached"
            )
        elif settings.immutable_weights:
            logger.warning(
                "The engine weights are immutable, so the engine will not be cached"
            )
        else:
            _ = insert_engine_to_cache(
                hash_val, interpreter_result, engine_cache, settings, inputs
            )

    serialized_engine = interpreter_result.engine.serialize()
    logger.debug(
        f"CPU memory usage after serializing engine: {get_cpu_memory_usage()} MB"
    )

    serialized_interpreter_result = SerializedInterpreterResult(
        serialized_engine=serialized_engine,
        input_names=interpreter_result.input_names,
        output_names=interpreter_result.output_names,
        requires_output_allocator=interpreter_result.requires_output_allocator,
        requires_native_multidevice=interpreter_result.requires_native_multidevice,
        symbolic_shape_expressions=symbolic_shape_expressions,
        aliased_io=interpreter_result.aliased_io,
        num_user_outputs=interpreter_result.num_user_outputs,
        pytorch_plugin_ops=interpreter_result.pytorch_plugin_ops,
    )

    return serialized_interpreter_result


def convert_module(
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    settings: CompilationSettings = CompilationSettings(),
    name: str = "",
    engine_cache: Optional[EngineCache] = None,
    skip_conversion_validation: bool = False,
    *,
    release_weights: Optional[Callable[[], int]] = None,
) -> TorchTensorRTModule:
    """Convert an FX module to a TRT module
    Args:
        module: FX GraphModule to convert
        inputs: Sequence of Tensors representing inputs to the module
        settings: Compilation settings
        name: TRT engine name
        engine_cache: Engine cache instance
        skip_conversion_validation: If True, skip TRTInterpreter.validate_conversion.
        release_weights: See ``interpret_module_to_result``
    Returns:
        TorchTensorRTModule
    """
    serialized_interpreter_result = interpret_module_to_result(
        module,
        inputs,
        settings,
        engine_cache=engine_cache,
        skip_conversion_validation=skip_conversion_validation,
        release_weights=release_weights,
    )
    from torch_tensorrt.dynamo._reporting import record_engine_metadata

    record_engine_metadata(name, serialized_interpreter_result)

    if not ENABLED_FEATURES.torch_tensorrt_runtime:
        logger.info(
            "Since Torch-TensorRT runtime is not available, using Python Runtime, some features may not be available"
        )

    if settings.use_distributed_mode_trace:
        # Check if distributed backends are available
        if ENABLED_FEATURES.native_trt_collectives:
            logger.info(
                "Native TRT collectives available (TRT 10.16+) for distributed execution"
            )
        elif ENABLED_FEATURES.trtllm_for_nccl:
            logger.info("TRT-LLM NCCL plugins available for distributed execution")
        else:
            logger.warning(
                "Distributed mode requested but neither native TRT collectives nor TRT-LLM NCCL plugins are available. "
                "Distributed execution may not work correctly. "
                "For native TRT collectives, ensure TensorRT 10.16+ and torch_tensorrt built with NCCL support. "
                "For TRT-LLM fallback, set TRTLLM_PLUGINS_PATH or USE_TRTLLM_PLUGINS=1."
            )

    module = TorchTensorRTModule(
        serialized_engine=(
            None
            if defer_engine_setup_to_load()
            else serialized_interpreter_result.serialized_engine
        ),
        input_binding_names=list(serialized_interpreter_result.input_names),
        output_binding_names=list(serialized_interpreter_result.output_names),
        name=name,
        settings=settings,
        requires_output_allocator=serialized_interpreter_result.requires_output_allocator,
        requires_native_multidevice=serialized_interpreter_result.requires_native_multidevice,
        symbolic_shape_expressions=serialized_interpreter_result.symbolic_shape_expressions,
        aliased_io=serialized_interpreter_result.aliased_io,
        num_user_outputs=serialized_interpreter_result.num_user_outputs,
        pytorch_plugin_ops=serialized_interpreter_result.pytorch_plugin_ops,
    )
    if defer_engine_setup_to_load():
        # Inside compile_and_save: the engine stays in its file until the save.
        module.serialized_engine = offload_engine(
            serialized_interpreter_result.serialized_engine, name
        )
    return module
