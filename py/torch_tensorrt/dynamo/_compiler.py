# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import collections.abc
import copy
import inspect
import logging
import operator
import os
import platform
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple, Union

import sympy
import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo
from torch.fx.node import Target
from torch.utils._sympy.numbers import int_oo
from torch_tensorrt._Device import Device
from torch_tensorrt._enums import EngineCapability, dtype
from torch_tensorrt._features import ENABLED_FEATURES, needs_cross_compile
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo import _defaults, partitioning
from torch_tensorrt.dynamo._DryRunTracker import (
    DryRunTracker,
    PerSubgraphData,
    dryrun_stats_display,
    parse_non_trt_nodes,
)
from torch_tensorrt.dynamo._engine_cache import BaseEngineCache, DiskEngineCache
from torch_tensorrt.dynamo._exporter import replace_execute_engine_no_op_node
from torch_tensorrt.dynamo._lowering_cache import (
    DiskLoweringCache,
    LoweringCacheEntry,
    repropagate_graph_metadata,
)
from torch_tensorrt.dynamo._reporting import (
    build_engine_with_reporting,
    current_collector,
    is_analyzing,
    partition_analysis,
    record_partition_inputs,
    stage_end,
    stage_start,
    tag_source_nodes,
    with_compiler_lock,
)
from torch_tensorrt.dynamo._weight_release import (
    WeightReleaser,
    report_released_weights_on_failure,
    weight_storages,
)
from torch_tensorrt.dynamo.conversion import (
    CompilationSettings,
    UnsupportedOperatorException,
    convert_module,
    interpret_module_to_result,
    repair_double_inputs,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS as CONVERTERS,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    with_new_validator_state,
)
from torch_tensorrt.dynamo.debug._DebuggerConfig import DebuggerConfig
from torch_tensorrt.dynamo.debug._supports_debugger import fn_supports_debugger
from torch_tensorrt.dynamo.lowering import (
    post_lowering,
    pre_export_lowering,
    remove_alias_from_exported_program,
)
from torch_tensorrt.dynamo.lowering._buffer_lifting import (
    aliased_input_bindings,
    assert_no_kv_alias_markers_survived,
    assert_predicted_kv_aliased,
    erase_export_guards,
    hide_copyback_outputs,
    inline_lifted_buffers_into_gm,
    lift_mutated_buffers,
)
from torch_tensorrt.dynamo.lowering._export_with_decomps import (
    maybe_run_decompositions,
)
from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
    reset_folded_constructors,
)
from torch_tensorrt.dynamo.lowering.passes.restore_reshape import restore_reshape
from torch_tensorrt.dynamo.partitioning._resource_partitioner import (
    resource_partition,
)
from torch_tensorrt.dynamo.runtime._offloaded_engines import (
    defer_engine_setup_to_load,
)
from torch_tensorrt.dynamo.tools.weight_mapping import has_mapped_weights
from torch_tensorrt.dynamo.utils import (
    deallocate_module,
    extract_var_range_info,
    get_cpu_memory_usage,
    get_flat_args_with_check,
    get_output_metadata,
    parse_graph_io,
    pin_torch_executed_state,
    prepare_inputs,
    release_host_and_device_memory,
    to_torch_device,
    to_torch_tensorrt_device,
    validate_compiler_options,
    validate_optimization_profiles,
)
from torch_tensorrt.reporting import Stage

logger = logging.getLogger(__name__)


def validate_compiler_kwargs(kwargs: Dict[str, Any], api: Any) -> None:
    """Reject removed, misspelled, or unsupported compiler options."""
    valid_options = {
        name
        for name in inspect.signature(api).parameters
        if name not in {"kwargs", "exported_program"}
    }
    validate_compiler_options(kwargs, valid_options, api.__name__)


@needs_cross_compile
@with_compiler_lock  # type: ignore[misc, unused-ignore]
@with_new_validator_state  # type: ignore[misc, unused-ignore]
def cross_compile_for_windows(
    exported_program: ExportedProgram,
    inputs: Optional[Sequence[Sequence[Any]]] = None,
    *,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[dict[Any, Any]] = None,
    device: Optional[Union[Device, torch.device, str]] = _defaults.DEVICE,
    disable_tf32: bool = _defaults.DISABLE_TF32,
    assume_dynamic_shape_support: bool = _defaults.ASSUME_DYNAMIC_SHAPE_SUPPORT,
    sparse_weights: bool = _defaults.SPARSE_WEIGHTS,
    engine_capability: EngineCapability = _defaults.ENGINE_CAPABILITY,
    num_avg_timing_iters: int = _defaults.NUM_AVG_TIMING_ITERS,
    workspace_size: int = _defaults.WORKSPACE_SIZE,
    dla_sram_size: int = _defaults.DLA_SRAM_SIZE,
    dla_local_dram_size: int = _defaults.DLA_LOCAL_DRAM_SIZE,
    dla_global_dram_size: int = _defaults.DLA_GLOBAL_DRAM_SIZE,
    truncate_double: bool = _defaults.TRUNCATE_DOUBLE,
    use_complex_decomposition: bool = _defaults.USE_COMPLEX_DECOMPOSITION,
    require_full_compilation: bool = _defaults.REQUIRE_FULL_COMPILATION,
    min_block_size: int = _defaults.MIN_BLOCK_SIZE,
    torch_executed_ops: Optional[Collection[Target]] = None,
    torch_executed_modules: Optional[Collection[str]] = None,
    pass_through_build_failures: bool = _defaults.PASS_THROUGH_BUILD_FAILURES,
    max_aux_streams: Optional[int] = _defaults.MAX_AUX_STREAMS,
    version_compatible: bool = _defaults.VERSION_COMPATIBLE,
    optimization_level: Optional[int] = _defaults.OPTIMIZATION_LEVEL,
    use_fast_partitioner: bool = _defaults.USE_FAST_PARTITIONER,
    enable_experimental_decompositions: bool = _defaults.ENABLE_EXPERIMENTAL_DECOMPOSITIONS,
    dryrun: bool = _defaults.DRYRUN,
    hardware_compatible: bool = _defaults.HARDWARE_COMPATIBLE,
    timing_cache_path: str = _defaults.TIMING_CACHE_PATH,
    lazy_engine_init: bool = _defaults.LAZY_ENGINE_INIT,
    cache_built_engines: bool = _defaults.CACHE_BUILT_ENGINES,
    reuse_cached_engines: bool = _defaults.REUSE_CACHED_ENGINES,
    engine_cache_dir: str = _defaults.ENGINE_CACHE_DIR,
    engine_cache_size: int = _defaults.ENGINE_CACHE_SIZE,
    custom_engine_cache: Optional[BaseEngineCache] = _defaults.CUSTOM_ENGINE_CACHE,
    use_fp32_acc: bool = _defaults.USE_FP32_ACC,
    refit_identical_engine_weights: bool = _defaults.REFIT_IDENTICAL_ENGINE_WEIGHTS,
    strip_engine_weights: bool = _defaults.STRIP_ENGINE_WEIGHTS,
    immutable_weights: bool = _defaults.IMMUTABLE_WEIGHTS,
    enable_weight_streaming: bool = _defaults.ENABLE_WEIGHT_STREAMING,
    tiling_optimization_level: str = _defaults.TILING_OPTIMIZATION_LEVEL,
    l2_limit_for_tiling: int = _defaults.L2_LIMIT_FOR_TILING,
    offload_module_to_cpu: bool = _defaults.OFFLOAD_MODULE_TO_CPU,
    use_distributed_mode_trace: bool = _defaults.USE_DISTRIBUTED_MODE_TRACE,
    enable_resource_partitioning: bool = _defaults.ENABLE_RESOURCE_PARTITIONING,
    cpu_memory_budget: Optional[int] = _defaults.CPU_MEMORY_BUDGET,
    max_partition_size: Optional[int] = _defaults.MAX_PARTITION_SIZE,
    dynamically_allocate_resources: bool = _defaults.DYNAMICALLY_ALLOCATE_RESOURCES,
    decompose_attention: bool = _defaults.DECOMPOSE_ATTENTION,
    disabled_constant_fold_exclusions: Collection[
        str
    ] = _defaults.DISABLED_CONSTANT_FOLD_EXCLUSIONS,
    attn_bias_is_causal: Union[bool, str] = _defaults.ATTN_BIAS_IS_CAUSAL,
    fold_shared_kv_attention: bool = _defaults.FOLD_SHARED_KV_ATTENTION,
    store_repeated_constants_once: bool = _defaults.STORE_REPEATED_CONSTANTS_ONCE,
    deduplicate_weights: bool = _defaults.DEDUPLICATE_WEIGHTS,
    fallback_data_dependent_ops: bool = _defaults.FALLBACK_DATA_DEPENDENT_OPS,
    fallback_pytorch_plugin_ops: bool = _defaults.FALLBACK_PYTORCH_PLUGIN_OPS,
    collapse_high_rank_permutes: bool = _defaults.COLLAPSE_HIGH_RANK_PERMUTES,
    convert_antialiased_resize: Optional[bool] = _defaults.CONVERT_ANTIALIASED_RESIZE,
    grouped_mm_dense_max_macs: Optional[int] = _defaults.GROUPED_MM_DENSE_MAX_MACS,
    replace_interleave_stack_with_cat: bool = _defaults.REPLACE_INTERLEAVE_STACK_WITH_CAT,
    use_fp32_pointwise: bool = _defaults.USE_FP32_POINTWISE,
    **kwargs: Any,
) -> torch.fx.GraphModule:
    """Compile an ExportedProgram module using TensorRT in Linux for Inference in Windows

    Takes an exported program and a set of settings to configure the compiler
    and it will convert methods to AOT graphs which call equivalent TensorRT engines

    Arguments:
        exported_program (torch.export.ExportedProgram): Source module, running torch.export on a ``torch.nn.Module``
        inputs (Tuple[Any, ...]): List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type.

                .. code-block:: py

                    inputs=[
                        torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                        torch_tensorrt.Input(
                            min_shape=(1, 224, 224, 3),
                            opt_shape=(1, 512, 512, 3),
                            max_shape=(1, 1024, 1024, 3),
                            dtype=torch.int32
                            format=torch.channel_last
                        ), # Dynamic input shape for input #2
                        torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                    ]

    Keyword Arguments:
        arg_inputs (Tuple[Any, ...]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (dict[Any, ...]): Optional, kwarg inputs to the module forward function.
        device (Union(torch_tensorrt.Device, torch.device, dict)): Target device for TensorRT engines to run on ::

            device=torch_tensorrt.Device("dla:1", allow_gpu_fallback=True)

        disable_tf32 (bool): Force FP32 layers to use traditional as FP32 format vs the default behavior of rounding the inputs to 10-bit mantissas before multiplying, but accumulates the sum using 23-bit mantissas. TF32 rounding can grow in FP32 computations that feed results back into themselves, such as recurrences or triangular solves; set this when such a model fails validation. Eager PyTorch results with ``torch.backends.cuda.matmul.allow_tf32`` do not predict the TF32 kernels TensorRT selects. Default is False (TF32 enabled).
        assume_dynamic_shape_support (bool): Setting this to true enables the converters work for both dynamic and static shapes. Default: False
        sparse_weights (bool): Enable sparsity for convolution and fully connected layers.
        capability (torch_tensorrt.EngineCapability): Restrict kernel selection to safe gpu kernels or safe dla kernels
        num_avg_timing_iters (int): Number of averaging timing iterations used to select kernels
        workspace_size (int): Maximum size of workspace given to TensorRT
        dla_sram_size (int): Fast software managed RAM used by DLA to communicate within a layer.
        dla_local_dram_size (int): Host RAM used by DLA to share intermediate tensor data across operations
        dla_global_dram_size (int): Host RAM used by DLA to store weights and metadata for execution
        truncate_double (bool): Truncate weights provided in double (float64) to float32
        use_complex_decomposition (bool): Use PyTorch's upstream complex decomposition (requires torch>=2.14) instead of the legacy hand-rolled complex rewriter. Falls back to the legacy pass when unavailable.
        require_full_compilation (bool): Require modules to be compiled end to end or return an error as opposed to returning a hybrid graph where operations that cannot be run in TensorRT are run in PyTorch
        min_block_size (int): The minimum number of contiguous TensorRT convertible operations in order to run a set of operations in TensorRT
        torch_executed_ops (Collection[Target]): Set of aten operators that must be run in PyTorch. An error will be thrown if this set is not empty but ``require_full_compilation`` is True. Listed operators are not decomposed first, so each runs whole in PyTorch. Entries must be ``OpOverload`` objects (``torch.ops.aten.relu.default``) or their fully qualified names (``"torch.ops.aten.relu.default"``) naming operators as they appear after lowering. Short names (``"aten.relu.default"``), overload packets (``torch.ops.aten.relu``) and operators removed by decompositions match nothing and are ignored without a warning.
        torch_executed_modules (Collection[str]): Collection of modules that must be run in PyTorch. An error will be thrown if this collection is not empty but ``require_full_compilation`` is True
        pass_through_build_failures (bool): Error out if there are issues during compilation (only applicable to torch.compile workflows)
        max_aux_stream (Optional[int]): Maximum streams in the engine
        version_compatible (bool): Build the TensorRT engines compatible with future versions of TensorRT (Restrict to lean runtime operators to provide version forward compatibility for the engines)
        optimization_level: (Optional[int]): Setting a higher optimization level allows TensorRT to spend longer engine building time searching for more optimization options. The resulting engine may have better performance compared to an engine built with a lower optimization level. The default optimization level is 3. Valid values include integers from 0 to the maximum optimization level, which is currently 5. Setting it to be greater than the maximum level results in identical behavior to the maximum level.
        use_fast_partitioner: (bool): Use the adjacency based partitioning scheme instead of the global partitioner. Adjacency partitioning is faster but may not be optimal. Use the global paritioner (``False``) if looking for best performance
        enable_experimental_decompositions (bool): Use the full set of operator decompositions. These decompositions may not be tested but serve to make the graph easier to convert to TensorRT, potentially increasing the amount of graphs run in TensorRT.
        dryrun (bool): Toggle for "Dryrun" mode, running everything except conversion to TRT and logging outputs
        hardware_compatible (bool): Build the TensorRT engines compatible with GPU architectures other than that of the GPU on which the engine was built (currently works for NVIDIA Ampere and newer)
        timing_cache_path (str): Path to the timing cache if it exists (or) where it will be saved after compilation. Not used for TensorRT-RTX.
        lazy_engine_init (bool): Defer setting up engines until the compilation of all engines is complete. Can allow larger models with multiple graph breaks to compile but can lead to oversubscription of GPU memory at runtime.
        cache_built_engines (bool): Whether to save the compiled TRT engines to storage
        reuse_cached_engines (bool): Whether to load the compiled TRT engines from storage
        engine_cache_dir (Optional[str]): Directory to store the cached TRT engines
        engine_cache_size (Optional[int]): Maximum hard-disk space (bytes) to use for the engine cache, default is 1GB. If the cache exceeds this size, the oldest engines will be removed by default
        custom_engine_cache (Optional[BaseEngineCache]): Engine cache instance to use for saving and loading engines. Users can provide their own engine cache by inheriting from BaseEngineCache. If used, engine_cache_dir and engine_cache_size will be ignored.
        use_fp32_acc (bool): Enable FP32 accumulation for FP16 matmul layers while retaining FP16
            inputs and outputs. When combined with ``decompose_attention=True``, the complete
            decomposed FP16 scaled dot product attention calculation runs in FP32 and only its
            final output is cast back to FP16. This option has no effect on FP32 or BF16 inputs.
        refit_identical_engine_weights (bool): Refit engines with identical weights. This is useful when the same model is compiled multiple times with different inputs and the weights are the same. This will save time by reusing the same engine for different inputs.
        strip_engine_weights (bool): Strip engine weights from the serialized engine. This is useful when the engine is to be deployed in an environment where the weights are not required.
        immutable_weights (bool): Build non-refittable engines. This is useful for some layers that are not refittable. If this argument is set to true, `strip_engine_weights` and `refit_identical_engine_weights` will be ignored.
        enable_weight_streaming (bool): Enable weight streaming.
        tiling_optimization_level (str): The optimization level of tiling strategies. A higher level allows TensorRT to spend more time searching for better tiling strategy. We currently support ["none", "fast", "moderate", "full"].
        l2_limit_for_tiling (int): The target L2 cache usage limit (in bytes) for tiling optimization (default is -1 which means no limit).
        use_distributed_mode_trace (bool):  Using aot_autograd to trace the graph. This is enabled when DTensors or distributed tensors are present in distributed model
        enable_resource_partitioning (bool): Enable resource-aware partitioning. This is useful when the model is large and the CPU memory is limited.
        cpu_memory_budget (Optional[int]): With resource partitioning, the host memory in bytes the compilation may use: each TensorRT engine is sized to a quarter of what the process's resident memory leaves of it. Defaults to the available system memory.
        max_partition_size (Optional[int]): The weight bytes per TensorRT engine the resource partitioner splits to: a finer control than ``cpu_memory_budget``, which it replaces, so the two can't both be set. The size is then not derived from the budget and the process's resident memory, so the same model and size always give the same split. Setting it turns resource partitioning on.
        dynamically_allocate_resources (bool): Dynamically allocate resources during engine execution.
        decompose_attention (bool): Whether to decompose attention layers into smaller operations
            instead of using the attention converters. When combined with ``use_fp32_acc=True``,
            decomposed FP16 attention keeps its intermediate calculation in FP32 and casts only
            the final output back to FP16.
        disabled_constant_fold_exclusions (Collection[str]): IDs of predefined
            Torch-TensorRT rules to disable. Rules are registered by lowering
            implementations and enabled by default; compilation users do not
            need to register them. Disabling a rule makes the nodes that only
            it matches foldable. Supported IDs: ``"attention_mask_arange"``,
            ``"scatter_add_positions"``.
            Default is empty.
        attn_bias_is_causal (Union[bool, str]): Which attn_bias of efficient SDPA to replace with TensorRT's built-in causal mask, which is faster and more accurate. True: a bias proven causal, one that depends on no graph input and holds 0 on and below the diagonal and -inf (or the dtype's lowest value) above, and also a bias that cannot be proven, such as one built from an input, with a dynamic sequence length, or from a module buffer under torch.compile; you assert that it is causal. "proven": only a bias proven causal, for models whose input-built masks may not be causal, such as masks with padding. A bias that is computed and found not causal is always kept. A mask longer than 4096, or one whose check fails, is not proven: True replaces it and "proven" keeps it. False: never replace. A replaced bias is not read again, so refitting the weights it came from does not change the engine. Default is True.
        fold_shared_kv_attention (bool): For attention where all query heads share one key/value head (multi-query attention), compute it against that one head instead of the copies that Hugging Face models make for each query head. TensorRT then runs two plain matrix products instead of its fused attention kernel, which can be faster or slower depending on the GPU, so measure it. In float16 the result can round differently; use_fp32_acc=True reduces that. Only static shapes are rewritten, and scaled_dot_product_attention also needs decompose_attention=True. Both preserved matmuls and the reshape/bmm form produced by AOT tracing under torch.compile are supported for repeat_kv style graphs. In the bmm form, broadcasting a single KV head with enable_gqa=True is not folded. Default is False.
        store_repeated_constants_once (bool): Store repeated constant data once, not once per copy. To do this, keep an expand or repeat of a constant out of constant folding when folding it would store over 1 MiB more. The engine then stores the small input once, and TensorRT makes the copies at run time. This shrinks engines that broadcast a constant over the batch, such as an attention mask or bias built from small tables. The size includes the clones, permutes, unsqueezes, expands, repeats and slices after the broadcast, since they only hand it on. Some broadcasts still fold. One that a matmul or a convolution reads folds, and so does the query, key or value of attention, because they run slower on a broadcast. One that a quantization op reads folds, because a kept int8 broadcast reaches it as int32, which TensorRT does not dequantize. So does one that a PT2E quantize or dequantize reads as its scale or zero point, which TensorRT needs as constants. One also folds when its reader has no other input that stays in the graph after folding (a graph input, for example), as with a cast, a reshape or a multiply by a number, because that reader would then run on every copy. With decompose_attention=True the attention mask usually folds for that reason, since the decomposition often inverts it or adds zeros to it first. A complex broadcast also folds when use_complex_decomposition is on, which is its default with PyTorch 2.14 or newer. A folded constant whose values repeat along a dimension, such as one of these broadcasts, is also stored as one slice along that dimension when that saves over 1 MiB, every reader is elementwise and gives an output of the same shape and strides from the slice, and the other inputs of those readers have static shapes. A refittable engine keeps the whole constant, since refitted weights may not repeat. Under torch.compile, weights and buffers are engine inputs, not constants, so this setting does not change their broadcasts. It can change speed either way, so measure it. Default is False.
        deduplicate_weights (bool): Add a weight that several layers read to the TensorRT network once instead of once per layer, and give the linear layers that share a weight one transposed copy of it. This cuts engine-build host memory for models that reuse weights, such as a denoising loop unrolled into one graph, most of all in float32 builds with disable_tf32=True and in refittable engines. TensorRT may pick other kernels, so results can round differently, and some models need more memory instead, so measure it. Default is False.
        fallback_data_dependent_ops (bool): If True, operators whose converters require a TensorRT output allocator (i.e. data-dependent output shapes, such as nonzero) are added to torch_executed_ops and run in PyTorch instead of being lowered into a TensorRT engine. This is useful when targeting runtimes that cannot consume a TensorRT output allocator. Default is False.
        fallback_pytorch_plugin_ops (bool): If True, operators whose converters insert a TensorRT plugin that runs PyTorch (such as aten.index_put with accumulate=True, which uses Torch-TensorRT's ScatterAdd plugin, or a generated plugin without an AOT kernel) run in PyTorch instead of being lowered into a TensorRT engine. An accumulating aten.index_put with one 1-D index then stays in TensorRT through TensorRT's ScatterElements plugin, which needs no PyTorch. This needs float32, float16, bfloat16, int32 or int64 data. The input and the values it receives (the input's shape with the indexed dimension set to the index length) must stay under 2**31 elements, so every dynamic size needs an upper bound in the exported program, such as torch.export.Dim(max=...), that keeps them there. Otherwise the operator runs in PyTorch. Use it for runtimes without PyTorch, such as the ExecuTorch TensorRT runtime. Default is False.
        collapse_high_rank_permutes (bool): Rewrite chains over more than 8 dimensions, TensorRT's limit, as chains of at most 8 dimensions that give the same values: a reshape, permute, reshape chain as reshapes and permutes, and an unsqueeze, expand, reshape chain as a reshape and an expand on 3 dimensions. Window and patch layouts build such chains, such as neighborhood attention and the patches made by the Qwen2-VL and Qwen3-VL processors in transformers. From 5.8 on, the Qwen2-VL image processor builds the expand chain instead of the permute chain. These patches are in the graph only when the preprocessing is exported with the model. A chain is left in PyTorch when the permuted or repeated tensor does not have a static shape or has a size of 0, or when torch_executed_modules keeps the permute, or an op of an expand chain, in PyTorch. Every chain of one kind is left there when torch_executed_ops lists one of its ops, and every chain when it lists a clone or a reshape. A chain is also left there when anything but a reshape or a clone reads the permuted or repeated tensor, a graph output included, or anything but a reshape reads such a clone. A permute chain also needs the permute to be the only reader of the reshape before it. An expand chain also needs float32, float16, bfloat16, int32, int64, uint8 or bool data, the expand to be the only reader of the unsqueeze, to repeat the tensor only along the new dimension, and each reshape that reads it to have a static shape, and at most 8 dimensions after any permute rewrite. Left in PyTorch, each chain splits the graph, and the partitioner can then hand many large tensors across one engine boundary. Fewer, larger engines can need much more time and memory to build and to run, so measure it. Default is False.
        convert_antialiased_resize (Optional[bool]): Which antialiased resizes (F.interpolate with antialias=True) run in TensorRT instead of PyTorch, so they do not split the graph. None converts float32 bilinear downscales with at most 6 input pixels per output pixel along each axis (up to about 3x), except one that depends on another antialiased resize that converts with no convolution or torch.matmul between them, since TensorRT can fuse the two into one kernel that builds and runs slowly. It also keeps a resize in PyTorch when its output, directly or through pointwise operations, is read by anything other than the graph output, a convolution, another resize of the same kind, a Linear over the channels after permute(0, 2, 3, 1) or a matrix multiply along the height that takes the resize after permute(0, 1, 3, 2) as its left operand, since TensorRT can fuse it into a matrix multiply along the width and round differently. It converts no upscales, nothing on TensorRT-RTX, in hardware-compatible, version-compatible or Windows cross-compiled engines, or with optimization_level, tiling_optimization_level, l2_limit_for_tiling, build_route, tune_build_routes or tune_build_route_file changed from their defaults, and nothing with TensorRT versions other than 11.5 or on GPUs other than those of compute capability 8.6, 8.7 and 9.0 (such as A10G, Jetson Orin and H100), where it logs that once. Its output matched PyTorch's CUDA kernel bit for bit on H100, A10G and Jetson AGX Orin. True converts every bilinear and bicubic resize, float64 ones only with truncate_double=True, and computes in float32. float32 inputs can then differ from PyTorch by a few float32 roundings, enough to change a value that is rounded to an integer afterwards, and float16 and bfloat16 inputs can differ at their own precision, since PyTorch's kernel rounds its weights and its first pass to the input dtype. False keeps them all in PyTorch, as does listing the operator, such as torch.ops.aten._upsample_bilinear2d_aa.default, in torch_executed_ops; use either to get PyTorch's exact output, for example before rounding to uint8. Only static input and output heights and widths and floating-point inputs are converted. Some sizes run slower than in PyTorch, so measure it. Default is None.
        grouped_mm_dense_max_macs (Optional[int]): Leave aten._grouped_mm, the grouped matrix multiply of mixture-of-experts layers, to PyTorch when its TensorRT lowering would do more than this many multiply-adds (groups * rows * K * N). That lowering multiplies every row by every group's weight, while PyTorch computes only each row's own group. None turns the limit off. The limit does not apply to an op with one group or under require_full_compilation=True. torch.compile turns require_full_compilation off, so there only None keeps the op in TensorRT. The lowering handles static shapes only, so it never takes an op with a dynamic row count, whatever this is: the op then runs in PyTorch, or the compile fails where no operator can be left to PyTorch. Keep None where the op cannot run outside TensorRT: an ExecuTorch save without a partitioner that takes aten._grouped_mm (such as the CUDA partitioner) stops with a missing out variant, and where PyTorch has no fast kernel for it (such as float32, or bfloat16 on an A100) it copies the group offsets to the host, so a module that runs it cannot be captured whole by CUDA graphs. Default is None. Above 2**38 the dense lowering was slower than PyTorch in every case measured on H100 and A100.
        replace_interleave_stack_with_cat (bool): Write a stack whose only user is a reshape that merges the new axis into a neighbor axis, as in torch.stack([even, odd], dim=3).flatten(2, 3) for a 2x upsample, as a concatenation of unsqueezed inputs. This can make large, image-sized interleaves faster on GPUs where TensorRT fuses the region around them, but slower where TensorRT runs them as separate layers and adds copies, so measure it. Only programs from torch.export are rewritten, not torch.compile graphs. Default is False.
        use_fp32_pointwise (bool): Compute chains of common 16-bit pointwise ops and reductions inside each TensorRT engine in float32, and round a value to 16 bits only where it leaves such a chain. This can make results closer to a float32 run, but can cost run time and memory; see the CompilationSettings Reference in the user guide. Default is False.
        **kwargs: Any,
    Returns:
        torch.fx.GraphModule: Compiled FX Module, when run it will execute via TensorRT

    """
    if platform.system() != "Linux" or platform.architecture()[0] != "64bit":
        raise RuntimeError(
            f"Cross compile for windows is only supported on x86-64 Linux architecture, current platform: {platform.system()=}, {platform.architecture()[0]=}"
        )

    validate_compiler_kwargs(kwargs, cross_compile_for_windows)

    if refit_identical_engine_weights:
        if immutable_weights:
            raise ValueError(
                "`immutable_weights` must be False when `refit_identical_engine_weights` is True."
            )

    engine_capability = EngineCapability._from(engine_capability)

    if use_fp32_acc:
        logger.debug(
            "FP32 accumulation for FP16 matmul layers is enabled. If "
            "decompose_attention is also enabled, the complete decomposed FP16 "
            "scaled dot product attention calculation runs in FP32 and only its "
            "final output is cast back to FP16. This option has no effect on FP32 "
            "or BF16 inputs."
        )

    # Aliasing inputs to arg_inputs for better understanding
    if arg_inputs is None and kwarg_inputs is None and inputs is None:
        raise AssertionError(
            "'arg_inputs', 'kwarg_inputs' and 'inputs' should not all be None."
        )

    elif arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )

    arg_inputs = inputs if inputs is not None else arg_inputs

    if kwarg_inputs is None:
        kwarg_inputs = {}

    if not isinstance(arg_inputs, collections.abc.Sequence):
        arg_inputs = [arg_inputs]  # type: ignore

    # Prepare torch_trt inputs
    trt_arg_inputs: Sequence[Input] = prepare_inputs(
        arg_inputs, disable_memory_format_check=True
    )
    trt_kwarg_inputs: Optional[dict[Any, Any]] = prepare_inputs(
        kwarg_inputs, disable_memory_format_check=True
    )
    device = to_torch_tensorrt_device(device)

    compilation_options = {
        "device": device,
        "assume_dynamic_shape_support": assume_dynamic_shape_support,
        "workspace_size": workspace_size,
        "min_block_size": min_block_size,
        "torch_executed_ops": (
            torch_executed_ops if torch_executed_ops is not None else set()
        ),
        "torch_executed_modules": (
            torch_executed_modules if torch_executed_modules is not None else set()
        ),
        "pass_through_build_failures": pass_through_build_failures,
        "max_aux_streams": max_aux_streams,
        "version_compatible": version_compatible,
        "optimization_level": optimization_level,
        "truncate_double": truncate_double,
        "use_complex_decomposition": use_complex_decomposition,
        "use_fast_partitioner": use_fast_partitioner,
        "num_avg_timing_iters": num_avg_timing_iters,
        "enable_experimental_decompositions": enable_experimental_decompositions,
        "require_full_compilation": require_full_compilation,
        "disable_tf32": disable_tf32,
        "sparse_weights": sparse_weights,
        "engine_capability": engine_capability,
        "dla_sram_size": dla_sram_size,
        "dla_local_dram_size": dla_local_dram_size,
        "dla_global_dram_size": dla_global_dram_size,
        "dryrun": dryrun,
        "hardware_compatible": hardware_compatible,
        "timing_cache_path": timing_cache_path,
        "lazy_engine_init": lazy_engine_init,
        "cache_built_engines": cache_built_engines,
        "reuse_cached_engines": reuse_cached_engines,
        "refit_identical_engine_weights": refit_identical_engine_weights,
        "strip_engine_weights": strip_engine_weights,
        "immutable_weights": immutable_weights,
        "enable_cross_compile_for_windows": True,
        "enable_weight_streaming": enable_weight_streaming,
        "tiling_optimization_level": tiling_optimization_level,
        "l2_limit_for_tiling": l2_limit_for_tiling,
        "use_distributed_mode_trace": use_distributed_mode_trace,
        "enable_resource_partitioning": enable_resource_partitioning,
        "cpu_memory_budget": cpu_memory_budget,
        "max_partition_size": max_partition_size,
        "dynamically_allocate_resources": dynamically_allocate_resources,
        "decompose_attention": decompose_attention,
        "disabled_constant_fold_exclusions": disabled_constant_fold_exclusions,
        "attn_bias_is_causal": attn_bias_is_causal,
        "fold_shared_kv_attention": fold_shared_kv_attention,
        "store_repeated_constants_once": store_repeated_constants_once,
        "deduplicate_weights": deduplicate_weights,
        "fallback_data_dependent_ops": fallback_data_dependent_ops,
        "fallback_pytorch_plugin_ops": fallback_pytorch_plugin_ops,
        "collapse_high_rank_permutes": collapse_high_rank_permutes,
        "convert_antialiased_resize": convert_antialiased_resize,
        "grouped_mm_dense_max_macs": grouped_mm_dense_max_macs,
        "replace_interleave_stack_with_cat": replace_interleave_stack_with_cat,
        "use_fp32_pointwise": use_fp32_pointwise,
    }

    # disable the following settings is not supported for cross compilation for windows feature
    unsupported_settings = (
        "lazy_engine_init",
        "cache_built_engines",
        "reuse_cached_engines",
    )
    # disable these settings if anything is turned on
    for key, value in compilation_options.items():
        if key in unsupported_settings and value:
            compilation_options[key] = False
            logger.warning(
                f"arg: {key} is not supported for cross compilation for windows feature, hence it is disabled."
            )

    settings = CompilationSettings(**compilation_options)
    logger.info("Compilation Settings: %s\n", settings)
    from torch_tensorrt.dynamo.region_compilation._capture import reject_region_capture

    reject_region_capture(exported_program, "cross-compilation")
    stage_start(Stage.LOWERING)
    exported_program = pre_export_lowering(exported_program, settings)
    exported_program = maybe_run_decompositions(exported_program, settings)
    exported_program = remove_alias_from_exported_program(exported_program)

    gm = exported_program.module()
    logger.debug("Input graph: " + str(gm.graph))

    # Apply lowering on the graph module. Note: constant_fold runs inside post_lowering and requires
    # module parameters to still be on GPU, so we must not deallocate before this call.
    unlowered_gm = gm
    gm = post_lowering(gm, settings)
    stage_end(Stage.LOWERING)
    logger.debug(f"CPU memory usage after post_lowering: {get_cpu_memory_usage()} MB")
    logger.debug("Lowered Input graph: " + str(gm.graph))

    # Move the weights in the state_dict to CPU
    if settings.offload_module_to_cpu:
        # Complex lowering can return a new module without the weights that only
        # constant folding read, so offload the module lowering started from too.
        deallocate_module(unlowered_gm)
        deallocate_module(gm)
        logger.info(
            "The PyTorch model was moved to the CPU to allocate all GPU memory to TensorRT. To retain the model on the GPU, set offload_module_to_cpu=False"
        )
        logger.debug(f"CPU memory usage after CPU offload: {get_cpu_memory_usage()} MB")
    elif not is_analyzing() and not settings.dryrun:
        remaining_memory, total_memory = torch.cuda.mem_get_info()
        if remaining_memory < total_memory // 2:
            logger.warning(
                "Remaining GPU memory may not be enough to compile the TensorRT engine for this model resulting in an OOM error, Consider setting offload_module_to_cpu=True"
            )
    trt_gm = compile_module(
        gm,
        trt_arg_inputs,
        trt_kwarg_inputs,
        settings,
        graph_signature=exported_program.graph_signature,
    )
    return trt_gm


@with_compiler_lock  # type: ignore[misc, unused-ignore]
@with_new_validator_state  # type: ignore[misc, unused-ignore]
def compile(
    exported_program: ExportedProgram,
    inputs: Optional[Sequence[Sequence[Any]]] = None,
    *,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[dict[Any, Any]] = None,
    device: Optional[Union[Device, torch.device, str]] = _defaults.DEVICE,
    disable_tf32: bool = _defaults.DISABLE_TF32,
    assume_dynamic_shape_support: bool = _defaults.ASSUME_DYNAMIC_SHAPE_SUPPORT,
    sparse_weights: bool = _defaults.SPARSE_WEIGHTS,
    engine_capability: EngineCapability = _defaults.ENGINE_CAPABILITY,
    num_avg_timing_iters: int = _defaults.NUM_AVG_TIMING_ITERS,
    workspace_size: int = _defaults.WORKSPACE_SIZE,
    dla_sram_size: int = _defaults.DLA_SRAM_SIZE,
    dla_local_dram_size: int = _defaults.DLA_LOCAL_DRAM_SIZE,
    dla_global_dram_size: int = _defaults.DLA_GLOBAL_DRAM_SIZE,
    truncate_double: bool = _defaults.TRUNCATE_DOUBLE,
    use_complex_decomposition: bool = _defaults.USE_COMPLEX_DECOMPOSITION,
    require_full_compilation: bool = _defaults.REQUIRE_FULL_COMPILATION,
    min_block_size: int = _defaults.MIN_BLOCK_SIZE,
    torch_executed_ops: Optional[Collection[Target]] = None,
    torch_executed_modules: Optional[Collection[str]] = None,
    pass_through_build_failures: bool = _defaults.PASS_THROUGH_BUILD_FAILURES,
    max_aux_streams: Optional[int] = _defaults.MAX_AUX_STREAMS,
    version_compatible: bool = _defaults.VERSION_COMPATIBLE,
    optimization_level: Optional[int] = _defaults.OPTIMIZATION_LEVEL,
    use_fast_partitioner: bool = _defaults.USE_FAST_PARTITIONER,
    enable_experimental_decompositions: bool = _defaults.ENABLE_EXPERIMENTAL_DECOMPOSITIONS,
    dryrun: bool = _defaults.DRYRUN,
    hardware_compatible: bool = _defaults.HARDWARE_COMPATIBLE,
    target_compute_capabilities: Optional[
        List[Tuple[int, int]]
    ] = _defaults.TARGET_COMPUTE_CAPABILITIES,
    timing_cache_path: str = _defaults.TIMING_CACHE_PATH,
    lazy_engine_init: bool = _defaults.LAZY_ENGINE_INIT,
    cache_built_engines: bool = _defaults.CACHE_BUILT_ENGINES,
    reuse_cached_engines: bool = _defaults.REUSE_CACHED_ENGINES,
    engine_cache_dir: str = _defaults.ENGINE_CACHE_DIR,
    engine_cache_size: int = _defaults.ENGINE_CACHE_SIZE,
    custom_engine_cache: Optional[BaseEngineCache] = _defaults.CUSTOM_ENGINE_CACHE,
    cache_lowered_graphs: bool = _defaults.CACHE_LOWERED_GRAPHS,
    reuse_cached_lowered_graphs: bool = _defaults.REUSE_CACHED_LOWERED_GRAPHS,
    lowering_cache_dir: str = _defaults.LOWERING_CACHE_DIR,
    use_fp32_acc: bool = _defaults.USE_FP32_ACC,
    refit_identical_engine_weights: bool = _defaults.REFIT_IDENTICAL_ENGINE_WEIGHTS,
    strip_engine_weights: bool = _defaults.STRIP_ENGINE_WEIGHTS,
    immutable_weights: bool = _defaults.IMMUTABLE_WEIGHTS,
    enable_weight_streaming: bool = _defaults.ENABLE_WEIGHT_STREAMING,
    tiling_optimization_level: str = _defaults.TILING_OPTIMIZATION_LEVEL,
    l2_limit_for_tiling: int = _defaults.L2_LIMIT_FOR_TILING,
    offload_module_to_cpu: bool = _defaults.OFFLOAD_MODULE_TO_CPU,
    use_distributed_mode_trace: bool = _defaults.USE_DISTRIBUTED_MODE_TRACE,
    enable_autocast: bool = _defaults.ENABLE_AUTOCAST,
    autocast_low_precision_type: Optional[
        Union[torch.dtype, dtype]
    ] = _defaults.AUTOCAST_LOW_PRECISION_TYPE,
    autocast_excluded_nodes: Collection[str] = _defaults.AUTOCAST_EXCLUDED_NODES,
    autocast_excluded_node_names: Collection[
        str
    ] = _defaults.AUTOCAST_EXCLUDED_NODE_NAMES,
    autocast_excluded_ops: Collection[Target] = _defaults.AUTOCAST_EXCLUDED_OPS,
    autocast_max_output_threshold: float = _defaults.AUTOCAST_MAX_OUTPUT_THRESHOLD,
    autocast_max_depth_of_reduction: Optional[
        int
    ] = _defaults.AUTOCAST_MAX_DEPTH_OF_REDUCTION,
    autocast_calibration_dataloader: Optional[
        torch.utils.data.DataLoader
    ] = _defaults.AUTOCAST_CALIBRATION_DATALOADER,
    autocast_model_regions: str = _defaults.AUTOCAST_MODEL_REGIONS,
    autocast_model_casts: str = _defaults.AUTOCAST_MODEL_CASTS,
    cpu_memory_budget: Optional[int] = _defaults.CPU_MEMORY_BUDGET,
    max_partition_size: Optional[int] = _defaults.MAX_PARTITION_SIZE,
    enable_resource_partitioning: bool = _defaults.ENABLE_RESOURCE_PARTITIONING,
    dynamically_allocate_resources: bool = _defaults.DYNAMICALLY_ALLOCATE_RESOURCES,
    release_weights_after_build: Optional[bool] = _defaults.RELEASE_WEIGHTS_AFTER_BUILD,
    decompose_attention: bool = _defaults.DECOMPOSE_ATTENTION,
    disabled_constant_fold_exclusions: Collection[
        str
    ] = _defaults.DISABLED_CONSTANT_FOLD_EXCLUSIONS,
    attn_bias_is_causal: Union[bool, str] = _defaults.ATTN_BIAS_IS_CAUSAL,
    fold_shared_kv_attention: bool = _defaults.FOLD_SHARED_KV_ATTENTION,
    store_repeated_constants_once: bool = _defaults.STORE_REPEATED_CONSTANTS_ONCE,
    deduplicate_weights: bool = _defaults.DEDUPLICATE_WEIGHTS,
    fallback_data_dependent_ops: bool = _defaults.FALLBACK_DATA_DEPENDENT_OPS,
    fallback_pytorch_plugin_ops: bool = _defaults.FALLBACK_PYTORCH_PLUGIN_OPS,
    collapse_high_rank_permutes: bool = _defaults.COLLAPSE_HIGH_RANK_PERMUTES,
    convert_antialiased_resize: Optional[bool] = _defaults.CONVERT_ANTIALIASED_RESIZE,
    grouped_mm_kernel: bool = _defaults.GROUPED_MM_KERNEL,
    grouped_mm_dense_max_macs: Optional[int] = _defaults.GROUPED_MM_DENSE_MAX_MACS,
    replace_interleave_stack_with_cat: bool = _defaults.REPLACE_INTERLEAVE_STACK_WITH_CAT,
    use_fp32_pointwise: bool = _defaults.USE_FP32_POINTWISE,
    build_route: Optional[str] = _defaults.BUILD_ROUTE,
    tune_build_routes: Optional[str] = _defaults.TUNE_BUILD_ROUTES,
    tune_build_route_file: Optional[str] = _defaults.TUNE_BUILD_ROUTE_FILE,
    tuning_search: str = _defaults.TUNING_SEARCH,
    tuning_timeout_s: int = _defaults.TUNING_TIMEOUT_S,
    tuning_cache_file: Optional[str] = _defaults.TUNING_CACHE_FILE,
    tuning_continue: bool = _defaults.TUNING_CONTINUE,
    tuning_dry_run: bool = _defaults.TUNING_DRY_RUN,
    accuracy_threshold: Optional[float] = _defaults.ACCURACY_THRESHOLD,
    accuracy_algorithm: str = _defaults.ACCURACY_ALGORITHM,
    accuracy_atol: float = _defaults.ACCURACY_ATOL,
    accuracy_rtol: float = _defaults.ACCURACY_RTOL,
    regions: Optional[collections.abc.Mapping[Any, Any]] = None,
    **kwargs: Any,
) -> torch.fx.GraphModule:
    """Compile an ExportedProgram module for NVIDIA GPUs using TensorRT

    Takes a PyTorch module and a set of settings to configure the compiler
    and will convert methods to JIT Graphs which call equivalent TensorRT engines

    Converts specifically the forward method of a PyTorch module

    Arguments:
        exported_program (torch.export.ExportedProgram): Source module, running torch.export on a ``torch.nn.Module``
        inputs (Optional[Sequence[Sequence[Any]]]): List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type.

                .. code-block:: py

                    inputs=[
                        torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                        torch_tensorrt.Input(
                            min_shape=(1, 224, 224, 3),
                            opt_shape=(1, 512, 512, 3),
                            max_shape=(1, 1024, 1024, 3),
                            dtype=torch.int32
                            format=torch.channel_last
                        ), # Dynamic input shape for input #2
                        torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                    ]

    Keyword Arguments:
        arg_inputs (Optional[Sequence[Sequence[Any]]]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (Optional[dict[Any, Any]]): kwarg inputs to the module forward function.
        device (Union(torch_tensorrt.Device, torch.device, dict)): Target device for TensorRT engines to run on ::

            device=torch_tensorrt.Device("dla:1", allow_gpu_fallback=True)

        disable_tf32 (bool): Force FP32 layers to use traditional as FP32 format vs the default behavior of rounding the inputs to 10-bit mantissas before multiplying, but accumulates the sum using 23-bit mantissas. TF32 rounding can grow in FP32 computations that feed results back into themselves, such as recurrences or triangular solves; set this when such a model fails validation. Eager PyTorch results with ``torch.backends.cuda.matmul.allow_tf32`` do not predict the TF32 kernels TensorRT selects. Default is False (TF32 enabled).
        assume_dynamic_shape_support (bool): Setting this to true enables the converters work for both dynamic and static shapes. Default: False
        sparse_weights (bool): Enable sparsity for convolution and fully connected layers.
        engine_capability (torch_tensorrt.EngineCapability): Restrict kernel selection to safe gpu kernels or safe dla kernels
        num_avg_timing_iters (int): Number of averaging timing iterations used to select kernels
        workspace_size (int): Maximum size of workspace given to TensorRT
        dla_sram_size (int): Fast software managed RAM used by DLA to communicate within a layer.
        dla_local_dram_size (int): Host RAM used by DLA to share intermediate tensor data across operations
        dla_global_dram_size (int): Host RAM used by DLA to store weights and metadata for execution
        truncate_double (bool): Truncate weights provided in double (float64) to float32
        use_complex_decomposition (bool): Use PyTorch's upstream complex decomposition (requires torch>=2.14) instead of the legacy hand-rolled complex rewriter. Falls back to the legacy pass when unavailable.
        require_full_compilation (bool): Require modules to be compiled end to end or return an error as opposed to returning a hybrid graph where operations that cannot be run in TensorRT are run in PyTorch
        min_block_size (int): The minimum number of contiguous TensorRT convertible operations in order to run a set of operations in TensorRT
        torch_executed_ops (Optional[Collection[Target]]): Set of aten operators that must be run in PyTorch. An error will be thrown if this set is not empty but ``require_full_compilation`` is True. Listed operators are not decomposed first, so each runs whole in PyTorch. Entries must be ``OpOverload`` objects (``torch.ops.aten.relu.default``) or their fully qualified names (``"torch.ops.aten.relu.default"``) naming operators as they appear after lowering. Short names (``"aten.relu.default"``), overload packets (``torch.ops.aten.relu``) and operators removed by decompositions match nothing and are ignored without a warning.
        torch_executed_modules (Optional[Collection[str]]): Collection of modules that must be run in PyTorch. An error will be thrown if this collection is not empty but ``require_full_compilation`` is True
        pass_through_build_failures (bool): Error out if there are issues during compilation (only applicable to torch.compile workflows)
        max_aux_streams (Optional[int]): Maximum streams in the engine
        version_compatible (bool): Build the TensorRT engines compatible with future versions of TensorRT (Restrict to lean runtime operators to provide version forward compatibility for the engines)
        optimization_level: (Optional[int]): Setting a higher optimization level allows TensorRT to spend longer engine building time searching for more optimization options. The resulting engine may have better performance compared to an engine built with a lower optimization level. The default optimization level is 3. Valid values include integers from 0 to the maximum optimization level, which is currently 5. Setting it to be greater than the maximum level results in identical behavior to the maximum level.
        use_fast_partitioner: (bool): Use the adjacency based partitioning scheme instead of the global partitioner. Adjacency partitioning is faster but may not be optimal. Use the global paritioner (``False``) if looking for best performance
        enable_experimental_decompositions (bool): Use the full set of operator decompositions. These decompositions may not be tested but serve to make the graph easier to convert to TensorRT, potentially increasing the amount of graphs run in TensorRT.
        dryrun (bool): Toggle for "Dryrun" mode, running everything except conversion to TRT and logging outputs
        hardware_compatible (bool): Build the TensorRT engines compatible with GPU architectures other than that of the GPU on which the engine was built (currently works for NVIDIA Ampere and newer)
        target_compute_capabilities (Optional[List[Tuple[int, int]]]): Compute capabilities to build for, e.g. ``[(7, 5)]`` for Turing. Defaults to ``None``. The compilation then targets the current device, from ``torch.cuda.get_device_capability()``. TensorRT-RTX only. Drives both engine targeting and op partitioning, so ops unsupported on any listed target fall back to PyTorch.
        timing_cache_path (str): Path to the timing cache if it exists (or) where it will be saved after compilation. Not used for TensorRT-RTX.
        lazy_engine_init (bool): Defer setting up engines until the compilation of all engines is complete. Can allow larger models with multiple graph breaks to compile but can lead to oversubscription of GPU memory at runtime.
        cache_built_engines (bool): Whether to save the compiled TRT engines to storage
        reuse_cached_engines (bool): Whether to load the compiled TRT engines from storage
        engine_cache_dir (str): Directory to store the cached TRT engines
        engine_cache_size (int): Maximum hard-disk space (bytes) to use for the engine cache, default is 1GB. If the cache exceeds this size, the oldest engines will be removed by default
        custom_engine_cache (Optional[BaseEngineCache]): Cache instance for engines and, if enabled, lowered graphs. Users can provide their own cache by inheriting from BaseEngineCache. If used, engine_cache_dir, engine_cache_size, and lowering_cache_dir will be ignored. Graph entries are stored under a ``lowering_`` key prefix.
        cache_lowered_graphs (bool): Whether to save lowered graphs for warm compilation
        reuse_cached_lowered_graphs (bool): Whether to reuse lowered graphs before decomposition
        lowering_cache_dir (str): Directory used by the default lowered-graph DiskEngineCache. Ignored if custom_engine_cache is set.
        use_fp32_acc (bool): Enable FP32 accumulation for FP16 matmul layers while retaining FP16
            inputs and outputs. When combined with ``decompose_attention=True``, the complete
            decomposed FP16 scaled dot product attention calculation runs in FP32 and only its
            final output is cast back to FP16. This option has no effect on FP32 or BF16 inputs.
        refit_identical_engine_weights (bool): Refit engines with identical weights. This is useful when the same model is compiled multiple times with different inputs and the weights are the same. This will save time by reusing the same engine for different inputs.
        strip_engine_weights (bool): Strip engine weights from the serialized engine. This is useful when the engine is to be deployed in an environment where the weights are not required.
        immutable_weights (bool): Build non-refittable engines. This is useful for some layers that are not refittable. If this argument is set to true, `strip_engine_weights` and `refit_identical_engine_weights` will be ignored.
        enable_weight_streaming (bool): Enable weight streaming.
        tiling_optimization_level (str): The optimization level of tiling strategies. A higher level allows TensorRT to spend more time searching for better tiling strategy. We currently support ["none", "fast", "moderate", "full"].
        l2_limit_for_tiling (int): The target L2 cache usage limit (in bytes) for tiling optimization (default is -1 which means no limit).
        offload_module_to_cpu (bool): Offload the module to CPU. This is useful when we need to minimize GPU memory usage.
        use_distributed_mode_trace (bool):  Using aot_autograd to trace the graph. This is enabled when DTensors or distributed tensors are present in distributed model
        enable_autocast (bool): Whether to enable autocast.
        autocast_low_precision_type (Optional[Union[torch.dtype, dtype]]): The precision to reduce to. We currently support torch.float16 and torch.bfloat16. Default is None, which means no low precision is used.
        autocast_excluded_nodes (Collection[str]): The set of regex patterns for the paths of the modules, such as "block.norm", whose nodes should remain in FP32. Default is [].
        autocast_excluded_node_names (Collection[str]): The set of regex patterns for the names of the nodes in the exported graph, such as "layer_norm_1", that should remain in FP32. A pattern matches from the start of a name, so "layer_norm_1$" matches layer_norm_1 and not layer_norm_10. Default is [].
        autocast_excluded_ops (Collection[Target]): The set of targets (ATen ops) that should remain in FP32. Default is [].
        autocast_max_output_threshold (float): Maximum absolute value for node outputs, nodes with outputs greater than this value will remain in FP32. Needs autocast_calibration_dataloader. Default is 512.
        autocast_max_depth_of_reduction (Optional[int]): Maximum depth of reduction allowed in low precision. Nodes with higher reduction depths will remain in FP32. This helps prevent excessive accuracy loss in operations particularly sensitive to reduced precision, as higher-depth reductions may amplify computation errors in low precision formats. If not provided, infinity will be used. Needs autocast_calibration_dataloader. Default is None.
        autocast_calibration_dataloader (Optional[torch.utils.data.DataLoader]): The dataloader to use for autocast calibration. Default is None.
        autocast_model_regions (str): What autocast does with the regions the model itself runs under torch.autocast. "keep" builds them with the precisions that PyTorch autocast gives them. "reclassify" removes their autocast, so that the autocast rules, exclusions and calibration of Torch-TensorRT choose the precision of every op in them too. Regions with enabled=False, which a model uses to keep ops in FP32, keep their autocast. "reclassify_all" removes theirs too, so that autocast can also run those ops in low precision, and the autocast exclusions and calibration choose which of them stay in FP32. "reclassify_all" does not tell apart a region that keeps ops in FP32 for correctness, such as rotary embeddings, and calibration may not catch one either, so add the path of the module that runs such a region, as named_modules() gives it, to autocast_excluded_nodes as a full match, such as "^rotary$". That keeps the ops the module runs directly in FP32, but not those of its submodules, so it works best when the region is the whole forward of a module. Without the "$", the pattern also matches its submodules and any other module whose path starts the same way. With "reclassify" or "reclassify_all", regions whose values inlining would change, such as one that writes into a buffer in place, regions inside a torch.no_grad() block when the model is exported with grad mode on, and regions nested in a region that keeps its autocast, keep their autocast. autocast_excluded_node_names also matches the names that ops have in the regions. Default is "keep".
        autocast_model_casts (str): What autocast does with the casts to FP32 that the model itself writes with a dtype, such as x.float() or x.to(torch.float32). "keep" keeps them. An op that autocast runs in the low precision type still casts its inputs to that type, so such a cast between two of those ops becomes a round trip, for example float16 to FP32 and back. "reclassify" removes these round trips from the graph: a cast that autocast runs in the low precision type, and whose users all cast their input to that type too, keeps the dtype of its input. This makes the graph and the TensorRT network smaller, but it is not expected to make the engine faster, since TensorRT already removes most of these round trips. With autocast_model_regions="reclassify" or "reclassify_all" this also covers the casts that inlining adds at the boundary of a region. A reclassified to() cast that changed the dtype when traced keeps copy=True, so it still makes the copy it made then. Other casts still cast to FP32: an excluded cast, one with a user in FP32, one with a user given a dtype such as sum(dtype=torch.float32) or that makes only integer or complex values such as argmax, and one that makes an output of the model. A cast from float16 or bfloat16 to FP32 is exact, so the values match "keep", except where an op writes in place. In an FP32 model, x.float() returns x itself, so a write into it also changes x. "keep" gets that wrong once autocast gives x the low precision type, since the cast then copies, and "reclassify" gets it right when it removes the cast. When it leaves such a cast and an op writes in place into x or a view of it after the cast, x, its views and its in-place ops stay in FP32, so the op that makes x runs in FP32. This does not cover a cast of a piece of split, chunk or unbind, or of the result of an op such as dropout in eval mode or atleast_1d. A write into a cast that copied, read through a view of the cast, can also give other values than "keep", where "reclassify" matches PyTorch. To keep an op in FP32, exclude the op, not the cast. x.to(y) is such a cast too, since export gives it the dtype of y. A type_as is not: autocast chooses its precision as for other ops. Default is "keep".
        enable_resource_partitioning (bool): Enable resource-aware partitioning. This is useful when the model is large and the CPU memory is limited.
        cpu_memory_budget (Optional[int]): With resource partitioning, the host memory in bytes the compilation may use: each TensorRT engine is sized to a quarter of what the process's resident memory leaves of it. Defaults to the available system memory.
        max_partition_size (Optional[int]): The weight bytes per TensorRT engine the resource partitioner splits to: a finer control than ``cpu_memory_budget``, which it replaces, so the two can't both be set. The size is then not derived from the budget and the process's resident memory, so the same model and size always give the same split. Setting it turns resource partitioning on.
        dynamically_allocate_resources (bool): Dynamically allocate resources during engine execution.
        release_weights_after_build (Optional[bool]): Release the memory of each model weight once the last TensorRT engine that reads it is built,
            and of weights no partition reads before the first build, so compilation holds only the weights still to be built. ``None`` (default)
            releases only weights mapped by ``map_weights``: their pages are dropped and read back if used again, so the source module keeps
            working. ``True`` also frees ordinary weights; the source module, and any tensor sharing storage with its weights, must not be used
            afterwards, even if compilation fails. ``False`` releases nothing. Weights read by subgraphs that run in PyTorch are kept. Applies to
            ``torch_tensorrt.dynamo.compile``; ``True`` is turned off, with a warning, under ``torch.compile``. ``MutableTorchTensorRTModule``
            uses ``False``.
        decompose_attention (bool): Whether to decompose attention layers into smaller operations
            instead of using the attention converters. When combined with ``use_fp32_acc=True``,
            decomposed FP16 attention keeps its intermediate calculation in FP32 and casts only
            the final output back to FP16.
        disabled_constant_fold_exclusions (Collection[str]): IDs of predefined
            Torch-TensorRT rules to disable. Rules are registered by lowering
            implementations and enabled by default; compilation users do not
            need to register them. Disabling a rule makes the nodes that only
            it matches foldable. Supported IDs: ``"attention_mask_arange"``,
            ``"scatter_add_positions"``.
            Default is empty.
        attn_bias_is_causal (Union[bool, str]): Which attn_bias of efficient SDPA to replace with TensorRT's built-in causal mask, which is faster and more accurate. True: a bias proven causal, one that depends on no graph input and holds 0 on and below the diagonal and -inf (or the dtype's lowest value) above, and also a bias that cannot be proven, such as one built from an input, with a dynamic sequence length, or from a module buffer under torch.compile; you assert that it is causal. "proven": only a bias proven causal, for models whose input-built masks may not be causal, such as masks with padding. A bias that is computed and found not causal is always kept. A mask longer than 4096, or one whose check fails, is not proven: True replaces it and "proven" keeps it. False: never replace. A replaced bias is not read again, so refitting the weights it came from does not change the engine. Default is True.
        fold_shared_kv_attention (bool): For attention where all query heads share one key/value head (multi-query attention), compute it against that one head instead of the copies that Hugging Face models make for each query head. TensorRT then runs two plain matrix products instead of its fused attention kernel, which can be faster or slower depending on the GPU, so measure it. In float16 the result can round differently; use_fp32_acc=True reduces that. Only static shapes are rewritten, and scaled_dot_product_attention also needs decompose_attention=True. Both preserved matmuls and the reshape/bmm form produced by AOT tracing under torch.compile are supported for repeat_kv style graphs. In the bmm form, broadcasting a single KV head with enable_gqa=True is not folded. Default is False.
        store_repeated_constants_once (bool): Store repeated constant data once, not once per copy. To do this, keep an expand or repeat of a constant out of constant folding when folding it would store over 1 MiB more. The engine then stores the small input once, and TensorRT makes the copies at run time. This shrinks engines that broadcast a constant over the batch, such as an attention mask or bias built from small tables. The size includes the clones, permutes, unsqueezes, expands, repeats and slices after the broadcast, since they only hand it on. Some broadcasts still fold. One that a matmul or a convolution reads folds, and so does the query, key or value of attention, because they run slower on a broadcast. One that a quantization op reads folds, because a kept int8 broadcast reaches it as int32, which TensorRT does not dequantize. So does one that a PT2E quantize or dequantize reads as its scale or zero point, which TensorRT needs as constants. One also folds when its reader has no other input that stays in the graph after folding (a graph input, for example), as with a cast, a reshape or a multiply by a number, because that reader would then run on every copy. With decompose_attention=True the attention mask usually folds for that reason, since the decomposition often inverts it or adds zeros to it first. A complex broadcast also folds when use_complex_decomposition is on, which is its default with PyTorch 2.14 or newer. A folded constant whose values repeat along a dimension, such as one of these broadcasts, is also stored as one slice along that dimension when that saves over 1 MiB, every reader is elementwise and gives an output of the same shape and strides from the slice, and the other inputs of those readers have static shapes. A refittable engine keeps the whole constant, since refitted weights may not repeat. Under torch.compile, weights and buffers are engine inputs, not constants, so this setting does not change their broadcasts. It can change speed either way, so measure it. Default is False.
        deduplicate_weights (bool): Add a weight that several layers read to the TensorRT network once instead of once per layer, and give the linear layers that share a weight one transposed copy of it. This cuts engine-build host memory for models that reuse weights, such as a denoising loop unrolled into one graph, most of all in float32 builds with disable_tf32=True and in refittable engines. TensorRT may pick other kernels, so results can round differently, and some models need more memory instead, so measure it. Default is False.
        fallback_data_dependent_ops (bool): If True, operators whose converters require a TensorRT output allocator (i.e. data-dependent output shapes, such as nonzero) are added to torch_executed_ops and run in PyTorch instead of being lowered into a TensorRT engine. This is useful when targeting runtimes that cannot consume a TensorRT output allocator. Default is False.
        fallback_pytorch_plugin_ops (bool): If True, operators whose converters insert a TensorRT plugin that runs PyTorch (such as aten.index_put with accumulate=True, which uses Torch-TensorRT's ScatterAdd plugin, or a generated plugin without an AOT kernel) run in PyTorch instead of being lowered into a TensorRT engine. An accumulating aten.index_put with one 1-D index then stays in TensorRT through TensorRT's ScatterElements plugin, which needs no PyTorch. This needs float32, float16, bfloat16, int32 or int64 data. The input and the values it receives (the input's shape with the indexed dimension set to the index length) must stay under 2**31 elements, so every dynamic size needs an upper bound in the exported program, such as torch.export.Dim(max=...), that keeps them there. Otherwise the operator runs in PyTorch. Use it for runtimes without PyTorch, such as the ExecuTorch TensorRT runtime. Default is False.
        collapse_high_rank_permutes (bool): Rewrite chains over more than 8 dimensions, TensorRT's limit, as chains of at most 8 dimensions that give the same values: a reshape, permute, reshape chain as reshapes and permutes, and an unsqueeze, expand, reshape chain as a reshape and an expand on 3 dimensions. Window and patch layouts build such chains, such as neighborhood attention and the patches made by the Qwen2-VL and Qwen3-VL processors in transformers. From 5.8 on, the Qwen2-VL image processor builds the expand chain instead of the permute chain. These patches are in the graph only when the preprocessing is exported with the model. A chain is left in PyTorch when the permuted or repeated tensor does not have a static shape or has a size of 0, or when torch_executed_modules keeps the permute, or an op of an expand chain, in PyTorch. Every chain of one kind is left there when torch_executed_ops lists one of its ops, and every chain when it lists a clone or a reshape. A chain is also left there when anything but a reshape or a clone reads the permuted or repeated tensor, a graph output included, or anything but a reshape reads such a clone. A permute chain also needs the permute to be the only reader of the reshape before it. An expand chain also needs float32, float16, bfloat16, int32, int64, uint8 or bool data, the expand to be the only reader of the unsqueeze, to repeat the tensor only along the new dimension, and each reshape that reads it to have a static shape, and at most 8 dimensions after any permute rewrite. Left in PyTorch, each chain splits the graph, and the partitioner can then hand many large tensors across one engine boundary. Fewer, larger engines can need much more time and memory to build and to run, so measure it. Default is False.
        convert_antialiased_resize (Optional[bool]): Which antialiased resizes (F.interpolate with antialias=True) run in TensorRT instead of PyTorch, so they do not split the graph. None converts float32 bilinear downscales with at most 6 input pixels per output pixel along each axis (up to about 3x), except one that depends on another antialiased resize that converts with no convolution or torch.matmul between them, since TensorRT can fuse the two into one kernel that builds and runs slowly. It also keeps a resize in PyTorch when its output, directly or through pointwise operations, is read by anything other than the graph output, a convolution, another resize of the same kind, a Linear over the channels after permute(0, 2, 3, 1) or a matrix multiply along the height that takes the resize after permute(0, 1, 3, 2) as its left operand, since TensorRT can fuse it into a matrix multiply along the width and round differently. It converts no upscales, nothing on TensorRT-RTX, in hardware-compatible, version-compatible or Windows cross-compiled engines, or with optimization_level, tiling_optimization_level, l2_limit_for_tiling, build_route, tune_build_routes or tune_build_route_file changed from their defaults, and nothing with TensorRT versions other than 11.5 or on GPUs other than those of compute capability 8.6, 8.7 and 9.0 (such as A10G, Jetson Orin and H100), where it logs that once. Its output matched PyTorch's CUDA kernel bit for bit on H100, A10G and Jetson AGX Orin. True converts every bilinear and bicubic resize, float64 ones only with truncate_double=True, and computes in float32. float32 inputs can then differ from PyTorch by a few float32 roundings, enough to change a value that is rounded to an integer afterwards, and float16 and bfloat16 inputs can differ at their own precision, since PyTorch's kernel rounds its weights and its first pass to the input dtype. False keeps them all in PyTorch, as does listing the operator, such as torch.ops.aten._upsample_bilinear2d_aa.default, in torch_executed_ops; use either to get PyTorch's exact output, for example before rounding to uint8. Only static input and output heights and widths and floating-point inputs are converted. Some sizes run slower than in PyTorch, so measure it. Default is None.
        grouped_mm_kernel (bool): Run aten._grouped_mm, the grouped matrix multiply of mixture-of-experts layers, in TensorRT with a grouped GEMM kernel that computes only each row's own group. Large layers then skip the dense lowering's extra work, and a dynamic row count stays in TensorRT instead of splitting the graph, so a mixture-of-experts program can build as one engine. The cost: the kernel is a TensorRT plugin compiled with Triton when the engine is built, and its PTX is stored in the engine, so the engine needs a CUDA driver at least as new as the build machine's. It takes ops with bfloat16 or float16 matrices, int32 offsets, no bias, out_dtype unset or equal to the input dtype, static K, N and group count, and K and N that are multiples of 8, on GPUs with compute capability 8.0 or newer, with TensorRT plugins, Triton 3.5 or newer (3.7 or newer at compute capability 11.0, Jetson Thor, whose code the ptxas of older releases cannot build) and cuda-python installed (cuda-python reads the driver's PTX limit). It is not used for hardware-compatible engines or when cross-compiling for Windows. When the GPU, the installed packages or these settings rule it out, a warning says why. Refitting such a program converts it again, so it needs Triton and cuda-python, as the build does. On GPUs with compute capability 9.0 or newer it uses sm_80 instructions, the same code as on A100. On any GPU, A100 included, it can be slower than PyTorch's grouped matrix multiply at large row counts, so measure it. Other ops use the dense lowering and grouped_mm_dense_max_macs. Default is False.
        grouped_mm_dense_max_macs (Optional[int]): Leave aten._grouped_mm, the grouped matrix multiply of mixture-of-experts layers, to PyTorch when its TensorRT lowering would do more than this many multiply-adds (groups * rows * K * N). That lowering multiplies every row by every group's weight, while PyTorch computes only each row's own group. It applies only to ops the grouped GEMM kernel does not take (see grouped_mm_kernel). None turns the limit off. The limit does not apply to an op with one group or under require_full_compilation=True. torch.compile turns require_full_compilation off, so there only None keeps such an op in TensorRT. The dense lowering handles static shapes only, so it never takes such an op with a dynamic row count, whatever this is: the op then runs in PyTorch, or the compile fails where no operator can be left to PyTorch. Keep None where the op cannot run outside TensorRT: an ExecuTorch save without a partitioner that takes aten._grouped_mm (such as the CUDA partitioner) stops with a missing out variant, and where PyTorch has no fast kernel for it (such as float32, or bfloat16 on an A100) it copies the group offsets to the host, so a module that runs it cannot be captured whole by CUDA graphs. Default is None. Above 2**38 the dense lowering was slower than PyTorch in every case measured on H100 and A100.
        replace_interleave_stack_with_cat (bool): Write a stack whose only user is a reshape that merges the new axis into a neighbor axis, as in torch.stack([even, odd], dim=3).flatten(2, 3) for a 2x upsample, as a concatenation of unsqueezed inputs. This can make large, image-sized interleaves faster on GPUs where TensorRT fuses the region around them, but slower where TensorRT runs them as separate layers and adds copies, so measure it. Only programs from torch.export are rewritten, not torch.compile graphs. Default is False.
        use_fp32_pointwise (bool): Compute chains of common 16-bit pointwise ops and reductions inside each TensorRT engine in float32, and round a value to 16 bits only where it leaves such a chain. This can make results closer to a float32 run, but can cost run time and memory; see the CompilationSettings Reference in the user guide. Default is False.
        build_route (Optional[str]): TensorRT Global Performance Tuning build route string (space-separated "-knob=value" tokens). None uses the default route. This feature requires TensorRT with Global Performance Tuning enabled; currently unavailable on TensorRT-RTX / Windows.
        tune_build_routes (Optional[str]): Build-route expression for an autotuning sweep that runs each candidate in a spawned child process (e.g. "-slice_fusion=[on|off] -kgen:codegen:cuda_tile=[0|1|2|3]"). None disables tuning.
        tune_build_route_file (Optional[str]): Path to a file with one route token per line (same as "tune_build_routes"). Mutually exclusive with "tune_build_routes".
        tuning_search (str): Search algorithm: "mixed-fast" (default), "fast", "full", or "mixed". "fast" benchmarks the baseline and varies one knob at a time. "full" runs a full grid search. "mixed" runs "fast", then tries all candidate values of up to ten improving knobs when at least two knobs improved. "mixed-fast" runs "fast", then combines the single best values of up to seven improving knobs, adding at most 120 trials.
        tuning_timeout_s (int): Time budget for the entire tuning process. The current iteration finishes before the loop stops. Use -1 (default) to disable the timeout. Helpful for capping large "full" sweeps.
        tuning_cache_file (Optional[str]): JSONL path for tuning results / resume.
        tuning_continue (bool): Resume an interrupted sweep from "tuning_cache_file". When it is True, "tuning_cache_file" must be provided; "tune_build_routes", "tune_build_route_file", and "tuning_dry_run" must not be provided.
        tuning_dry_run (bool): Enumerate candidate routes without building engines. Requires an explicit tuning_search="fast" or "full" (not supported with "mixed" or the default "mixed-fast").
        accuracy_threshold (Optional[float]): Max allowed accuracy loss between the engine outputs and eager Torch reference outputs; routes with accuracy loss above this threshold are excluded from best-engine selection. "None" skips accuracy checks.
        accuracy_algorithm (str): Loss metric: "l0", "l1", "l2", "lInf", or "cos" (lower is better).
        accuracy_atol (float): Absolute tolerance for "accuracy_algorithm="l0"".
        accuracy_rtol (float): Relative tolerance for "accuracy_algorithm="l0"".
        regions (Optional[Mapping]): Rules that place whole submodules in regions without editing their source, keyed by module path (``"encoder.layers.*.mlp"``; ``*`` matches one name and ``**`` any number) or by module class. Each value is a ``torch_tensorrt.region.ExecuteInTorch``, ``FusedOp`` or ``FusedKernel`` rule. The program's own ``torch_tensorrt.region`` scopes are honored with or without rules. Default is None.
        **kwargs: Any,
    Returns:
        torch.fx.GraphModule: Compiled FX Module, when run it will execute via TensorRT
    """

    validate_compiler_kwargs(kwargs, compile)

    if refit_identical_engine_weights:
        if immutable_weights:
            raise ValueError(
                "`immutable_weights` must be False when `refit_identical_engine_weights` is True."
            )

    engine_capability = EngineCapability._from(engine_capability)

    if autocast_low_precision_type is not None:
        if not isinstance(autocast_low_precision_type, (torch.dtype, dtype)):
            raise ValueError(
                f"autocast_low_precision_type must be a torch.dtype or torch_tensorrt._enums.dtype, got {type(autocast_low_precision_type)}"
            )
        if autocast_low_precision_type not in {
            torch.float16,
            torch.bfloat16,
        } and autocast_low_precision_type not in {dtype.f16, dtype.bf16}:
            raise ValueError(
                f"autocast_low_precision_type must be one of torch.float16, torch.bfloat16, dtype.f16, dtype.bf16, got {autocast_low_precision_type}"
            )

    if (
        use_fp32_pointwise
        and enable_autocast
        and autocast_low_precision_type is not None
    ):
        logger.warning(
            "use_fp32_pointwise and enable_autocast are both set. Most pointwise ops "
            "that autocast moves to 16 bits compute in float32 again, so the two "
            "together add casts for little gain."
        )

    if use_fp32_acc:
        logger.debug(
            "FP32 accumulation for FP16 matmul layers is enabled. If "
            "decompose_attention is also enabled, the complete decomposed FP16 "
            "scaled dot product attention calculation runs in FP32 and only its "
            "final output is cast back to FP16. This option has no effect on FP32 "
            "or BF16 inputs."
        )

    # Aliasing inputs to arg_inputs for better understanding
    if arg_inputs is None and kwarg_inputs is None and inputs is None:
        raise AssertionError(
            "'arg_inputs', 'kwarg_inputs' and 'inputs' should not all be None."
        )

    elif arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )

    arg_inputs = inputs if inputs is not None else arg_inputs

    if kwarg_inputs is None:
        kwarg_inputs = {}

    if not isinstance(arg_inputs, collections.abc.Sequence):
        arg_inputs = [arg_inputs]  # type: ignore

    # Prepare torch_trt inputs
    trt_arg_inputs: Sequence[Input] = prepare_inputs(
        arg_inputs, disable_memory_format_check=True
    )
    trt_kwarg_inputs: Optional[dict[Any, Any]] = prepare_inputs(
        kwarg_inputs, disable_memory_format_check=True
    )
    device = to_torch_tensorrt_device(device)

    engine_cache = None
    if cache_built_engines or reuse_cached_engines:
        engine_cache = (
            custom_engine_cache
            if custom_engine_cache is not None
            else DiskEngineCache(engine_cache_dir, engine_cache_size)
        )

    compilation_options = {
        "device": device,
        "assume_dynamic_shape_support": assume_dynamic_shape_support,
        "workspace_size": workspace_size,
        "min_block_size": min_block_size,
        "torch_executed_ops": (
            torch_executed_ops if torch_executed_ops is not None else set()
        ),
        "torch_executed_modules": (
            torch_executed_modules if torch_executed_modules is not None else set()
        ),
        "pass_through_build_failures": pass_through_build_failures,
        "max_aux_streams": max_aux_streams,
        "version_compatible": version_compatible,
        "optimization_level": optimization_level,
        "truncate_double": truncate_double,
        "use_complex_decomposition": use_complex_decomposition,
        "use_fast_partitioner": use_fast_partitioner,
        "num_avg_timing_iters": num_avg_timing_iters,
        "enable_experimental_decompositions": enable_experimental_decompositions,
        "require_full_compilation": require_full_compilation,
        "disable_tf32": disable_tf32,
        "sparse_weights": sparse_weights,
        "engine_capability": engine_capability,
        "dla_sram_size": dla_sram_size,
        "dla_local_dram_size": dla_local_dram_size,
        "dla_global_dram_size": dla_global_dram_size,
        "dryrun": dryrun,
        "hardware_compatible": hardware_compatible,
        "target_compute_capabilities": target_compute_capabilities,
        "timing_cache_path": timing_cache_path,
        "lazy_engine_init": lazy_engine_init,
        "cache_built_engines": cache_built_engines,
        "reuse_cached_engines": reuse_cached_engines,
        "cache_lowered_graphs": cache_lowered_graphs,
        "reuse_cached_lowered_graphs": reuse_cached_lowered_graphs,
        "use_fp32_acc": use_fp32_acc,
        "refit_identical_engine_weights": refit_identical_engine_weights,
        "strip_engine_weights": strip_engine_weights,
        "immutable_weights": immutable_weights,
        "enable_cross_compile_for_windows": False,
        "enable_weight_streaming": enable_weight_streaming,
        "tiling_optimization_level": tiling_optimization_level,
        "l2_limit_for_tiling": l2_limit_for_tiling,
        "offload_module_to_cpu": offload_module_to_cpu,
        "use_distributed_mode_trace": use_distributed_mode_trace,
        "enable_autocast": enable_autocast,
        "autocast_low_precision_type": autocast_low_precision_type,
        "autocast_excluded_nodes": autocast_excluded_nodes,
        "autocast_excluded_node_names": autocast_excluded_node_names,
        "autocast_excluded_ops": autocast_excluded_ops,
        "autocast_max_output_threshold": autocast_max_output_threshold,
        "autocast_max_depth_of_reduction": autocast_max_depth_of_reduction,
        "autocast_calibration_dataloader": autocast_calibration_dataloader,
        "autocast_model_regions": autocast_model_regions,
        "autocast_model_casts": autocast_model_casts,
        "enable_resource_partitioning": enable_resource_partitioning,
        "cpu_memory_budget": cpu_memory_budget,
        "max_partition_size": max_partition_size,
        "dynamically_allocate_resources": dynamically_allocate_resources,
        "release_weights_after_build": release_weights_after_build,
        "decompose_attention": decompose_attention,
        "disabled_constant_fold_exclusions": disabled_constant_fold_exclusions,
        "attn_bias_is_causal": attn_bias_is_causal,
        "fold_shared_kv_attention": fold_shared_kv_attention,
        "store_repeated_constants_once": store_repeated_constants_once,
        "deduplicate_weights": deduplicate_weights,
        "fallback_data_dependent_ops": fallback_data_dependent_ops,
        "fallback_pytorch_plugin_ops": fallback_pytorch_plugin_ops,
        "collapse_high_rank_permutes": collapse_high_rank_permutes,
        "convert_antialiased_resize": convert_antialiased_resize,
        "grouped_mm_kernel": grouped_mm_kernel,
        "grouped_mm_dense_max_macs": grouped_mm_dense_max_macs,
        "replace_interleave_stack_with_cat": replace_interleave_stack_with_cat,
        "use_fp32_pointwise": use_fp32_pointwise,
        "build_route": build_route,
        "tune_build_routes": tune_build_routes,
        "tune_build_route_file": tune_build_route_file,
        "tuning_search": tuning_search,
        "tuning_timeout_s": tuning_timeout_s,
        "tuning_cache_file": tuning_cache_file,
        "tuning_continue": tuning_continue,
        "tuning_dry_run": tuning_dry_run,
        "accuracy_threshold": accuracy_threshold,
        "accuracy_algorithm": accuracy_algorithm,
        "accuracy_atol": accuracy_atol,
        "accuracy_rtol": accuracy_rtol,
    }
    logger.debug(f"CPU memory usage before lowering: {get_cpu_memory_usage()} MB")
    settings = CompilationSettings(**compilation_options)

    logger.info("Compilation Settings: %s\n", settings)
    from torch_tensorrt.dynamo.region_compilation import (
        check_decomposed_regions,
        configure_region_backends,
        has_region_markers,
        materialize_regions,
        region_hop_records,
        select_exported_regions,
        validate_eval_mode,
        validate_region_mutations,
    )

    if regions or has_region_markers(exported_program.graph_module):
        # Capture rewrites the graph: keep the caller's program as it was traced,
        # so that it can be saved or compiled again, with other rules.
        exported_program = _copy_program_graph(exported_program)
        if regions:
            select_exported_regions(exported_program, regions)
        # Capture renames the values that recorded submodule calls refer to.
        for entry in exported_program.module_call_graph:
            if entry.fqn:
                entry.signature = None
    stage_start(Stage.LOWERING)
    exported_program = pre_export_lowering(exported_program, settings)
    captured = exported_program.graph_module
    validate_eval_mode(captured)

    lowering_cache = None
    lowering_cache_key = None
    lowering_cache_entry = None
    unlowered_gm = None
    if cache_lowered_graphs or reuse_cached_lowered_graphs:
        if not DiskLoweringCache.can_cache(settings):
            logger.warning(
                "Lowering cache bypassed: the initial implementation requires "
                "require_full_compilation=True, use_fast_partitioner=True, dryrun=False, "
                "enable_autocast=False, and use_distributed_mode_trace=False"
            )
        elif region_hop_records(captured):
            # Region bodies and their backend configuration are not in the cache key.
            logger.info("Lowering cache bypassed for a graph with explicit regions")
        elif exported_program.range_constraints:
            # Cached tensor metadata has concrete sizes, not the symbol bounds
            # compile_module uses to validate and narrow dynamic input profiles.
            logger.info("Lowering cache bypassed for a dynamic exported program")
        else:
            store = (
                custom_engine_cache
                if custom_engine_cache is not None
                else DiskEngineCache(lowering_cache_dir, engine_cache_size)
            )
            lowering_cache = DiskLoweringCache(store)
            lowering_cache_key = lowering_cache.get_hash(
                exported_program, trt_arg_inputs, trt_kwarg_inputs, settings
            )
            if reuse_cached_lowered_graphs:
                lowering_cache_entry = lowering_cache.load(lowering_cache_key)

    if lowering_cache_entry is not None:
        gm = lowering_cache_entry.lowered_module
        lifted_buffers = list(lowering_cache_entry.lifted_buffers)
        gm = repropagate_graph_metadata(
            gm, trt_arg_inputs, trt_kwarg_inputs, settings.device
        )
        logger.info(
            "Reusing cached lowered graph; skipping decomposition and post-lowering"
        )
    else:
        exported_program = maybe_run_decompositions(exported_program, settings)
        exported_program = remove_alias_from_exported_program(exported_program)

        check_decomposed_regions(captured, exported_program.graph_module)
        validate_region_mutations(exported_program)
        gm = materialize_regions(
            exported_program.module(),
            captured,
            settings,
            # A generated kernel is validated on the tensors these give its region.
            example_inputs=(arg_inputs, kwarg_inputs),
        )
        logger.debug("Input graph: " + str(gm.graph))

        # Lift mutated buffers from get_attr to placeholders BEFORE post_lowering's
        # constant_fold runs, so the engine sees them as input bindings (a
        # prerequisite for IKVCacheUpdateLayer / aliased I/O to fire on a
        # module-held cache). Returns a fresh GraphModule whose forward signature
        # reflects the new placeholders.
        gm, lifted_buffers = lift_mutated_buffers(gm, settings)

    _copyback_mutation_buffers = gm.meta.get("_copyback_mutation_buffers", [])
    _copyback_bindings = gm.meta.get("_copyback_bindings", [])
    _predicted_kv_bindings = gm.meta.get("_predicted_kv_bindings", [])
    _no_kv_alias_writes = gm.meta.get("_no_kv_alias_writes", [])

    if lifted_buffers:
        # Append each lifted buffer as an engine input AFTER the user inputs.
        # Buffer tensors live on the gm's state; prepare an Input spec for
        # each so engine building knows their shape/dtype/device.
        buffer_tensors = [t for _, _, t in lifted_buffers]
        buffer_inputs = prepare_inputs(buffer_tensors)
        trt_arg_inputs = list(trt_arg_inputs) + list(buffer_inputs)
        logger.info(
            "Lifted %d mutable buffer(s) into engine inputs: %s",
            len(lifted_buffers),
            [b for _, b, _ in lifted_buffers],
        )

    if lowering_cache_entry is None:
        # Constant folding in post_lowering needs the weights before CPU offload.
        unlowered_gm = gm
        gm = post_lowering(gm, settings)
        if cache_lowered_graphs and lowering_cache is not None:
            assert lowering_cache_key is not None
            # The cache does not serialize the metadata that tracks buffer
            # mutations and tells conversion which writes may alias.
            if lifted_buffers or _copyback_mutation_buffers or _no_kv_alias_writes:
                logger.info("Lowering cache bypassed for a graph with buffer mutations")
            else:
                gm = lowering_cache.save(lowering_cache_key, LoweringCacheEntry(gm, ()))
    stage_end(Stage.LOWERING)
    logger.debug(f"CPU memory usage after post_lowering: {get_cpu_memory_usage()} MB")
    logger.debug("Lowered Input graph: " + str(gm.graph))

    # The marker is what keeps a re-routed write out of the engine's aliased_io, and
    # it rides on node.meta through every pass above. Read it back before conversion
    # so a pass that dropped it is named here rather than surfacing as a module that
    # raises on every call.
    assert_no_kv_alias_markers_survived(gm, _no_kv_alias_writes)

    # Move the weights in the state_dict to CPU
    if settings.offload_module_to_cpu:
        # Complex lowering can return a new module without the weights that only
        # constant folding read, so offload the module lowering started from too.
        deallocate_module(
            unlowered_gm if unlowered_gm is not None else exported_program.module()
        )
        deallocate_module(gm)
        logger.info(
            "The PyTorch model was moved to the CPU to allocate all GPU memory to TensorRT. To retain the model on the GPU, set offload_module_to_cpu=False"
        )
        logger.debug(f"CPU memory usage after CPU offload: {get_cpu_memory_usage()} MB")
    elif not is_analyzing() and not settings.dryrun:
        remaining_memory, total_memory = torch.cuda.mem_get_info()
        if remaining_memory < total_memory // 2:
            logger.warning(
                "Remaining GPU memory may not be enough to compile the TensorRT engine for this model resulting in an OOM error, Consider setting offload_module_to_cpu=True"
            )

    trt_gm = compile_module(
        gm,
        trt_arg_inputs,
        trt_kwarg_inputs,
        settings,
        engine_cache,
        graph_signature=exported_program.graph_signature,
    )
    if _copyback_mutation_buffers:
        trt_gm.meta["_copyback_mutation_buffers"] = _copyback_mutation_buffers
    # Ground-truth check on both directions of the classification: every write lift
    # called KV (engine-aliased, so its copy_ was dropped) must appear in a compiled
    # engine's aliased_io or its write-back is silently lost, and no write lift
    # called copy-back may appear there or the trailing output it added is one the
    # runtime truncates while the graph still reads it. Fail loudly for either. A
    # dryrun returns before conversion, so there is no ground truth to check against.
    assert_predicted_kv_aliased(
        aliased_input_bindings(
            getattr(sub, "aliased_io", None) for _name, sub in trt_gm.named_children()
        ),
        _predicted_kv_bindings,
        settings,
        engines_built=not settings.dryrun,
        copyback_bindings=_copyback_bindings,
    )
    if lifted_buffers:
        # Inline buffers into the compiled gm as get_attr nodes + registered
        # buffers. The resulting gm's forward takes only user inputs; buffers
        # are read from module state on each call and threaded into the
        # engine via get_attr nodes in the fx graph. This shape is naturally
        # serializable by torch_tensorrt.save / torch.export (no external
        # Python wrapper that would be lost on a round-trip).
        trt_gm = inline_lifted_buffers_into_gm(trt_gm, lifted_buffers)
    # A copy-back value stays on the output node, where the exporters read it and
    # where dead-code elimination cannot reach it, but nothing between here and the
    # ExecuTorch runtime writes it into the buffer. Returning it would report a
    # mutation the caller cannot act on, so the compiled module keeps the arity of
    # the model it was compiled from.
    hide_copyback_outputs(trt_gm, len(_copyback_mutation_buffers))
    if not settings.dryrun:
        configure_region_backends(trt_gm)
    return trt_gm


def _insert_complex_io_adapters(
    partitioned_module: torch.fx.GraphModule,
    gm: torch.fx.GraphModule,
    settings: CompilationSettings,
) -> None:
    """Insert view_as_real / view_as_complex boundary nodes for complex I/O.

    complex_graph_detection rewrites complex subgraphs to real arithmetic before
    partitioning, but when a model has complex inputs or outputs the outer wrapper
    graph still needs adapters at the TRT block boundary:

      Inputs:  insert view_as_real (+ optional cast for complex128+truncate_double)
               after each placeholder that was unpacked by the rewriter.
      Outputs: insert view_as_complex before the output node for each originally-complex
               output that comes from a TRT block.

    Leverages metadata that was captured when the complex rewriter pass was run
    """
    complex_input_names = gm.meta.get("complex_input_names", [])
    complex_input_dtypes = gm.meta.get("complex_input_dtypes", {})
    complex_output_indices = gm.meta.get("complex_output_indices", [])

    if not complex_input_names and not complex_output_indices:
        return

    graph_modified = False

    # --- Input boundary: view_as_real for complex inputs ---
    # complex_graph_detection renames complex placeholder 'foo' to 'foo_unpacked_complex'
    # with float dtype. The outer graph still has 'foo_unpacked_complex' as a placeholder,
    # but the caller passes the original complex tensor. Insert view_as_real after
    # each such placeholder so the graph unpacks it transparently.
    reshaped_names = {f"{n}_unpacked_complex" for n in complex_input_names}
    for node in list(partitioned_module.graph.nodes):
        if node.op != "placeholder" or node.name not in reshaped_names:
            continue
        with partitioned_module.graph.inserting_after(node):
            real_node = partitioned_module.graph.call_function(
                torch.ops.aten.view_as_real.default, args=(node,)
            )
        # For complex128 with truncate_double, the rewriter produced float32
        # TRT engine inputs but view_as_real gives float64 — add an explicit cast.
        orig_name = node.name[: -len("_unpacked_complex")]
        orig_dtype = complex_input_dtypes.get(orig_name, None)

        if orig_dtype == torch.complex128 and settings.truncate_double:
            logger.info(
                f"Input '{orig_name}' is complex128 with truncate_double=True: unpacked "
                f"float64 components will be cast to float32."
            )
            with partitioned_module.graph.inserting_after(real_node):
                cast_node = partitioned_module.graph.call_function(
                    torch.ops.aten.to.dtype,
                    args=(real_node, torch.float32),
                )
            node.replace_all_uses_with(cast_node)
            cast_node.args = (real_node, torch.float32)
            real_node.args = (node,)
            logger.info(
                f"Inserted view_as_real + cast-to-float32 for complex128 input placeholder '{node.name}' (truncate_double=True)"
            )
        else:
            node.replace_all_uses_with(real_node)
            # fix the self-reference created by replace_all_uses_with
            real_node.args = (node,)
            logger.info(
                f"Inserted view_as_real for complex input placeholder '{node.name}'"
            )
        graph_modified = True

    # --- Output boundary: view_as_complex for complex outputs from TRT blocks ---
    # Also runs when there's no complex output (complex_output_indices empty)
    # but there IS complex input (function didn't early-return above): a
    # single-output graph's output node arg is a bare Node rather than a
    # tuple/list of Nodes, and _PyTreeCodeGen's generated forward() requires
    # the tuple-wrapped form to correctly unflatten the result -- otherwise
    # it hands the bare result tensor itself to tree_unflatten, which reads
    # its first dim as a (wrong) leaf count.
    output_node = list(partitioned_module.graph.nodes)[-1]
    output_arg = output_node.args[0]
    outputs = (
        list(output_arg) if isinstance(output_arg, (list, tuple)) else [output_arg]
    )
    for idx in complex_output_indices:
        if idx >= len(outputs):
            continue
        src = outputs[idx]
        if not isinstance(src, torch.fx.Node):
            continue
        # A block with several outputs returns this one through a getitem
        block = (
            src.args[0]
            if src.op == "call_function" and src.target is operator.getitem
            else src
        )
        if (
            isinstance(block, torch.fx.Node)
            and block.op == "call_module"
            and (
                "_run_on_acc" in str(block.target) or "_run_on_gpu" in str(block.target)
            )
        ):
            with partitioned_module.graph.inserting_before(output_node):
                complex_node = partitioned_module.graph.call_function(
                    torch.ops.aten.view_as_complex.default, args=(src,)
                )
            logger.info(
                f"Inserted view_as_complex for complex output index {idx} "
                f"from TRT block '{block.target}'"
            )
            outputs[idx] = complex_node
            graph_modified = True
    if not isinstance(output_arg, (list, tuple)):
        graph_modified = True
    output_node.args = (tuple(outputs),)

    if graph_modified:
        partitioned_module.graph.lint()
        partitioned_module.recompile()

    # Ensure the final module's own forward() unflattens its result back to
    # the user's original return shape (e.g. a bare tensor instead of a
    # 1-tuple). The exported program's pytree codegen normally survives
    # lowering and partitioning, and it takes the inputs by the user's names:
    # keep it. Rebuild one only if it was lost, from the placeholder names,
    # which then take the inputs by position only.
    in_spec = getattr(gm, "_in_spec", None)
    out_spec = getattr(gm, "_out_spec", None)
    if (
        in_spec is not None
        and out_spec is not None
        and not isinstance(partitioned_module.graph._codegen, _PyTreeCodeGen)
    ):
        orig_args = [
            node.name
            for node in partitioned_module.graph.nodes
            if node.op == "placeholder"
        ]
        partitioned_module.graph._codegen = _PyTreeCodeGen(
            _PyTreeInfo(orig_args, in_spec, out_spec)
        )
        partitioned_module.recompile()


def _flatten_inputs_like_placeholders(
    gm: torch.fx.GraphModule,
    sample_arg_inputs: Sequence[Any],
    sample_kwarg_inputs: Optional[dict[Any, Any]],
    placeholder_names: Sequence[str],
) -> List[Any]:
    """Flatten the user inputs into the order of the graph placeholders."""
    # Use _in_spec.flatten_up_to to preserve export-time kwarg ordering.
    # Without it, match kwargs by placeholder name and take the args in order:
    # the arg/kwarg split can differ from export time (flatten_up_to then
    # raises), and lifted mutated buffers drop _in_spec and come after the
    # kwarg placeholders while their Inputs are appended to the args. Export
    # can rename an argument (X becomes x), so a kwarg named after no
    # placeholder follows the args, by position as before. Next to a lifted
    # buffer that position is wrong, so raise rather than guess.
    in_spec = getattr(gm, "_in_spec", None)
    try:
        if in_spec is None:
            raise AttributeError("_in_spec not found on graph module")
        return list(
            in_spec.flatten_up_to((tuple(sample_arg_inputs), sample_kwarg_inputs))
        )
    except (ValueError, AttributeError):
        kwargs = sample_kwarg_inputs or {}
        unnamed = [k for k in kwargs if k not in placeholder_names]
        lifted = [
            n.name
            for n in gm.graph.nodes
            if n.op == "placeholder" and "_lifted_buffer" in n.meta
        ]
        if unnamed and lifted:
            raise ValueError(
                f"kwarg_inputs {unnamed} match no program input by name, so they can "
                f"only be matched by position, and the Inputs of the mutated buffers "
                f"{lifted} would take their places. Pass these inputs in arg_inputs "
                f"instead, in the order of the program inputs "
                f"{[n for n in placeholder_names if n not in kwargs and n not in lifted]}."
            )
        args = iter(
            torch.utils._pytree.tree_leaves(
                [*sample_arg_inputs, *(kwargs[k] for k in unnamed)]
            )
        )
        return [
            kwargs[name] if name in kwargs else next(args, None)
            for name in placeholder_names
        ]


def _build_user_symbol_bounds(
    gm: torch.fx.GraphModule,
    sample_arg_inputs: Sequence[Input],
    sample_kwarg_inputs: dict[Any, Any],
    graph_signature: torch.export.graph_signature.ExportGraphSignature,
    *,
    engine_follows_export: bool = True,
) -> Tuple[Dict[sympy.Symbol, Tuple[int, int]], List[str]]:
    """Map ``sympy.Symbol -> (min, max)`` from dynamic ``Input``s, used to
    fill ``Dim.DYNAMIC`` upper bounds without mutating ``ShapeEnv``.

    Validates against finite exporter bounds: ``user_max > exp_max`` and
    ``user_min < exp_min`` raise (TRT would reject those shapes at runtime);
    a strict subset narrows the engine profile to the user's bounds (info
    log only); the ``user_min=1, exp_min=2`` case is a debug log -- it's
    PyTorch's 0/1 specialization artifact, not a user error. When
    ``engine_follows_export`` is False, for callers whose engine takes the
    ``Input`` range as given, nothing raises: a wrong number of dimensions, a range
    past the exported one or a range on a static dimension only warns, and the
    1->2 case is silent.

    Also returns, for :func:`_warn_ignored_opt_shapes`, the dims where the
    engine opt is the export example and not a plain ``Input.opt_shape``. A dim
    is listed when all of these hold:

    - it is a dynamic dimension of the export,
    - no ``Input.profiles`` covers it,
    - ``opt_shape`` differs from the export example there,
    - the export example is inside the ``Input`` range.

    Without ``engine_follows_export`` the engine takes the opt as given, so no
    dim is listed.
    """
    # ep.module() strips lifted params/buffers from the graph, so all_placeholders
    # only contains USER_INPUT nodes, but graph_signature.input_specs still lists
    # all specs (PARAMETER, BUFFER, USER_INPUT). A positional zip misaligns.
    # Use name-based lookup keyed on graph_signature USER_INPUT names instead.
    placeholder_by_name = {n.name: n for n in gm.graph.nodes if n.op == "placeholder"}
    user_input_names = [
        spec.arg.name
        for spec in graph_signature.input_specs
        if spec.kind == InputKind.USER_INPUT and hasattr(spec.arg, "name")
    ]
    placeholders = [
        placeholder_by_name[name]
        for name in user_input_names
        if name in placeholder_by_name
    ]

    flat_inputs = _flatten_inputs_like_placeholders(
        gm, sample_arg_inputs, sample_kwarg_inputs, user_input_names
    )

    user_symbol_bounds: Dict[sympy.Symbol, Tuple[int, int]] = {}
    # The profiles set the opt of these symbols, so they get no opt warning.
    profiled_symbols = {
        dim.node.expr
        for node, inp in zip(placeholders, flat_inputs)
        if isinstance(inp, Input)
        and inp.profiles
        and isinstance(node.meta.get("val"), torch.Tensor)
        for dim in node.meta["val"].size()
        if isinstance(dim, torch.SymInt) and isinstance(dim.node.expr, sympy.Symbol)
    }
    ignored_opts: List[str] = []

    for node, inp in zip(placeholders, flat_inputs):
        if not (isinstance(inp, Input) and inp.shape_mode == Input._ShapeMode.DYNAMIC):
            continue
        fake_val = node.meta.get("val")
        if not isinstance(fake_val, torch.Tensor):
            continue

        min_shape = inp.shape["min_shape"]
        max_shape = inp.shape["max_shape"]

        if len(fake_val.size()) != len(min_shape):
            rank_mismatch = (
                f"Input '{node.target}' has {len(fake_val.size())} dimensions in "
                f"the exported program, but the provided Input specifies "
                f"{len(min_shape)} dimensions. Ensure Input.min_shape, "
                f"Input.opt_shape, and Input.max_shape each have "
                f"{len(fake_val.size())} entries."
            )
            if not engine_follows_export:
                logger.warning(rank_mismatch)
                continue
            raise ValueError(rank_mismatch)

        for d, dim in enumerate(fake_val.size()):
            if not isinstance(dim, torch.SymInt):
                if min_shape[d] != dim or max_shape[d] != dim:
                    static_mismatch = (
                        f"Input '{node.target}' dim {d} is static (size={int(dim)}) "
                        f"in the exported program, but the provided Input has "
                        f"min_shape[{d}]={min_shape[d]}, max_shape[{d}]={max_shape[d]}."
                    )
                    if not engine_follows_export:
                        logger.warning(
                            "%s The program was exported for this size only, so the "
                            "engine may reject other sizes or give wrong results.",
                            static_mismatch,
                        )
                        continue
                    raise ValueError(
                        f"{static_mismatch} Static dimensions must be fixed."
                    )
                continue
            expr = dim.node.expr
            # Composite exprs (e.g. ``2*s0``) are recomputed by
            # ``ShapeEnv.bound_sympy``; overriding them directly would lie.
            if not isinstance(expr, sympy.Symbol):
                logger.debug(
                    "Input '%s' dim %d is a composite symbolic expression (%s) "
                    "bounded by another dynamic dimension; its range will be "
                    "derived from constituent symbols via bound_sympy.",
                    node.target,
                    d,
                    expr,
                )
                continue
            # Input accepts a short opt_shape, and the engine ignores it here, so skip the check.
            if (
                engine_follows_export
                and expr not in profiled_symbols
                and d < len(inp.shape["opt_shape"])
            ):
                user_opt = int(inp.shape["opt_shape"][d])
                example_opt = extract_var_range_info(dim).get("opt")
                # An example outside the Input range fails the build later with its own error.
                if (
                    example_opt is not None
                    and user_opt != example_opt
                    and min_shape[d] <= example_opt <= max_shape[d]
                ):
                    ignored_opts.append(
                        f"'{node.target}' dim {d} (opt_shape {user_opt}, "
                        f"export example {example_opt})"
                    )
            user_min = int(min_shape[d])
            user_max = int(max_shape[d])
            if expr in user_symbol_bounds:
                # The engine takes the first range given for a shared size. Without
                # engine_follows_export it takes each Input's range, so check each one.
                if engine_follows_export:
                    continue
            else:
                user_symbol_bounds[expr] = (user_min, user_max)
                logger.debug(
                    "Recorded user-supplied bounds for %s: [%d, %d]",
                    expr,
                    user_min,
                    user_max,
                )

            # The exported program may already bound this symbol to a finite
            # range (e.g. Dim("batch", min=10, max=20)). The compiled TRT
            # engine's optimization profile follows that range; any shape
            # outside it is rejected by TensorRT at runtime
            # (IExecutionContext::setInputShape "satisfyProfile" check).
            # Validate the user's Input range against it here -- at compile
            # time -- before they hit that opaque runtime error on a shape
            # they explicitly declared in Input.min_shape / Input.max_shape.
            shape_env = getattr(dim.node, "shape_env", None)
            if shape_env is None:
                continue
            exp_range = shape_env.var_to_range.get(expr)
            if exp_range is None:
                continue
            exp_lower = exp_range.lower
            exp_upper = exp_range.upper
            exp_max_unbounded = exp_upper is int_oo or exp_upper == sympy.oo
            if exp_max_unbounded:
                # Dim.DYNAMIC: user fills the gap (intended use).
                continue
            try:
                exp_min = int(exp_lower)
                exp_max = int(exp_upper)
            except (TypeError, ValueError):
                continue
            if user_min == exp_min and user_max == exp_max:
                continue

            mismatch = (
                f"Dynamic dimension '{expr}': "
                f"Input range [{user_min}, {user_max}] vs "
                f"exported program range [{exp_min}, {exp_max}]."
            )

            below_min = user_min < exp_min and not (user_min == 1 and exp_min == 2)
            if not engine_follows_export and (user_max > exp_max or below_min):
                logger.warning(
                    "%s The program was exported for this range only, so the "
                    "engine may give wrong results outside it.",
                    mismatch,
                )
                continue

            if user_max > exp_max:
                raise ValueError(
                    f"{mismatch} Input.max_shape ({user_max}) exceeds the "
                    f"exported program's max ({exp_max}). The program was "
                    f"exported with this dimension bounded to "
                    f"[{exp_min}, {exp_max}], so the compiled TensorRT engine "
                    f"cannot accept shapes above {exp_max}. Either re-export "
                    f"with Dim('{expr}', max={user_max}) or set "
                    f"Input.max_shape <= {exp_max}."
                )

            if user_min < exp_min:
                # 1->2 is the 0/1 specialization artifact, not a user error.
                if user_min == 1 and exp_min == 2:
                    if engine_follows_export:
                        # extract_var_range_info maps the min of 2 back to 1.
                        logger.debug(
                            "%s Input.min_shape=1 but the exported program's min "
                            "is 2 (PyTorch 0/1 specialization -- Dim(min=1) is "
                            "recorded as min=2). The engine keeps min 1.",
                            mismatch,
                        )
                    continue
                raise ValueError(
                    f"{mismatch} Input.min_shape ({user_min}) is below the "
                    f"exported program's min ({exp_min}). The program was "
                    f"exported with this dimension bounded to "
                    f"[{exp_min}, {exp_max}], so the compiled TensorRT engine "
                    f"cannot accept shapes below {exp_min}. Either re-export "
                    f"with Dim('{expr}', min={user_min}) or set "
                    f"Input.min_shape >= {exp_min}."
                )

            # Strict subset: engine profile narrows to the user's bounds
            # (applied in ``extract_var_range_info``). Not a warning -- the
            # user got exactly what they asked for.
            logger.info(
                "%s Narrowing engine profile to user bounds [%d, %d] "
                "(exported program range was [%d, %d]).",
                mismatch,
                user_min,
                user_max,
                exp_min,
                exp_max,
            )

    return user_symbol_bounds, ignored_opts


def _warn_ignored_opt_shapes(ignored_opts: List[str]) -> None:
    if ignored_opts:
        logger.warning(
            "The engine is tuned for the size of the export example, not for "
            "Input.opt_shape, on %s. To tune it for another size, pass "
            "Input(profiles=[{'min_shape': ..., 'opt_shape': ..., 'max_shape': ...}]) "
            "with one entry (or as many entries as the profiles of the other inputs), "
            "or export the program with an example of that size (not possible for "
            "a size of 1).",
            ", ".join(ignored_opts),
        )


def _warn_if_refit_source_released(settings: CompilationSettings) -> None:
    if (
        settings.release_weights_after_build
        and settings.strip_engine_weights
        and not settings.immutable_weights
    ):
        logger.warning(
            "release_weights_after_build releases the source weights; engines built with "
            "strip_engine_weights must be refit from a freshly loaded checkpoint."
        )


def _placeholders_are_engine_bindings(gm: torch.fx.GraphModule) -> bool:
    for node in gm.graph.nodes:
        if node.op == "placeholder" and "val" in node.meta:
            if not isinstance(
                node.meta["val"], (torch.Tensor, torch.SymInt, torch.SymFloat)
            ):
                return False
    return True


def _copy_program_graph(exported_program: ExportedProgram) -> ExportedProgram:
    """Copy a program's graph and signature; the copy shares the weights."""
    graph_module = copy.deepcopy(exported_program.graph_module)
    # Copying renames a node called like a builtin, such as the ``input`` of
    # nn.Sequential, and the signature refers to nodes by name.
    renamed = False
    for original, copied in zip(exported_program.graph.nodes, graph_module.graph.nodes):
        if copied.name != original.name:
            copied.name = original.name
            if copied.op == "placeholder":
                copied.target = original.target
            renamed = True
    if renamed:
        graph_module.recompile()
    return exported_program._update(
        graph_module, copy.deepcopy(exported_program.graph_signature)
    )


@with_compiler_lock  # type: ignore[misc]
@with_new_validator_state  # type: ignore[misc, unused-ignore]
# Register the original function so Debugger can update its keyword defaults.
@fn_supports_debugger  # type: ignore[misc]
def compile_module(
    gm: torch.fx.GraphModule,
    sample_arg_inputs: Sequence[Input],
    sample_kwarg_inputs: Optional[dict[Any, Any]] = None,
    settings: CompilationSettings = CompilationSettings(),
    engine_cache: Optional[BaseEngineCache] = None,
    *,
    graph_signature: Optional[torch.export.graph_signature.ExportGraphSignature] = None,
    _debugger_config: Optional[DebuggerConfig] = None,
) -> torch.fx.GraphModule:
    """Compile a traced FX module

    Includes: Partitioning + Conversion Phases

    Args:
        module: FX GraphModule to convert
        arg_inputs: Inputs to the module
        kwarg_inputs: kwargs to the module
        settings: Compilation settings
        engine_cache: Engine cache instance to store/load compiled engines
    Returns:
        Compiled FX GraphModule
    """
    from torch_tensorrt.dynamo.region_compilation import (
        assert_no_unresolved_regions,
        attach_region_records,
        audit_region_placement,
        get_region_records,
        is_torch_region_node,
    )
    from torch_tensorrt.dynamo.region_compilation._types import REGION_META_KEY

    assert_no_unresolved_regions(gm)
    region_records = get_region_records(gm)

    if any(v.requires_grad for v in gm.state_dict().values()):
        logger.warning(
            "The model may be in training mode, which may affect the performance of the compiled model!"
        )
    dryrun_tracker = DryRunTracker()
    stage_start(Stage.PARTITIONING)
    if current_collector() is not None or settings.dryrun:
        tag_source_nodes(gm)
    if sample_kwarg_inputs is None:
        sample_kwarg_inputs = {}

    # fallback_data_dependent_ops runs data-dependent ops in PyTorch during
    # partitioning, which cannot coexist with require_full_compilation.
    if settings.fallback_data_dependent_ops and settings.require_full_compilation:
        raise ValueError(
            "fallback_data_dependent_ops runs data-dependent ops in PyTorch, which "
            "is incompatible with require_full_compilation=True; enable only one."
        )

    # Forwarded to the partitioner to fill Dim.DYNAMIC upper bounds.
    # Read-only w.r.t. ShapeEnv so range_constraints survive save/re-export.
    # graph_signature is None on the torch.compile path, which has no ExportedProgram.
    user_symbol_bounds, ignored_opts = (
        _build_user_symbol_bounds(
            gm, sample_arg_inputs, sample_kwarg_inputs, graph_signature
        )
        if graph_signature is not None
        else ({}, [])
    )

    # Configure user compilation settings to converters.
    CONVERTERS.set_compilation_settings(settings)

    # Check the number of supported operations in the graph
    num_supported_ops, total_ops, op_support = (
        partitioning.get_graph_converter_support_overview(
            gm, settings.torch_executed_ops, settings.torch_executed_modules
        )
    )
    skip_conversion_validation = (
        settings.require_full_compilation and num_supported_ops == total_ops
    )

    dryrun_tracker.total_ops_in_graph = total_ops
    dryrun_tracker.supported_ops_in_graph = num_supported_ops
    dryrun_tracker.compilation_settings = settings
    # Capability-based fusion rewrites gm.graph in place. Reports count the
    # lowered source graph, never newly-created call_module wrapper nodes.

    if settings.dryrun and settings.min_block_size > 1:
        logger.info(
            "It is recommended to run `dryrun` mode with `min_block_size=1`, "
            "for the most thorough analysis"
        )

    # If the number of supported operations is 0 or less than the block size, skip the subgraph
    if num_supported_ops == 0 or (
        num_supported_ops < settings.min_block_size
        and (not settings.dryrun or is_analyzing())
        and not (settings.require_full_compilation and num_supported_ops == total_ops)
    ):
        # Only refuse when an operator genuinely has no converter. A graph whose every
        # operator converts is fully supported however few of them there are, and all
        # three partitioners deliberately disregard min_block_size in that case, so
        # raising here would contradict them. dryrun is documented as the way to inspect
        # what would fall back, so it stays non fatal.
        if (
            settings.require_full_compilation
            and num_supported_ops < total_ops
            and not settings.dryrun
        ):
            raise AssertionError(
                f"require_full_compilation=True was specified, but "
                f"{total_ops - num_supported_ops} of {total_ops} operations in this "
                f"subgraph could not be assigned to TensorRT. An operation is kept in "
                f"PyTorch when it has no converter, when its inputs are not supported, "
                f"or when it was excluded on purpose. Compile with dryrun=True to see "
                f"the operators that will run in PyTorch"
            )
        logger.warning(
            f"{num_supported_ops} supported operations detected in subgraph containing {total_ops} computational nodes. "
            f"Skipping this subgraph, since min_block_size was detected to be {settings.min_block_size}"
        )

        # fallback_operators counts every refused operator, including ones with side
        # effects that unsupported_operators leaves out, and never a buffer or a parameter.
        dryrun_tracker.unsupported_ops = op_support.fallback_operators
        dryrun_tracker.analysis_report = partition_analysis(
            gm, gm, op_support, settings, skipped=True
        )
        dryrun_tracker.to_run_in_torch.extend(parse_non_trt_nodes(gm))
        parse_graph_io(gm, dryrun_tracker)
        dryrun_stats_display(
            dryrun_tracker, False if is_analyzing() else settings.dryrun
        )
        # compile() offloaded gm before this call. No operation converted, so all of gm
        # runs in PyTorch, and its state must go back to the device.
        if settings.offload_module_to_cpu:
            pin_torch_executed_state(gm, to_torch_device(settings.device))
        restore_reshape(gm)
        audit_region_placement(
            gm, region_records, require_plugins_in_trt=not settings.dryrun
        )
        return gm
    else:
        logger.debug(
            f"Detected support for {num_supported_ops} operators out of {total_ops} in subgraph."
        )

    def contains_metadata(gm: torch.fx.GraphModule) -> bool:
        for node in gm.graph.nodes:
            if node.op != "output" and (not node.meta) and "val" not in node.meta:
                logger.warning(
                    f"Node {node.name} of op type {node.op} does not have metadata. This could sometimes lead to undefined behavior."
                )
                return False
        return True

    # Check if the module has metadata (shape, dtype).
    if not contains_metadata(gm):
        # TODO: For future, explore when nodes don't have metadata and if fake_tensor_prop can resolve this.
        logger.warning(
            "Some nodes do not have metadata (shape and dtype information). This could lead to problems sometimes if the graph has PyTorch and TensorRT segments."
        )

    weight_releaser = None
    # None releases only mapped weights: with none mapped, compile runs as without the setting.
    if not settings.dryrun and (
        settings.release_weights_after_build
        or (settings.release_weights_after_build is None and has_mapped_weights())
    ):
        _warn_if_refit_source_released(settings)
        weight_releaser = WeightReleaser(
            gm, mapped_only=settings.release_weights_after_build is None
        )

    # Engines whose setup lazy_engine_init deferred are set up once every engine is built, unless
    # compile_and_save keeps them in their files for the save.
    set_up_deferred_engines = (
        settings.lazy_engine_init
        and not settings.enable_cross_compile_for_windows
        and not defer_engine_setup_to_load()
    )

    # Multi-profile propagation: build the map from export source
    # symbols to per-profile bounds once, from the top-level inputs, then reuse
    # it to attach the same profiles (by index) to the inputs of every engine,
    # on the whole-graph path and on the partitioned path.
    top_level_inputs = _flatten_inputs_like_placeholders(
        gm,
        sample_arg_inputs,
        sample_kwarg_inputs,
        [n.name for n in gm.graph.nodes if n.op == "placeholder"],
    )
    num_profiles = validate_optimization_profiles(top_level_inputs)
    profile_source_bounds = None
    if num_profiles:
        logger.info(
            f"Building engine(s) with {num_profiles} "
            "optimization profiles (selected by index)"
        )
        profile_source_bounds = partitioning.build_profile_source_bounds(
            gm, top_level_inputs, num_profiles
        )

    # Every computational op is TRT-legal: skip AccNodesFinder / tag / split and
    # convert the lowered graph as a single engine. Mixed graphs still partition, and so does
    # compile_and_save, for every format, since the compile does not know the format: its
    # ExecuTorch save lowers the GraphModule as it is, with no example inputs, while save() can
    # only retrace a bare engine module from inputs.
    # Graphs with non-tensor inputs (Flux `return_dict`) also partition, since those inputs
    # cannot be engine bindings.
    if (
        settings.require_full_compilation
        and num_supported_ops == total_ops
        and not settings.enable_resource_partitioning
        and not defer_engine_setup_to_load()
        and _placeholders_are_engine_bindings(gm)
        and not region_records
    ):
        logger.info(
            "require_full_compilation + full operator support: "
            "skipping partitioner, converting whole graph"
        )
        _warn_ignored_opt_shapes(ignored_opts)
        dryrun_tracker.analysis_report = partition_analysis(
            gm, gm, op_support, settings, whole_graph=True
        )
        if settings.dryrun:
            convert_inputs = partitioning.construct_submodule_inputs(
                gm,
                profile_source_bounds=profile_source_bounds,
                num_profiles=num_profiles,
                user_symbol_bounds=user_symbol_bounds,
            )
            record_partition_inputs("_run_on_acc_0", convert_inputs)
            dryrun_tracker.tensorrt_graph_count = 1
            subgraph_data = PerSubgraphData(
                subgraph_name="_run_on_acc_0", subgraph_op_count=total_ops
            )
            parse_graph_io(gm, subgraph_data)
            dryrun_tracker.per_subgraph_data.append(subgraph_data)
            parse_graph_io(gm, dryrun_tracker)
            dryrun_stats_display(
                dryrun_tracker, False if is_analyzing() else settings.dryrun
            )
            return gm
        gm = erase_export_guards(gm)
        # Do not delete `_frozen_param*` here. Stock compile_module only drops
        # them on the parent after split; convert still needs them on the
        # graph being interpreted. Use placeholder meta for engine I/O — a
        # flattened copy of compile() sample args can wrap kwargs dicts that
        # are not TRT bindings.
        convert_inputs = partitioning.construct_submodule_inputs(
            gm,
            profile_source_bounds=profile_source_bounds,
            num_profiles=num_profiles,
            user_symbol_bounds=user_symbol_bounds,
            example_tensors=False,
        )
        release = None
        if weight_releaser is not None:
            weight_releaser.count_readers([gm])
            if weight_releaser.release_unread_storages():
                release_host_and_device_memory()
            release = weight_releaser.release_once_built(
                set(weight_storages(gm)), "_run_on_acc_0"
            )
        record_partition_inputs("_run_on_acc_0", convert_inputs)
        with report_released_weights_on_failure(weight_releaser, "_run_on_acc_0"):
            trt_module = build_engine_with_reporting(
                convert_module,
                gm,
                convert_inputs,
                settings=settings,
                name="_run_on_acc_0",
                engine_cache=engine_cache,
                skip_conversion_validation=skip_conversion_validation,
                release_weights=release,
            )
            # Releases if conversion did not (tuning sweep, cache hit with strip_engine_weights=True).
            if release is not None and release():
                release_host_and_device_memory()
            if set_up_deferred_engines:
                trt_module.setup_engine()
        # save() rebuilds the model's output structure from it, which the engine does not keep.
        trt_module._out_spec = getattr(gm, "_out_spec", None)
        return trt_module

    # Store the original input spec for later use
    original_in_spec = getattr(gm, "_in_spec", None)
    original_out_spec = getattr(gm, "_out_spec", None)

    # Function to preserve and restore module specs
    def preserve_module_specs(
        in_spec: Any, out_spec: Any, target_module: torch.fx.GraphModule
    ) -> None:
        """
        Applies input and output specs to the target module.

        Args:
            in_spec: The input spec to apply
            out_spec: The output spec to apply
            target_module: The module to apply specs to
        """
        # Apply specs to target module
        if in_spec is not None:
            target_module._in_spec = in_spec
        if out_spec is not None:
            target_module._out_spec = out_spec

    # Snapshot only for requested reports. Legacy compilation must not retain
    # a second module's references to weights across engine builds.
    analysis_source = (
        torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
        if current_collector() is not None or settings.dryrun
        else None
    )
    # Partition module into components that can be TRT-accelerated
    fast_partitioner_failed = False
    # A dry run needs the PyTorch partitions to report unsupported operators.
    enforce_full_compilation = settings.require_full_compilation and not settings.dryrun
    # If specified, try using the fast partitioner and fall back to the global one on failure
    if settings.use_fast_partitioner:
        try:
            logger.info("Partitioning the graph via the fast partitioner")
            partitioned_module, supported_ops = partitioning.fast_partition(
                gm,
                min_block_size=settings.min_block_size,
                torch_executed_ops=settings.torch_executed_ops,
                torch_executed_modules=settings.torch_executed_modules,
                require_full_compilation=enforce_full_compilation,
                skip_fusion=(num_supported_ops == total_ops),
                assume_full_support=(
                    enforce_full_compilation and num_supported_ops == total_ops
                ),
            )

        except torch.fx.passes.splitter_base.FxNetSplitterInternalError:
            logger.error(
                "Partitioning failed on the subgraph with fast partition. See trace above. "
                "Retrying with global partition.",
                exc_info=True,
            )

            fast_partitioner_failed = True
            settings.use_fast_partitioner = False

    if not settings.use_fast_partitioner:
        logger.info("Partitioning the graph via the global partitioner")
        partitioned_module, supported_ops = partitioning.global_partition(
            gm,
            min_block_size=settings.min_block_size,
            torch_executed_ops=settings.torch_executed_ops,
            torch_executed_modules=settings.torch_executed_modules,
            require_full_compilation=enforce_full_compilation,
        )

    if settings.enable_resource_partitioning:
        partitioned_module = resource_partition(
            partitioned_module,
            cpu_memory_budget=settings.cpu_memory_budget,
            max_partition_size=settings.max_partition_size,
        )

    if analysis_source is not None:
        dryrun_tracker.analysis_report = partition_analysis(
            analysis_source, partitioned_module, op_support, settings
        )
    del analysis_source
    attach_region_records(partitioned_module, region_records)
    audit_region_placement(
        partitioned_module, region_records, require_plugins_in_trt=not settings.dryrun
    )

    dryrun_tracker.unsupported_ops = supported_ops.fallback_operators

    if supported_ops.fallback_operators:
        named = "; ".join(
            f"{node_name} + Operator Count: {count} "
            f"(Reasons: {', '.join(sorted(supported_ops.fallback_reasons[node_name]))})"
            for node_name, count in sorted(supported_ops.fallback_operators.items())
        )
        logger.info(
            "%d operator(s) will run in PyTorch: %s. "
            "Compile with dryrun=True for the full report.",
            sum(supported_ops.fallback_operators.values()),
            named,
        )

    # The global partitioner leaves non-TRT nodes as-is
    if not settings.use_fast_partitioner:
        dryrun_tracker.to_run_in_torch.extend(parse_non_trt_nodes(partitioned_module))

    submodule_node_dict = {}
    for node in partitioned_module.graph.nodes:
        if "_run_on_acc" not in node.name:
            continue
        submodule_node_dict[node.name] = node
    # The warning is about the engine, so only a graph with a TensorRT part gets it.
    if submodule_node_dict:
        _warn_ignored_opt_shapes(ignored_opts)

    preserve_module_specs(original_in_spec, original_out_spec, partitioned_module)

    # Store TRT replicas of Torch subgraphs
    trt_modules = {}
    # Iterate over all components that can be accelerated
    # Generate the corresponding TRT Module for those

    if weight_releaser is not None:
        # The partitioned module's own graph runs in PyTorch: it counts as a reader that is never built.
        weight_releaser.count_readers(
            [partitioned_module]
            + [
                sub
                for _, sub in partitioned_module.named_children()
                if isinstance(sub, torch.fx.GraphModule)
            ]
        )
        # The lowered module still holds weights no partition reads (for example a model head the
        # traced function never calls); nothing needs them once partitioning is done.
        weight_releaser.release_unread_storages()

    # Here we delete the frozen parameters from the graph module. Note this does not affect the submodules. We are going to delete the frozen parameters from the submodules in the convert_module function.
    # This is done to release CPU memory. The global partitioner leaves PyTorch
    # nodes in this graph, so keep the frozen parameters they still read.
    if not is_analyzing():
        still_read = {
            n.target for n in partitioned_module.graph.nodes if n.op == "get_attr"
        }
        for attr in dir(gm):
            if attr.startswith("_frozen_param") and attr not in still_read:
                delattr(gm, attr)

    torch_region_children = {
        str(node.target)
        for node in partitioned_module.graph.nodes
        if is_torch_region_node(partitioned_module, node)
    }
    for name, _ in partitioned_module.named_children():
        submodule = getattr(partitioned_module, name)
        # filter on the GraphModule
        if not isinstance(submodule, torch.fx.graph_module.GraphModule):
            continue
        # Criteria for a module to be convertible to TRT
        if (
            settings.use_fast_partitioner and "_run_on_acc" not in name
        ) or name in torch_region_children:
            # The global partitioner's parent already reports its region calls.
            if name not in torch_region_children:
                dryrun_tracker.to_run_in_torch.extend(parse_non_trt_nodes(submodule))
            logger.debug(
                "Submodule in PyTorch: %s\n %s",
                str(name),
                str(submodule.graph),
            )
            # Only undo the explicit compilation-time offload. Otherwise this
            # would relocate parameters that the source graph intentionally
            # kept on the host.
            if settings.offload_module_to_cpu:
                submodule.to(to_torch_device(settings.device))
            continue

        if name not in submodule_node_dict:
            raise ValueError(
                f"node_name: {name} does not exist in the submodule node dictionary"
            )

        # Partitioning can expose an internal folded constructor as a new TRT
        # subgraph output. Give that compiler-owned value fresh storage on each
        # invocation before downstream eager code can mutate it.
        submodule = reset_folded_constructors(submodule, settings)
        setattr(partitioned_module, name, submodule)

        # set the submodule metadata back to the parent trt_module_node
        metadata_list = get_output_metadata(submodule)
        metadata_keys = ["val", "tensor_meta"]
        for key in metadata_keys:
            if key not in submodule_node_dict[name].meta:
                meta_val_list = [
                    metadata[key] for metadata in metadata_list if key in metadata
                ]
                submodule_node_dict[name].meta[key] = meta_val_list
                logger.debug(
                    f"Updated metadata for node: {name} with its corresponding submodule outputs"
                )
                break

        subgraph_data = PerSubgraphData()
        subgraph_data.subgraph_name = name
        subgraph_data.subgraph_op_count = len(
            [
                node
                for node in submodule.graph.nodes
                if node.op in ("call_function", "call_method", "call_module")
            ]
        )

        # Get the submodule inputs for min, opt, max shapes of the graph inputs.
        # With multi-profile compile, propagate the profiles (by index) to each
        # submodule input by symbolic substitution.
        submodule_inputs = partitioning.construct_submodule_inputs(
            submodule,
            profile_source_bounds=profile_source_bounds,
            num_profiles=num_profiles,
            user_symbol_bounds=user_symbol_bounds,
            example_tensors=False,
        )
        record_partition_inputs(name, submodule_inputs)

        assert submodule_inputs is not None

        logger.debug(
            "Converting submodule: %s\n Input shapes: %s\n %s",
            str(name),
            [input.shape for input in submodule_inputs],
            str(submodule.graph),
        )

        # Handle long/double inputs if requested by the user
        if settings.truncate_double:
            submodule_inputs = repair_double_inputs(
                partitioned_module,
                submodule,
                submodule_inputs,
                to_torch_device(settings.device),
                name,
            )

        # Parse the subgraph I/O and store it
        parse_graph_io(submodule, subgraph_data)
        dryrun_tracker.tensorrt_graph_count += 1
        dryrun_tracker.per_subgraph_data.append(subgraph_data)
        if not is_analyzing():
            torch.cuda.empty_cache()
        # Create TRT engines from submodule
        if not settings.dryrun:
            # Collected before conversion, which deletes the submodule's frozen parameters. Only the keys:
            # holding the storages would keep those frozen parameters alive after conversion frees them.
            release = (
                weight_releaser.release_once_built(
                    set(weight_storages(submodule)), name
                )
                if weight_releaser is not None
                else None
            )
            with report_released_weights_on_failure(weight_releaser, name):
                trt_module = build_engine_with_reporting(
                    convert_module,
                    submodule,
                    submodule_inputs,
                    settings=settings,
                    name=name,
                    engine_cache=engine_cache,
                    skip_conversion_validation=skip_conversion_validation,
                    release_weights=release,
                )
                # Releases if conversion did not (tuning sweep, cache hit with strip_engine_weights=True).
                if release is not None and release():
                    release_host_and_device_memory()
                if (
                    (settings.lazy_engine_init or defer_engine_setup_to_load())
                    and _debugger_config
                    and (
                        _debugger_config.save_engine_profile
                        or _debugger_config.save_layer_info
                    )
                ):
                    # Profiling and layer info need the engine.
                    trt_module.setup_engine()
            trt_modules[name] = trt_module
            plugin_ids = tuple(
                node.meta[REGION_META_KEY]["id"]
                for node in submodule.graph.nodes
                if node.op == "call_function"
                and node.meta.get(REGION_META_KEY, {}).get("route") == "plugin"
            )
            if plugin_ids:
                trt_module._torch_tensorrt_plugin_regions = plugin_ids

            if _debugger_config:
                if _debugger_config.save_engine_profile:
                    if not ENABLED_FEATURES.torch_tensorrt_runtime:
                        if _debugger_config.profile_format != "cudagraph":
                            raise ValueError(
                                "Profiling with TREX can only be enabled when using the C++ runtime. Python runtime profiling only support cudagraph visualization."
                            )
                        else:
                            trt_module.enable_profiling()
                    else:
                        if _debugger_config.profile_format == "cudagraph":
                            raise ValueError(
                                "Profiling with Cudagraph can only be enabled when using the Python runtime. C++ runtime profiling only support TREX/Perfetto visualization."
                            )
                        else:
                            path = os.path.join(
                                _debugger_config.logging_dir,
                                "engine_visualization_profile",
                            )
                            os.makedirs(path, exist_ok=True)
                            trt_module.enable_profiling(
                                profiling_results_dir=path,
                                profile_format=_debugger_config.profile_format,
                            )

                if _debugger_config.save_layer_info:
                    with open(
                        os.path.join(
                            _debugger_config.logging_dir, "engine_layer_info.json"
                        ),
                        "w",
                    ) as f:
                        f.write(trt_module.get_layer_info())

    # Only set the requires_unique_output flag for the last TRT Module when user has access to the output tensor

    # Parse the graph I/O and store it in dryrun tracker
    parse_graph_io(gm, dryrun_tracker)

    # Replace all FX Modules with TRT Modules
    for name, trt_module in trt_modules.items():
        setattr(partitioned_module, name, trt_module)
        if set_up_deferred_engines:
            trt_module = getattr(partitioned_module, name)
            with report_released_weights_on_failure(weight_releaser, name):
                trt_module.setup_engine()

    # compile() offloaded gm before this call, so the state that runs in PyTorch must go
    # back to the device: the PyTorch nodes the global partitioner leaves in this graph,
    # and with either partitioner, a parameter or buffer that the graph returns as is.
    if settings.offload_module_to_cpu:
        pin_torch_executed_state(partitioned_module, to_torch_device(settings.device))

    # Post-partition complex I/O boundary pass — runs in both normal and dryrun mode
    # so the wrapper graph reflects the exact graph that will be executed/built.
    _insert_complex_io_adapters(partitioned_module, gm, settings)

    # Only set output tensors as unowned if not in dryrun mode (TRT modules exist), and not for engines
    # kept in their files, which have no engine to set it on and only matter to this runtime
    if not settings.dryrun and not defer_engine_setup_to_load():
        output_node = list(partitioned_module.graph.nodes)[-1]
        for arg in output_node.args:
            # A single-output graph's output node arg is a bare Node rather
            # than a tuple/list of Nodes.
            outputs = arg if isinstance(arg, (list, tuple)) else [arg]
            for output in outputs:
                if not isinstance(output, torch.fx.Node):
                    continue
                target = output.target
                if "_run_on_acc" not in str(target):
                    continue
                getattr(partitioned_module, target).set_output_tensors_as_unowned(True)

    # Reset settings object to user specification after fallback to global partitioning mode
    if fast_partitioner_failed:
        settings.use_fast_partitioner = True

    dryrun_stats_display(dryrun_tracker, False if is_analyzing() else settings.dryrun)

    restore_reshape(partitioned_module)
    return partitioned_module


class BindingNameMismatchError(ValueError):
    """Raised when user-supplied ``input_binding_names`` / ``output_binding_names``
    don't match the exported program's pytree spec.

    The user provides names shaped like their original ``forward()`` would
    receive (for inputs) or return (for outputs).  We flatten via
    ``pytree.tree_flatten`` and compare the resulting ``TreeSpec`` against
    the spec the exported program already carries — they must be equal,
    which guarantees a 1:1 mapping between the user's structured names and
    FX's flattened placeholder / output order.  No runtime queue, no
    in-band validator: spec equality up front, single flat list passed
    through to the interpreter.

    The error message shows both specs side-by-side plus a per-leaf path
    listing of what each binding slot expects, so the user can read the
    correct shape off the error and re-run.
    """

    def __init__(
        self,
        role: str,
        expected_spec: Any,
        provided: Any = None,
        provided_spec: Any = None,
        reason: str = "spec_mismatch",
    ) -> None:
        self.role = role
        self.expected_spec = expected_spec
        self.provided = provided
        self.provided_spec = provided_spec
        self.reason = reason
        super().__init__(self._format_message())

    def _expected_leaf_paths(self) -> List[str]:
        import torch.utils._pytree as pytree

        if self.expected_spec is None:
            return []
        # Reconstruct a dummy pytree from the spec so we can walk paths via
        # tree_flatten_with_path.  Each leaf carries its position description.
        try:
            dummy = pytree.tree_unflatten(
                [object()] * self.expected_spec.num_leaves, self.expected_spec
            )
            paths_leaves = pytree.tree_flatten_with_path(dummy)[0]
            return [pytree.keystr(p) or "<root>" for p, _ in paths_leaves]
        except Exception:
            return []

    def _format_message(self) -> str:
        role_kw = f"{self.role}_binding_names"
        paths = self._expected_leaf_paths()
        expected_section = (
            f"Expected structure (from exported program "
            f"{self.role}_spec):\n  {self.expected_spec}"
        )
        if paths:
            expected_section += (
                "\n\nExpected leaf positions (in FX flattening order):\n"
                + "\n".join(f"  [{i}] {p}" for i, p in enumerate(paths))
            )

        if self.reason == "duplicate":
            return (
                f"{role_kw} contains duplicate names. Each binding name "
                f"must be unique.\n\nProvided structure:\n  {self.provided!r}"
            )
        if self.reason == "overlap":
            return (
                "Provided input_binding_names and output_binding_names "
                "share one or more names. Engine binding names must be "
                "globally unique.\n\n"
                f"Overlap: {self.provided!r}"
            )
        if self.reason == "non_string_leaf":
            return (
                f"{role_kw} pytree leaves must all be strings.\n"
                f"Provided structure:\n  {self.provided!r}"
            )

        # spec_mismatch
        return (
            f"{role_kw} structure does not match the exported program's "
            f"{self.role}_spec.\n\n"
            f"Provided structure:\n  {self.provided_spec}\n\n"
            f"{expected_section}\n\n"
            f"Hint: pass a pytree of strings whose structure matches the "
            f"exported program's "
            f"{'(args, kwargs)' if self.role == 'input' else 'forward() return value'}."
        )


def _binding_name_specs(
    exported_program: ExportedProgram,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Extract (args_spec, kwargs_spec, out_spec) from an exported program.

    ``in_spec`` on an exported program is a 2-tuple TreeSpec of
    ``(args_spec, kwargs_spec)`` that mirrors how the program was traced.
    We return them split so the API can validate ``arg_input_binding_names``
    against args_spec and ``kwarg_input_binding_names`` against kwargs_spec
    independently — matching the shape of the existing ``arg_inputs`` /
    ``kwarg_inputs`` kwargs.  ``out_spec`` is the return spec.
    """
    args_spec = kwargs_spec = out_spec = None
    if exported_program.module_call_graph:
        sig = exported_program.module_call_graph[0].signature
        in_spec = getattr(sig, "in_spec", None)
        out_spec = getattr(sig, "out_spec", None)
        if in_spec is not None:
            try:
                args_spec = in_spec.child(0)
                kwargs_spec = in_spec.child(1)
            except (AttributeError, IndexError):
                pass
    return args_spec, kwargs_spec, out_spec


def _resolve_pytree_binding_names(
    user: Any,
    role: str,
    expected_spec: Any,
) -> Optional[List[str]]:
    """Flatten the user's pytree of names and verify spec equality.

    Returns the flat list of names in FX flattening order, or ``None`` when
    no override was provided.  Raises :class:`BindingNameMismatchError` on
    any structural / typing / duplicate problem.
    """
    if user is None:
        return None

    import torch.utils._pytree as pytree

    if expected_spec is None:
        # Exported program doesn't carry a spec for this slot — fall back
        # to a plain pytree flatten with no structural validation.
        leaves, _ = pytree.tree_flatten(user)
        if not all(isinstance(x, str) for x in leaves):
            raise BindingNameMismatchError(
                role=role,
                expected_spec=None,
                provided=user,
                reason="non_string_leaf",
            )
        return list(leaves)

    leaves, user_spec = pytree.tree_flatten(user)
    if not all(isinstance(x, str) for x in leaves):
        raise BindingNameMismatchError(
            role=role,
            expected_spec=expected_spec,
            provided=user,
            reason="non_string_leaf",
        )

    if user_spec != expected_spec:
        raise BindingNameMismatchError(
            role=role,
            expected_spec=expected_spec,
            provided=user,
            provided_spec=user_spec,
            reason="spec_mismatch",
        )

    if len(set(leaves)) != len(leaves):
        raise BindingNameMismatchError(
            role=role,
            expected_spec=expected_spec,
            provided=user,
            reason="duplicate",
        )
    return list(leaves)


@with_compiler_lock  # type: ignore[misc, unused-ignore]
@with_new_validator_state  # type: ignore[misc, unused-ignore]
def convert_exported_program_to_serialized_trt_engine(
    exported_program: ExportedProgram,
    inputs: Optional[Sequence[Sequence[Any]]] = None,
    *,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[dict[Any, Any]] = None,
    device: Optional[Union[Device, torch.device, str]] = _defaults.DEVICE,
    disable_tf32: bool = _defaults.DISABLE_TF32,
    assume_dynamic_shape_support: bool = _defaults.ASSUME_DYNAMIC_SHAPE_SUPPORT,
    sparse_weights: bool = _defaults.SPARSE_WEIGHTS,
    engine_capability: EngineCapability = _defaults.ENGINE_CAPABILITY,
    num_avg_timing_iters: int = _defaults.NUM_AVG_TIMING_ITERS,
    workspace_size: int = _defaults.WORKSPACE_SIZE,
    dla_sram_size: int = _defaults.DLA_SRAM_SIZE,
    dla_local_dram_size: int = _defaults.DLA_LOCAL_DRAM_SIZE,
    dla_global_dram_size: int = _defaults.DLA_GLOBAL_DRAM_SIZE,
    truncate_double: bool = _defaults.TRUNCATE_DOUBLE,
    use_complex_decomposition: bool = _defaults.USE_COMPLEX_DECOMPOSITION,
    require_full_compilation: bool = _defaults.REQUIRE_FULL_COMPILATION,
    min_block_size: int = _defaults.MIN_BLOCK_SIZE,
    torch_executed_ops: Optional[Collection[Target]] = None,
    torch_executed_modules: Optional[Collection[str]] = None,
    pass_through_build_failures: bool = _defaults.PASS_THROUGH_BUILD_FAILURES,
    max_aux_streams: Optional[int] = _defaults.MAX_AUX_STREAMS,
    version_compatible: bool = _defaults.VERSION_COMPATIBLE,
    optimization_level: Optional[int] = _defaults.OPTIMIZATION_LEVEL,
    use_fast_partitioner: bool = _defaults.USE_FAST_PARTITIONER,
    enable_experimental_decompositions: bool = _defaults.ENABLE_EXPERIMENTAL_DECOMPOSITIONS,
    dryrun: bool = _defaults.DRYRUN,
    hardware_compatible: bool = _defaults.HARDWARE_COMPATIBLE,
    target_compute_capabilities: Optional[
        List[Tuple[int, int]]
    ] = _defaults.TARGET_COMPUTE_CAPABILITIES,
    timing_cache_path: str = _defaults.TIMING_CACHE_PATH,
    lazy_engine_init: bool = _defaults.LAZY_ENGINE_INIT,
    cache_built_engines: bool = _defaults.CACHE_BUILT_ENGINES,
    reuse_cached_engines: bool = _defaults.REUSE_CACHED_ENGINES,
    engine_cache_dir: str = _defaults.ENGINE_CACHE_DIR,
    engine_cache_size: int = _defaults.ENGINE_CACHE_SIZE,
    custom_engine_cache: Optional[BaseEngineCache] = _defaults.CUSTOM_ENGINE_CACHE,
    use_fp32_acc: bool = _defaults.USE_FP32_ACC,
    refit_identical_engine_weights: bool = _defaults.REFIT_IDENTICAL_ENGINE_WEIGHTS,
    strip_engine_weights: bool = _defaults.STRIP_ENGINE_WEIGHTS,
    immutable_weights: bool = _defaults.IMMUTABLE_WEIGHTS,
    enable_weight_streaming: bool = _defaults.ENABLE_WEIGHT_STREAMING,
    tiling_optimization_level: str = _defaults.TILING_OPTIMIZATION_LEVEL,
    l2_limit_for_tiling: int = _defaults.L2_LIMIT_FOR_TILING,
    offload_module_to_cpu: bool = _defaults.OFFLOAD_MODULE_TO_CPU,
    use_distributed_mode_trace: bool = _defaults.USE_DISTRIBUTED_MODE_TRACE,
    decompose_attention: bool = _defaults.DECOMPOSE_ATTENTION,
    disabled_constant_fold_exclusions: Collection[
        str
    ] = _defaults.DISABLED_CONSTANT_FOLD_EXCLUSIONS,
    attn_bias_is_causal: Union[bool, str] = _defaults.ATTN_BIAS_IS_CAUSAL,
    fold_shared_kv_attention: bool = _defaults.FOLD_SHARED_KV_ATTENTION,
    store_repeated_constants_once: bool = _defaults.STORE_REPEATED_CONSTANTS_ONCE,
    deduplicate_weights: bool = _defaults.DEDUPLICATE_WEIGHTS,
    fallback_pytorch_plugin_ops: bool = _defaults.FALLBACK_PYTORCH_PLUGIN_OPS,
    collapse_high_rank_permutes: bool = _defaults.COLLAPSE_HIGH_RANK_PERMUTES,
    convert_antialiased_resize: Optional[bool] = _defaults.CONVERT_ANTIALIASED_RESIZE,
    grouped_mm_kernel: bool = _defaults.GROUPED_MM_KERNEL,
    replace_interleave_stack_with_cat: bool = _defaults.REPLACE_INTERLEAVE_STACK_WITH_CAT,
    use_fp32_pointwise: bool = _defaults.USE_FP32_POINTWISE,
    lift_mutable_buffers: bool = False,
    arg_input_binding_names: Any = None,
    kwarg_input_binding_names: Any = None,
    output_binding_names: Any = None,
    **kwargs: Any,
) -> bytes:
    """Convert an ExportedProgram to a serialized TensorRT engine

    Converts an ExportedProgram to a serialized TensorRT engine given a dictionary of conversion settings

    When ``lift_mutable_buffers=True``, any module buffer that the model mutates
    (a ``BUFFER_MUTATION`` in the EP's graph signature) is lifted from a baked-in
    constant to an engine *input binding*. The resulting engine has additional
    input bindings appended after the user-supplied inputs, in the order the
    buffers appear in the EP. The caller is responsible for threading those
    bindings at runtime — pass the current buffer values in on each call; the
    engine writes through the binding via aliased I/O so the buffer's storage
    is mutated in place. Use ``trt.ICudaEngine.get_aliased_input_tensor`` (or
    the metadata exposed by ``TRTEngine`` via ``aliased_io``) to discover
    which output binding aliases which input. The higher-level
    :func:`torch_tensorrt.dynamo.compile` does this lifting and threading
    automatically; this lower-level entry point exposes the same machinery
    for callers that want to manage the bindings themselves.

    Only writes the engine can alias in place are supported here. A mutation the
    engine cannot alias needs its new value copied back into the buffer after the
    call, and this entry point reports neither which output carries which buffer nor
    performs the copy, so it raises rather than returning an engine whose buffer
    would never update. Use :func:`torch_tensorrt.dynamo.compile` for those models.

    Arguments:
        exported_program (torch.export.ExportedProgram): Source module, running torch.export on a ``torch.nn.Module``
        inputs (Optional[Sequence[Sequence[Any]]]): List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type.

                .. code-block:: py

                    inputs=[
                        torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                        torch_tensorrt.Input(
                            min_shape=(1, 224, 224, 3),
                            opt_shape=(1, 512, 512, 3),
                            max_shape=(1, 1024, 1024, 3),
                            dtype=torch.int32
                            format=torch.channel_last
                        ), # Dynamic input shape for input #2
                        torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                    ]

    Keyword Arguments:
        arg_inputs (Optional[Sequence[Sequence[Any]]]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (Optional[dict[Any, Any]]): kwarg inputs to the module forward function.
        device (Union(torch_tensorrt.Device, torch.device, dict)): Target device for TensorRT engines to run on ::

            device=torch_tensorrt.Device("dla:1", allow_gpu_fallback=True)

        disable_tf32 (bool): Force FP32 layers to use traditional as FP32 format vs the default behavior of rounding the inputs to 10-bit mantissas before multiplying, but accumulates the sum using 23-bit mantissas. TF32 rounding can grow in FP32 computations that feed results back into themselves, such as recurrences or triangular solves; set this when such a model fails validation. Eager PyTorch results with ``torch.backends.cuda.matmul.allow_tf32`` do not predict the TF32 kernels TensorRT selects. Default is False (TF32 enabled).
        assume_dynamic_shape_support (bool): Setting this to true enables the converters work for both dynamic and static shapes. Default: False
        sparse_weights (bool): Enable sparsity for convolution and fully connected layers.
        engine_capability (torch_tensorrt.EngineCapability): Restrict kernel selection to safe gpu kernels or safe dla kernels
        num_avg_timing_iters (int): Number of averaging timing iterations used to select kernels
        workspace_size (int): Maximum size of workspace given to TensorRT
        dla_sram_size (int): Fast software managed RAM used by DLA to communicate within a layer.
        dla_local_dram_size (int): Host RAM used by DLA to share intermediate tensor data across operations
        dla_global_dram_size (int): Host RAM used by DLA to store weights and metadata for execution
        truncate_double (bool): Truncate weights provided in double (float64) to float32
        use_complex_decomposition (bool): Use PyTorch's upstream complex decomposition (requires torch>=2.14) instead of the legacy hand-rolled complex rewriter. Falls back to the legacy pass when unavailable.
        require_full_compilation (bool): Require modules to be compiled end to end or return an error as opposed to returning a hybrid graph where operations that cannot be run in TensorRT are run in PyTorch
        min_block_size (int): The minimum number of contiguous TensorRT convertible operations in order to run a set of operations in TensorRT
        torch_executed_ops (Optional[Collection[Target]]): Set of aten operators that must be run in PyTorch. An error will be thrown if this set is not empty but ``require_full_compilation`` is True. Listed operators are not decomposed first, so each runs whole in PyTorch. Entries must be ``OpOverload`` objects (``torch.ops.aten.relu.default``) or their fully qualified names (``"torch.ops.aten.relu.default"``) naming operators as they appear after lowering. Short names (``"aten.relu.default"``), overload packets (``torch.ops.aten.relu``) and operators removed by decompositions match nothing and are ignored without a warning.
        torch_executed_modules (Optional[Collection[str]]): Collection of modules that must be run in PyTorch. An error will be thrown if this collection is not empty but ``require_full_compilation`` is True
        pass_through_build_failures (bool): Error out if there are issues during compilation (only applicable to torch.compile workflows)
        max_aux_streams (Optional[int]): Maximum streams in the engine
        version_compatible (bool): Build the TensorRT engines compatible with future versions of TensorRT (Restrict to lean runtime operators to provide version forward compatibility for the engines)
        optimization_level: (Optional[int]): Setting a higher optimization level allows TensorRT to spend longer engine building time searching for more optimization options. The resulting engine may have better performance compared to an engine built with a lower optimization level. The default optimization level is 3. Valid values include integers from 0 to the maximum optimization level, which is currently 5. Setting it to be greater than the maximum level results in identical behavior to the maximum level.
        use_fast_partitioner: (bool): Use the adjacency based partitioning scheme instead of the global partitioner. Adjacency partitioning is faster but may not be optimal. Use the global paritioner (``False``) if looking for best performance
        enable_experimental_decompositions (bool): Use the full set of operator decompositions. These decompositions may not be tested but serve to make the graph easier to convert to TensorRT, potentially increasing the amount of graphs run in TensorRT.
        dryrun (bool): Toggle for "Dryrun" mode, running everything except conversion to TRT and logging outputs
        hardware_compatible (bool): Build the TensorRT engines compatible with GPU architectures other than that of the GPU on which the engine was built (currently works for NVIDIA Ampere and newer)
        target_compute_capabilities (Optional[List[Tuple[int, int]]]): Compute capabilities to build for, e.g. ``[(7, 5)]`` for Turing. Defaults to ``None``. The compilation then targets the current device, from ``torch.cuda.get_device_capability()``. TensorRT-RTX only. Drives both engine targeting and op partitioning, so ops unsupported on any listed target fall back to PyTorch.
        timing_cache_path (str): Path to the timing cache if it exists (or) where it will be saved after compilation. Not used for TensorRT-RTX.
        lazy_engine_init (bool): Defer setting up engines until the compilation of all engines is complete. Can allow larger models with multiple graph breaks to compile but can lead to oversubscription of GPU memory at runtime.
        cache_built_engines (bool): Whether to save the compiled TRT engines to storage
        reuse_cached_engines (bool): Whether to load the compiled TRT engines from storage
        engine_cache_dir (str): Directory to store the cached TRT engines
        engine_cache_size (int): Maximum hard-disk space (bytes) to use for the engine cache, default is 1GB. If the cache exceeds this size, the oldest engines will be removed by default
        custom_engine_cache (Optional[BaseEngineCache]): Engine cache instance to use for saving and loading engines. Users can provide their own engine cache by inheriting from BaseEngineCache. If used, engine_cache_dir and engine_cache_size will be ignored.
        use_fp32_acc (bool): Enable FP32 accumulation for FP16 matmul layers while retaining FP16
            inputs and outputs. When combined with ``decompose_attention=True``, the complete
            decomposed FP16 scaled dot product attention calculation runs in FP32 and only its
            final output is cast back to FP16. This option has no effect on FP32 or BF16 inputs.
        refit_identical_engine_weights (bool): Refit engines with identical weights. This is useful when the same model is compiled multiple times with different inputs and the weights are the same. This will save time by reusing the same engine for different inputs.
        strip_engine_weights (bool): Strip engine weights from the serialized engine. This is useful when the engine is to be deployed in an environment where the weights are not required.
        immutable_weights (bool): Build non-refittable engines. This is useful for some layers that are not refittable. If this argument is set to true, `strip_engine_weights` and `refit_identical_engine_weights` will be ignored.
        enable_weight_streaming (bool): Enable weight streaming.
        tiling_optimization_level (str): The optimization level of tiling strategies. A higher level allows TensorRT to spend more time searching for better tiling strategy. We currently support ["none", "fast", "moderate", "full"].
        l2_limit_for_tiling (int): The target L2 cache usage limit (in bytes) for tiling optimization (default is -1 which means no limit).
        offload_module_to_cpu (bool): Offload the module to CPU. This is useful when we need to minimize GPU memory usage.
        use_distributed_mode_trace (bool):  Using aot_autograd to trace the graph. This is enabled when DTensors or distributed tensors are present in distributed model.
        decompose_attention (bool): Whether to decompose attention layers into smaller operations
            instead of using the attention converters. When combined with ``use_fp32_acc=True``,
            decomposed FP16 attention keeps its intermediate calculation in FP32 and casts only
            the final output back to FP16.
        disabled_constant_fold_exclusions (Collection[str]): IDs of predefined
            Torch-TensorRT rules to disable. Rules are registered by lowering
            implementations and enabled by default; compilation users do not
            need to register them. Disabling a rule makes the nodes that only
            it matches foldable. Supported IDs: ``"attention_mask_arange"``,
            ``"scatter_add_positions"``.
            Default is empty.
        attn_bias_is_causal (Union[bool, str]): Which attn_bias of efficient SDPA to replace with TensorRT's built-in causal mask, which is faster and more accurate. True: a bias proven causal, one that depends on no graph input and holds 0 on and below the diagonal and -inf (or the dtype's lowest value) above, and also a bias that cannot be proven, such as one built from an input, with a dynamic sequence length, or from a module buffer under torch.compile; you assert that it is causal. "proven": only a bias proven causal, for models whose input-built masks may not be causal, such as masks with padding. A bias that is computed and found not causal is always kept. A mask longer than 4096, or one whose check fails, is not proven: True replaces it and "proven" keeps it. False: never replace. A replaced bias is not read again, so refitting the weights it came from does not change the engine. Default is True.
        fold_shared_kv_attention (bool): For attention where all query heads share one key/value head (multi-query attention), compute it against that one head instead of the copies that Hugging Face models make for each query head. TensorRT then runs two plain matrix products instead of its fused attention kernel, which can be faster or slower depending on the GPU, so measure it. In float16 the result can round differently; use_fp32_acc=True reduces that. Only static shapes are rewritten, and scaled_dot_product_attention also needs decompose_attention=True. Both preserved matmuls and the reshape/bmm form produced by AOT tracing under torch.compile are supported for repeat_kv style graphs. In the bmm form, broadcasting a single KV head with enable_gqa=True is not folded. Default is False.
        store_repeated_constants_once (bool): Store repeated constant data once, not once per copy. To do this, keep an expand or repeat of a constant out of constant folding when folding it would store over 1 MiB more. The engine then stores the small input once, and TensorRT makes the copies at run time. This shrinks engines that broadcast a constant over the batch, such as an attention mask or bias built from small tables. The size includes the clones, permutes, unsqueezes, expands, repeats and slices after the broadcast, since they only hand it on. Some broadcasts still fold. One that a matmul or a convolution reads folds, and so does the query, key or value of attention, because they run slower on a broadcast. One that a quantization op reads folds, because a kept int8 broadcast reaches it as int32, which TensorRT does not dequantize. So does one that a PT2E quantize or dequantize reads as its scale or zero point, which TensorRT needs as constants. One also folds when its reader has no other input that stays in the graph after folding (a graph input, for example), as with a cast, a reshape or a multiply by a number, because that reader would then run on every copy. With decompose_attention=True the attention mask usually folds for that reason, since the decomposition often inverts it or adds zeros to it first. A complex broadcast also folds when use_complex_decomposition is on, which is its default with PyTorch 2.14 or newer. A folded constant whose values repeat along a dimension, such as one of these broadcasts, is also stored as one slice along that dimension when that saves over 1 MiB, every reader is elementwise and gives an output of the same shape and strides from the slice, and the other inputs of those readers have static shapes. A refittable engine keeps the whole constant, since refitted weights may not repeat. Under torch.compile, weights and buffers are engine inputs, not constants, so this setting does not change their broadcasts. It can change speed either way, so measure it. Default is False.
        deduplicate_weights (bool): Add a weight that several layers read to the TensorRT network once instead of once per layer, and give the linear layers that share a weight one transposed copy of it. This cuts engine-build host memory for models that reuse weights, such as a denoising loop unrolled into one graph, most of all in float32 builds with disable_tf32=True and in refittable engines. TensorRT may pick other kernels, so results can round differently, and some models need more memory instead, so measure it. Default is False.
        fallback_pytorch_plugin_ops (bool): If True, skip converters that insert a TensorRT plugin that runs PyTorch (such as aten.index_put with accumulate=True, which uses Torch-TensorRT's ScatterAdd plugin, or a generated plugin without an AOT kernel), so the engine runs without PyTorch. This function builds one engine for the whole program, so an operator that only such a converter supports fails to convert. An accumulating aten.index_put with one 1-D index then uses TensorRT's ScatterElements plugin, which needs no PyTorch. This needs float32, float16, bfloat16, int32 or int64 data. The input and the values it receives (the input's shape with the indexed dimension set to the index length) must stay under 2**31 elements, so every dynamic size needs an upper bound in the exported program, such as torch.export.Dim(max=...), that keeps them there. Default is False.
        collapse_high_rank_permutes (bool): Rewrite chains over more than 8 dimensions, TensorRT's limit, as chains of at most 8 dimensions that give the same values: a reshape, permute, reshape chain as reshapes and permutes, and an unsqueeze, expand, reshape chain as a reshape and an expand on 3 dimensions. Window and patch layouts build such chains, such as neighborhood attention and the patches made by the Qwen2-VL and Qwen3-VL processors in transformers. From 5.8 on, the Qwen2-VL image processor builds the expand chain instead of the permute chain. These patches are in the graph only when the preprocessing is exported with the model. The rewrite is skipped when the permuted or repeated tensor does not have a static shape or has a size of 0, or when torch_executed_modules keeps the permute, or an op of an expand chain, in PyTorch. Every chain of one kind is skipped when torch_executed_ops lists one of its ops, and every chain when it lists a clone or a reshape. A chain is also skipped when anything but a reshape or a clone reads the permuted or repeated tensor, a graph output included, or anything but a reshape reads such a clone. A permute chain also needs the permute to be the only reader of the reshape before it. An expand chain also needs float32, float16, bfloat16, int32, int64, uint8 or bool data, the expand to be the only reader of the unsqueeze, to repeat the tensor only along the new dimension, and each reshape that reads it to have a static shape, and at most 8 dimensions after any permute rewrite. This function builds one engine, so without the rewrite such a chain makes the conversion fail. A large engine can need much more time and memory to build and to run, so measure it. Default is False.
        convert_antialiased_resize (Optional[bool]): Which antialiased resizes (F.interpolate with antialias=True) convert to TensorRT. None converts float32 bilinear downscales with at most 6 input pixels per output pixel along each axis (up to about 3x), except one that depends on another antialiased resize that converts with no convolution or torch.matmul between them, since TensorRT can fuse the two into one kernel that builds and runs slowly. It also does not convert a resize when its output, directly or through pointwise operations, is read by anything other than the graph output, a convolution, another resize of the same kind, a Linear over the channels after permute(0, 2, 3, 1) or a matrix multiply along the height that takes the resize after permute(0, 1, 3, 2) as its left operand, since TensorRT can fuse it into a matrix multiply along the width and round differently. It converts no upscales, nothing on TensorRT-RTX, in hardware-compatible, version-compatible or Windows cross-compiled engines, or with optimization_level, tiling_optimization_level, l2_limit_for_tiling, build_route, tune_build_routes or tune_build_route_file changed from their defaults, and nothing with TensorRT versions other than 11.5 or on GPUs other than those of compute capability 8.6, 8.7 and 9.0 (such as A10G, Jetson Orin and H100), where it logs that once. Its output matched PyTorch's CUDA kernel bit for bit on H100, A10G and Jetson AGX Orin. True converts every bilinear and bicubic resize, float64 ones only with truncate_double=True, and computes in float32. float32 inputs can then differ from PyTorch by a few float32 roundings, enough to change a value that is rounded to an integer afterwards, and float16 and bfloat16 inputs can differ at their own precision, since PyTorch's kernel rounds its weights and its first pass to the input dtype. False converts none. This function builds one engine, so a resize that is not converted makes the conversion fail. Only static input and output heights and widths and floating-point inputs are converted. Some sizes run slower than in PyTorch, so measure it. Default is None.
        grouped_mm_kernel (bool): Run aten._grouped_mm with the grouped GEMM kernel where it applies (see compile). This function builds one engine, so an op with a dynamic row count that the kernel declines makes the conversion fail. Default is False.
        replace_interleave_stack_with_cat (bool): Write a stack whose only user is a reshape that merges the new axis into a neighbor axis, as in torch.stack([even, odd], dim=3).flatten(2, 3) for a 2x upsample, as a concatenation of unsqueezed inputs. This can make large, image-sized interleaves faster on GPUs where TensorRT fuses the region around them, but slower where TensorRT runs them as separate layers and adds copies, so measure it. Only programs from torch.export are rewritten, not torch.compile graphs. Default is False.
        use_fp32_pointwise (bool): Compute chains of common 16-bit pointwise ops and reductions inside each TensorRT engine in float32, and round a value to 16 bits only where it leaves such a chain. This can make results closer to a float32 run, but can cost run time and memory; see the CompilationSettings Reference in the user guide. Default is False.
        **kwargs: Any,
    Returns:
        bytes: Serialized TensorRT engine, can either be saved to a file or deserialized via TensorRT APIs
    Raises:
        RuntimeError: if ``lift_mutable_buffers=True`` and the model mutates a buffer
            the engine cannot alias in place, or if a write predicted to be aliased is
            absent from the built engine's ``aliased_io``. Either way the buffer would
            silently never update.
    """

    validate_compiler_kwargs(kwargs, convert_exported_program_to_serialized_trt_engine)

    if refit_identical_engine_weights:
        if immutable_weights:
            raise ValueError(
                "`immutable_weights` must be False when `refit_identical_engine_weights` is True."
            )

    engine_capability = EngineCapability._from(engine_capability)

    if use_fp32_acc:
        logger.debug(
            "FP32 accumulation for FP16 matmul layers is enabled. If "
            "decompose_attention is also enabled, the complete decomposed FP16 "
            "scaled dot product attention calculation runs in FP32 and only its "
            "final output is cast back to FP16. This option has no effect on FP32 "
            "or BF16 inputs."
        )

    # Aliasing inputs to arg_inputs for better understanding
    if arg_inputs is None and kwarg_inputs is None and inputs is None:
        raise AssertionError(
            "'arg_inputs', 'kwarg_inputs' and 'inputs' should not all be None."
        )

    elif arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )

    arg_inputs = inputs if inputs is not None else arg_inputs

    if kwarg_inputs is None:
        kwarg_inputs = {}

    if not isinstance(arg_inputs, collections.abc.Sequence):
        arg_inputs = [arg_inputs]  # type: ignore

    # Prepare torch_trt inputs
    trt_arg_inputs: Sequence[Input] = prepare_inputs(
        arg_inputs, disable_memory_format_check=True
    )
    trt_kwarg_inputs: Optional[dict[str, Any]] = prepare_inputs(
        kwarg_inputs, disable_memory_format_check=True
    )
    device = to_torch_tensorrt_device(device)

    engine_cache = None
    if cache_built_engines or reuse_cached_engines:
        engine_cache = (
            custom_engine_cache
            if custom_engine_cache is not None
            else DiskEngineCache(engine_cache_dir, engine_cache_size)
        )

    compilation_options = {
        "device": device,
        "assume_dynamic_shape_support": assume_dynamic_shape_support,
        "workspace_size": workspace_size,
        "min_block_size": min_block_size,
        "torch_executed_ops": (
            torch_executed_ops if torch_executed_ops is not None else set()
        ),
        "torch_executed_modules": (
            torch_executed_modules if torch_executed_modules is not None else set()
        ),
        "pass_through_build_failures": pass_through_build_failures,
        "max_aux_streams": max_aux_streams,
        "version_compatible": version_compatible,
        "optimization_level": optimization_level,
        "truncate_double": truncate_double,
        "use_complex_decomposition": use_complex_decomposition,
        "use_fast_partitioner": use_fast_partitioner,
        "num_avg_timing_iters": num_avg_timing_iters,
        "enable_experimental_decompositions": enable_experimental_decompositions,
        "require_full_compilation": require_full_compilation,
        "disable_tf32": disable_tf32,
        "sparse_weights": sparse_weights,
        "engine_capability": engine_capability,
        "dla_sram_size": dla_sram_size,
        "dla_local_dram_size": dla_local_dram_size,
        "dla_global_dram_size": dla_global_dram_size,
        "dryrun": dryrun,
        "hardware_compatible": hardware_compatible,
        "target_compute_capabilities": target_compute_capabilities,
        "timing_cache_path": timing_cache_path,
        "lazy_engine_init": lazy_engine_init,
        "cache_built_engines": cache_built_engines,
        "reuse_cached_engines": reuse_cached_engines,
        "use_fp32_acc": use_fp32_acc,
        "refit_identical_engine_weights": refit_identical_engine_weights,
        "strip_engine_weights": strip_engine_weights,
        "immutable_weights": immutable_weights,
        "enable_cross_compile_for_windows": False,
        "enable_weight_streaming": enable_weight_streaming,
        "tiling_optimization_level": tiling_optimization_level,
        "l2_limit_for_tiling": l2_limit_for_tiling,
        "offload_module_to_cpu": offload_module_to_cpu,
        "use_distributed_mode_trace": use_distributed_mode_trace,
        "decompose_attention": decompose_attention,
        "disabled_constant_fold_exclusions": disabled_constant_fold_exclusions,
        "attn_bias_is_causal": attn_bias_is_causal,
        "fold_shared_kv_attention": fold_shared_kv_attention,
        "store_repeated_constants_once": store_repeated_constants_once,
        "deduplicate_weights": deduplicate_weights,
        "fallback_pytorch_plugin_ops": fallback_pytorch_plugin_ops,
        "collapse_high_rank_permutes": collapse_high_rank_permutes,
        "convert_antialiased_resize": convert_antialiased_resize,
        "grouped_mm_kernel": grouped_mm_kernel,
        "replace_interleave_stack_with_cat": replace_interleave_stack_with_cat,
        "use_fp32_pointwise": use_fp32_pointwise,
    }

    settings = CompilationSettings(**compilation_options)
    logger.info("Compilation Settings: %s\n", settings)
    from torch_tensorrt.dynamo.region_compilation._capture import reject_region_capture

    reject_region_capture(exported_program, "serialized-engine-only output")
    exported_program = pre_export_lowering(exported_program, settings)
    exported_program = maybe_run_decompositions(exported_program, settings)
    exported_program = remove_alias_from_exported_program(exported_program)

    gm = exported_program.module()
    # Move the weights in the state_dict to CPU
    logger.debug("Input graph: " + str(gm.graph))

    # compile() refuses input specs that do not fit the exported program. They only
    # warn here, since some graphs work with them.
    _build_user_symbol_bounds(
        gm,
        trt_arg_inputs,
        trt_kwarg_inputs or {},
        exported_program.graph_signature,
        engine_follows_export=False,
    )

    # Optional: lift mutated module buffers from get_attr to placeholder so the
    # engine treats them as input bindings (enabling KV-cache aliasing for
    # module-held caches). The caller is responsible for threading the
    # resulting bindings at runtime — they are appended after the user inputs
    # in the order returned here.
    lifted_buffers: List[Tuple[str, str, torch.Tensor]] = []
    predicted_kv_bindings: List[str] = []
    if lift_mutable_buffers:
        gm, lifted_buffers = lift_mutated_buffers(gm, settings)
        # Read before lowering: `gm` is replaced below and the meta does not follow it.
        predicted_kv_bindings = gm.meta.get("_predicted_kv_bindings", [])
        # A write the engine cannot alias in place is classified as copy-back: its
        # new value is appended as an extra engine output, and whatever loads the
        # serialized program copies that output into the buffer afterwards. This
        # entry point returns engine bytes and no program, so it neither reports
        # which output carries which buffer nor gives the copy anywhere to be
        # declared, and the caller has no way to complete it.
        copyback_buffers = gm.meta.get("_copyback_mutation_buffers", [])
        if copyback_buffers:
            raise RuntimeError(
                "convert_exported_program_to_serialized_trt_engine cannot express the "
                f"write-back for mutable buffer(s) {copyback_buffers}: the engine "
                "cannot alias them in place, so the buffers would never update. Use "
                "torch_tensorrt.dynamo.compile and save the result, which declares "
                "the buffer mutation for the runtime to apply."
            )
        if lifted_buffers:
            buffer_tensors = [t for _, _, t in lifted_buffers]
            buffer_inputs = prepare_inputs(buffer_tensors)
            trt_arg_inputs = list(trt_arg_inputs) + list(buffer_inputs)
            logger.info(
                "lift_mutable_buffers=True: lifted %d buffer(s) into engine "
                "inputs (appended after user inputs): %s",
                len(lifted_buffers),
                [b for _, b, _ in lifted_buffers],
            )

    # Apply lowering on the graph module
    gm = post_lowering(gm, settings)
    logger.debug("Lowered Input graph: " + str(gm.graph))

    # Move the weights in the state_dict to CPU
    if offload_module_to_cpu:
        deallocate_module(exported_program.module())
        logger.info(
            "The PyTorch model was moved to the CPU to allocate all GPU memory to TensorRT. To retain the model on the GPU, set offload_module_to_cpu=False"
        )
    else:
        remaining_memory, total_memory = torch.cuda.mem_get_info()
        if remaining_memory < total_memory // 2:
            logger.warning(
                "Remaining GPU memory may not be enough to compile the TensorRT engine for this model resulting in an OOM error, Consider setting offload_module_to_cpu=True"
            )

    if trt_kwarg_inputs is None:
        trt_kwarg_inputs = {}

    flattened_input_list = get_flat_args_with_check(
        exported_program, list(trt_arg_inputs), trt_kwarg_inputs
    )[0]

    # Validate user-provided pytree-shaped binding names against the
    # exported program's args / kwargs / output specs.  The shape of these
    # kwargs mirrors arg_inputs / kwarg_inputs: caller passes a pytree of
    # strings in the same shape as the values it would pass at runtime.
    # Spec / typing / duplicate errors fire here before any TRT work.
    args_spec, kwargs_spec, out_spec = _binding_name_specs(exported_program)
    arg_names = _resolve_pytree_binding_names(
        arg_input_binding_names, role="arg_input", expected_spec=args_spec
    )
    kwarg_names = _resolve_pytree_binding_names(
        kwarg_input_binding_names, role="kwarg_input", expected_spec=kwargs_spec
    )
    # FX flattens placeholders in (args, kwargs) order — concatenate the
    # two resolved lists in the same order to get the positional input list.
    if arg_names is None and kwarg_names is None:
        flat_input_names: Optional[List[str]] = None
    else:
        flat_input_names = list(arg_names or []) + list(kwarg_names or [])

    flat_output_names = _resolve_pytree_binding_names(
        output_binding_names, role="output", expected_spec=out_spec
    )

    if flat_input_names is not None:
        if len(set(flat_input_names)) != len(flat_input_names):
            raise BindingNameMismatchError(
                role="input",
                expected_spec=None,
                provided=flat_input_names,
                reason="duplicate",
            )
    if flat_input_names is not None and flat_output_names is not None:
        overlap = set(flat_input_names) & set(flat_output_names)
        if overlap:
            raise BindingNameMismatchError(
                role="input",
                expected_spec=None,
                provided=sorted(overlap),
                reason="overlap",
            )

    try:
        interpreter_result = interpret_module_to_result(
            gm,
            inputs=flattened_input_list,
            settings=settings,
            engine_cache=engine_cache,
            input_binding_names=flat_input_names,
            output_binding_names=flat_output_names,
        )
    except UnsupportedOperatorException as e:
        logger.error(
            f"Conversion of module {gm} not currently fully supported or convertible!",
            exc_info=True,
        )
        raise UnsupportedOperatorException(
            f"Conversion of module {gm} not currently fully supported or convertible!"
        ) from e
    except Exception as e:
        logger.error(
            f"While interpreting the module got an error: {e}",
            exc_info=True,
        )
        raise RuntimeError(f"While interpreting the module got an error: {e}") from e

    assert_predicted_kv_aliased(
        aliased_input_bindings([interpreter_result.aliased_io]),
        predicted_kv_bindings,
        settings,
    )

    serialized_engine: bytes = bytes(interpreter_result.serialized_engine)
    return serialized_engine


@needs_cross_compile  # type: ignore[misc]
def save_cross_compiled_exported_program(
    gm: torch.fx.GraphModule,
    file_path: str,
) -> None:
    """
    Save cross compiled exported program to disk.

    Arguments:
        module (torch.fx.GraphModule): Cross compiled Torch-TensorRT module
        file_path (str): the file path where the exported program will be saved to disk
    """
    if not file_path:
        raise ValueError("File path cannot be empty. Please provide a valid file path")

    from torch_tensorrt.dynamo._exporter import export

    exp_program = export(gm, cross_compile_module=True)
    torch.export.save(exp_program, file_path)
    logger.debug(f"successfully saved the module for windows at {file_path}")


def load_cross_compiled_exported_program(file_path: str = "") -> Any:
    """
    Load an ExportedProgram file in Windows which was previously cross compiled in Linux

    Arguments:
        file_path (str): Path to file on the disk

    Raises:
        ValueError: If the api is not called in windows or there is no file or the file is a valid ExportedProgram file
    """
    if not file_path:
        raise ValueError("File path cannot be empty. Please provide a valid file path")

    if platform.system() != "Windows" or platform.machine() != "AMD64":
        raise ValueError(
            "cross runtime compiled model for windows can only be loaded in Windows system"
        )

    try:
        logger.debug(f"Loading the provided file {file_path} using torch.export.load()")
        exp_program = torch.export.load(file_path)
    except Exception as e:
        logger.info(
            f"Loading the provided file {file_path} via torch.export.load() failed with the following error: {e}",
            exc_info=True,
        )
        raise ValueError(
            f"cross_load the file {file_path} doesn't correspond to a valid ExportedProgram. Please verify the file path."
        )

    return replace_execute_engine_no_op_node(exp_program)
