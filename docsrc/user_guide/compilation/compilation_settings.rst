.. _compilation_settings:

CompilationSettings Reference
==============================

``CompilationSettings`` is the single dataclass that controls every aspect of Torch-TensorRT
Dynamo compilation. It is passed (directly or via keyword arguments) to
:func:`torch_tensorrt.dynamo.compile`, :func:`torch_tensorrt.compile`, and
:func:`torch.compile` with ``backend="tensorrt"``.

.. code-block:: python

    import torch
    import torch_tensorrt

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        min_block_size=3,
        optimization_level=4,
    )

All parameters have sensible defaults. Change only what you need.

----

Core Parameters
---------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``min_block_size``
     - ``5``
     - Minimum number of consecutive TRT-capable operators required to form a TRT
       engine block. Subgraphs smaller than this are merged back into PyTorch. Lower
       values increase TRT coverage but may add engine-launch overhead for tiny blocks.
       Use :ref:`dryrun mode <dryrun>` to find the sweet spot.
   * - ``torch_executed_ops``
     - ``set()``
     - Force specific ``torch.ops`` targets to run in PyTorch regardless of converter
       support. Example: ``{torch.ops.aten.add.Tensor}`` to keep all adds in PyTorch.
   * - ``require_full_compilation``
     - ``False``
     - Raise an error if any node cannot be placed in TensorRT. Useful for CI
       correctness gates on models that are known to be fully TRT-compatible.
   * - ``device``
     - current CUDA device
     - :class:`torch_tensorrt.Device` specifying the GPU to compile for.
   * - ``pass_through_build_failures``
     - ``False``
     - When ``True``, TRT engine build errors raise exceptions rather than fall back to PyTorch.
       Useful during development when some subgraphs are not yet fully convertible.

----

Optimization Tuning
-------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``optimization_level``
     - ``None`` (TRT default = 3)
     - Integer 0–5. Higher levels let TRT spend more time searching for faster kernels
       at the cost of longer compile time. 0 = fastest build, 5 = best runtime
       performance. TRT's built-in default (3) is a good balance for most workloads.
   * - ``workspace_size``
     - ``0`` (TRT default)
     - Maximum GPU memory (bytes) TRT may allocate as scratch space during engine build.
       ``0`` means TRT picks a size automatically. Increase if you see workspace-related
       build warnings on large models.
   * - ``num_avg_timing_iters``
     - ``1``
     - Number of iterations used to time and select kernels during the build phase.
       Higher values reduce timing noise and can improve kernel selection on NUMA or
       shared-GPU environments, at the cost of longer compile time.
   * - ``max_aux_streams``
     - ``None`` (TRT default)
     - Maximum number of auxiliary CUDA streams TRT may use per engine for concurrent
       layer execution. ``None`` lets TRT decide. Set to ``0`` to disable auxiliary
       streams and run all layers on the main stream.
   * - ``tiling_optimization_level``
     - ``"none"``
     - Controls how aggressively TRT searches for tiling strategies. Options:
       ``"none"`` (no tiling search), ``"fast"`` (quick scan), ``"moderate"``,
       ``"full"`` (exhaustive search — best performance but slowest compile). Tiling
       can substantially improve throughput for convolution-heavy models.
   * - ``l2_limit_for_tiling``
     - ``-1`` (no limit)
     - Target L2 cache usage limit in bytes for tiling optimization. Use when you want
       tiling kernels to fit within a specific L2 budget (e.g., on multi-tenant GPUs).
       ``-1`` disables the constraint.
   * - ``sparse_weights``
     - ``False``
     - Allow TRT to use sparse-weight kernels for qualified layers. Requires 2:4
       structured sparsity in the model weights. Can provide significant throughput
       improvements on Ampere+ GPUs with sparse weights.
   * - ``disable_tf32``
     - ``False``
     - Disable TensorFloat-32 (TF32) accumulation. TF32 is enabled by default on
       Ampere and newer GPUs and provides FP32-range with FP16-speed for matmul/conv.
       Disable only when you need strict IEEE FP32 semantics.
   * - ``attn_bias_is_causal``
     - ``True``
     - Which attn_bias of efficient SDPA to replace with TensorRT's built-in causal
       mask, which is faster and more accurate. ``True``: a bias proven causal, one
       that depends on no graph input and holds 0 on and below the diagonal and -inf
       (or the dtype's lowest value) above, and also a bias that cannot be proven,
       such as one built from an input, with a dynamic sequence length, or from a
       module buffer under ``torch.compile``; you assert that it is causal.
       ``"proven"``: only a bias proven causal, for models whose input-built masks
       may not be causal, such as masks with padding. A bias that is computed and
       found not causal is always kept. A mask longer than 4096, or one whose check
       fails, is not proven: ``True`` replaces it and ``"proven"`` keeps it.
       ``False``: never replace. A replaced bias is not read again, so refitting the
       weights it came from does not change the engine.

----

Precision and Typing
---------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``truncate_double``
     - ``False``
     - Automatically truncate ``float64`` (double) inputs and weights to ``float32``
       before passing to TRT. TRT does not natively support float64; enable this to
       compile models that use double without changing the model code.
   * - ``use_fp32_acc``
     - ``False``
     - Use FP32 accumulation for FP16 matmul layers while retaining FP16 inputs and
       outputs. When combined with ``decompose_attention=True``, the complete
       decomposed FP16 scaled dot product attention calculation runs in FP32 and only
       its final output is cast back to FP16. This option has no effect on FP32 or
       BF16 inputs and may increase memory use or reduce throughput.
   * - ``use_fp32_pointwise``
     - ``False``
     - Compute chains of FP16 and BF16 pointwise ops and reductions, such as residual
       adds, an RMSNorm or a GELU, in FP32 inside each TensorRT engine, and round to 16
       bits only where a value leaves the chain. Views such as a reshape, a permute, a
       slice or an expand, concatenations and casts are part of a chain. A split or a
       chunk, a matrix multiply, a softmax, a reduction given its own ``dtype`` or any
       other op ends it. Values computed only from constants, such as the weights of an
       exported program, are folded before this setting applies, in their 16-bit dtype,
       so there ``1 + weight`` in an RMSNorm is still rounded to 16 bits. Casts between
       FP16 and BF16, and casts from int16, int32 or int64 to FP16 or BF16, keep their
       rounding, also through FP32 or FP64, views, splits, copies, a concatenation of
       one tensor and a multiply or divide by the number 1. Through other ops that do
       nothing, such as a repeat by 1, a roll by 0 or a multiply by a constant tensor of
       ones, that rounding can still be lost. A cast to 16 bits of a value from outside
       the chain keeps its rounding. A chain that casts to 16 bits, and whose 16-bit
       inputs, if it has any, all come from such casts, is left as written, as in fake
       quantization. In other chains, a cast to 16 bits of a value that FP32 math in the
       chain computes is computed in FP32 with the rest of the chain, so its rounding is
       lost. Code that runs in PyTorch is not changed. With ``use_fp32_acc``, an FP16
       matrix multiply still rounds its result to FP16. Results are usually closer to an
       FP32 run, but run time and memory can grow (a decomposed attention casts its
       whole score matrix, and a BF16 weight can be stored in FP32), so measure it.

----

Autocast (Automatic Mixed Precision)
--------------------------------------

Autocast is an alternative to manually setting layer precisions a model. It analyses the graph and
selectively lowers eligible operations to a reduced precision, skipping nodes that are
numerically sensitive. Enable it with ``enable_autocast=True``.

.. note::

   Strong typing (explicit typing) is always enabled in the Dynamo path.

.. code-block:: python

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={torch.ops.aten.softmax.int},
        autocast_max_output_threshold=1024.0,
        autocast_calibration_dataloader=calibration_dataloader,
    )

.. list-table::
   :widths: 30 12 58
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``enable_autocast``
     - ``False``
     - Enable graph-aware automatic mixed precision. Analyses op outputs and reduction
       depths to assign each node to FP32 or low precision. An op that reads a floating
       point weight or a number that becomes ``inf`` in the low precision type, such as
       a BatchNorm running variance of ``1e6`` in ``torch.float16``, stays in FP32.
       This needs no calibration data. Numbers inside a ``torch.no_grad()`` block,
       weights that such a block reads when it writes in place, and the other cases in
       :ref:`autocast_design` are not covered yet. Refit cannot change these
       precisions, so it raises a ``RuntimeError`` when new weights need more ops in
       FP32, or when an op kept for its constants is gone from the new graph; compile
       the model again then. An engine saved by an earlier version kept no ops in FP32
       for their constants, so it must be compiled again to refit when its new
       weights or the numbers in its graph become ``inf`` in the low precision type.
   * - ``autocast_low_precision_type``
     - ``None``
     - The reduced precision to cast down to. Supported: ``torch.float16``,
       ``torch.bfloat16``. ``None`` disables actual casting (no-op even if
       ``enable_autocast=True``).
   * - ``autocast_excluded_nodes``
     - ``set()``
     - Set of **regex patterns** matched against the path of the module that owns each
       node, such as ``block.norm``. The ops of modules whose paths match any pattern
       are kept in FP32. Example: ``{".*norm$"}`` keeps the ops of every module whose
       name ends in ``norm`` in FP32.
   * - ``autocast_excluded_node_names``
     - ``set()``
     - Set of **regex patterns** matched against the names of the nodes in the exported
       graph, such as ``layer_norm_1``. Nodes whose names match any pattern are kept in
       FP32. This can pick out an op that shares its module with others. Example:
       ``{".*layer_norm.*"}`` keeps all LayerNorm ops in FP32. A pattern matches from
       the start of a name, so ``{"layer_norm_1$"}`` keeps ``layer_norm_1`` and not
       ``layer_norm_10``.
   * - ``autocast_excluded_ops``
     - ``set()``
     - Set of ``torch.ops`` targets always kept in FP32 regardless of other autocast
       decisions. Example: ``{torch.ops.aten.softmax.int}``. A ``type_as`` that changes
       the dtype becomes ``aten.to.other``, and either target matches it.
   * - ``autocast_max_output_threshold``
     - ``512.0``
     - Nodes whose outputs exceed this absolute value are kept in FP32. Guards against
       overflow in activations with large dynamic range (e.g., unnormalized logits).
       Needs ``autocast_calibration_dataloader``; without it this rule is skipped.
   * - ``autocast_max_depth_of_reduction``
     - ``None`` (∞)
     - Maximum reduction depth allowed in low precision. Reduction depth measures how
       many reduction operations (sum, mean, etc.) feed into a node. Nodes with higher
       depth are kept in FP32 to prevent error accumulation. ``None`` means no limit.
       Needs ``autocast_calibration_dataloader``; without it this rule is skipped.
   * - ``autocast_calibration_dataloader``
     - ``None``
     - A ``torch.utils.data.DataLoader`` used to calibrate output statistics (e.g.,
       absolute max values) for each node. The autocast pass runs the model on this
       data to check ``autocast_max_output_threshold`` and
       ``autocast_max_depth_of_reduction``. Without it, both rules are skipped.
   * - ``autocast_model_regions``
     - ``"keep"``
     - What autocast does with the regions the model itself runs under
       ``torch.autocast``. ``"keep"`` builds them with the precisions that PyTorch
       autocast gives them. ``"reclassify"`` removes their autocast, so that the rules,
       exclusions and calibration above choose the precision of every op in them too.
       This can be faster, for example when PyTorch autocast keeps a LayerNorm or a
       softmax in FP32, but it overrides a choice of the model author, so check the
       accuracy. Regions with ``enabled=False``, which a model uses to keep ops in FP32,
       keep their autocast. ``"reclassify_all"`` removes theirs too, so that autocast can
       also run those ops in low precision, and the exclusions and calibration above
       choose which of them stay in FP32. ``"reclassify_all"`` does not tell apart a
       region that keeps ops in FP32 for correctness, such as rotary embeddings, and
       calibration may not catch one either, so add the path of the module that runs
       such a region, as ``named_modules()`` gives it, to ``autocast_excluded_nodes``
       as a full match, such as ``^rotary$``. That keeps the ops the module runs
       directly in FP32, but not those of its submodules, so it works best when the
       region is the whole ``forward`` of a module. Without the ``$``, the pattern
       also matches its submodules and any other module whose path starts the same
       way.
       With ``"reclassify"`` or ``"reclassify_all"``, regions whose values inlining
       would change, such as one that writes into a buffer in place, regions inside a
       ``torch.no_grad()`` block when the model is exported with grad mode on, and
       regions nested in a region that keeps its autocast, keep their autocast.
       Exported under ``torch.no_grad()``, the block leaves nothing in the graph.
       ``autocast_excluded_node_names`` also matches the names that ops have in the
       regions. A write into the output of a region, made after the region, can still
       be lost when the rules give the op that writes, or a view it writes through, a
       dtype other than the dtype of that output, as with ``bfloat16`` regions and
       ``autocast_low_precision_type=torch.float16``. This also happens with
       ``"keep"``. In a program loaded with ``torch.export.load``, the other two
       values can also lose a write made in a region or after it, outside a
       ``torch.no_grad()`` block, when it goes through an op that returns a view of
       its input though its schema does not say so: ``unsafe_split``, or an eval
       ``dropout``, ``type_as``, ``einsum``, ``broadcast_tensors`` or a similar op
       of a tensor with a data-dependent size or of tensors in different floating
       point dtypes.
       Autocast logs, at INFO level, some of the regions that another value of
       ``autocast_model_regions`` could let it choose in: under ``"keep"``, regions
       with ``enabled=False`` or in a dtype other than ``autocast_low_precision_type``,
       and under ``"reclassify"``, regions with ``enabled=False`` and those nested in
       them, where one in another dtype logs as a warning. ``"reclassify_all"`` logs
       nothing. Regions inside a ``torch.no_grad()`` block do not count.
   * - ``autocast_model_casts``
     - ``"keep"``
     - What autocast does with the casts to FP32 that the model itself writes with a dtype,
       such as ``x.float()`` or ``x.to(torch.float32)``. ``"keep"`` keeps them. An op that
       autocast runs in the low precision type still casts its inputs to that type, so such
       a cast between two of those ops becomes a round trip, for example float16 to FP32 and
       back. ``"reclassify"`` removes these round trips from the graph: a cast that autocast
       runs in the low precision type, and whose users all cast their input to that type
       too, keeps the dtype of its input. This makes the graph and the TensorRT network
       smaller, but it is not expected to make the engine faster, since TensorRT already
       removes most of these round trips. With ``autocast_model_regions="reclassify"``
       or ``"reclassify_all"`` this also covers the casts that inlining adds at the boundary
       of a region. A reclassified ``to()`` cast that changed the dtype when traced keeps
       ``copy=True``, so it still makes the copy it made then. Other casts still cast to
       FP32: an excluded cast, one with a user in FP32, one with a user given a dtype such
       as ``sum(dtype=torch.float32)`` or that makes only integer or complex values such as
       ``argmax``, and one that makes an output of the model. A cast from float16 or
       bfloat16 to FP32 is exact, so the values match ``"keep"``, except where an op writes
       in place. In an FP32 model, ``x.float()`` returns ``x`` itself, so a write into it
       also changes ``x``. ``"keep"`` gets that wrong once autocast gives ``x`` the low
       precision type, since the cast then copies, and ``"reclassify"`` gets it right when
       it removes the cast. When it leaves such a cast and an op writes in place into ``x``
       or a view of it after the cast, ``x``, its views and its in-place ops stay in FP32,
       so the op that makes ``x`` runs in FP32. This does not cover a cast of a piece of
       ``split``, ``chunk`` or ``unbind``, or of the result of an op such as dropout in eval
       mode or ``atleast_1d``. A write into a cast that copied, read through a view of the
       cast, can also give other values than ``"keep"``, where ``"reclassify"`` matches
       PyTorch. To keep an op in FP32, exclude the op, not the cast. ``x.to(y)`` is such
       a cast too, since export gives it the dtype of ``y``. A ``type_as`` is not: autocast
       chooses its precision as for other ops.

----

Weight Management
-----------------

These settings control how TRT engines store and manage weights. They primarily affect
serialized engine size and whether the engine can be refitted without recompilation.

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``immutable_weights``
     - ``True``
     - Build non-refittable engines. When ``True``, TRT can apply more aggressive
       weight-fusing optimizations but the engine cannot be updated via
       :func:`~torch_tensorrt.dynamo.refit_module_weights`. Set to ``False`` if you
       plan to do weight updates (e.g., LoRA, fine-tuning).
   * - ``refit_identical_engine_weights``
     - ``False``
     - When multiple subgraphs share identical weight tensors (e.g., weight-tied
       language models), refit all engines with the same weights in a single pass.
       Requires ``immutable_weights=False``.
   * - ``strip_engine_weights``
     - ``False``
     - Serialize engines without weight data. Produces smaller engine files; weights
       must be refitted before the engine can run. Useful for distributing
       architecture-only engine blueprints. On TRT ≥ 10.14 this is handled
       automatically via TRT's ``INCLUDE_REFIT`` serialization flag.
   * - ``enable_weight_streaming``
     - ``False``
     - Enable TRT weight streaming for engines whose weights exceed GPU memory.
       Weights are streamed from host memory during inference. Requires TRT support
       and is typically used for very large models.

----

Hardware Compatibility
-----------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``version_compatible``
     - ``False``
     - Build engines that can run on a newer TRT version than the one used to compile
       them (forward ABI compatibility). Disables some runtime optimizations; use when
       you need to ship engine files that may be loaded by a future TRT version.
   * - ``hardware_compatible``
     - ``False``
     - Build engines compatible with GPU architectures other than the compilation GPU.
       Currently supports NVIDIA Ampere and newer. Useful for compiling on one GPU SKU
       and deploying on another within the same generation.
   * - ``engine_capability``
     - ``STANDARD``
     - Restrict kernel selection to safe GPU kernels (``SAFETY``) or safe DLA kernels
       (``DLA_STANDALONE``). Use ``STANDARD`` for normal inference workloads.

To build Windows-deployable engines on Linux, use the dedicated
:func:`torch_tensorrt.dynamo.cross_compile_for_windows` API.

----

Memory and Resource Management
--------------------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``enable_resource_partitioning``
     - ``False``
     - Split oversized TRT subgraphs into engines of a bounded size, built one after
       another, to limit host memory during the build. The size is derived from
       ``cpu_memory_budget``, or set directly with ``max_partition_size``.
       Prevents OOM errors on large models at the cost of more engines. See
       :ref:`partitioning` for details.
   * - ``cpu_memory_budget``
     - ``None``
     - Host memory budget in bytes for the build, used by resource partitioning: each
       engine gets ``(cpu_memory_budget - process RSS) / 4``. ``None`` uses available
       system memory / 4 (reported by ``psutil``).
   * - ``max_partition_size``
     - ``None``
     - Weight bytes per engine for resource partitioning: a finer control than
       ``cpu_memory_budget``, which it replaces, so the two can't both be set. The split
       then depends only on the model and this size, so it is the same on every run.
       Setting it turns resource partitioning on.
   * - ``offload_module_to_cpu``
     - ``False``
     - Move the model weights to CPU RAM before compilation to reduce GPU memory
       pressure during the build phase. Weights are loaded back to GPU at runtime.
   * - ``dynamically_allocate_resources``
     - ``False``
     - Let TRT dynamically allocate memory for intermediate tensors at runtime rather
       than pre-allocating. Can reduce peak memory footprint at a small runtime cost.
   * - ``deduplicate_weights``
     - ``False``
     - Add a weight that several layers read to the TRT network once instead of once
       per layer, and give the linear layers that share a weight one transposed copy
       of it. This cuts engine-build host memory for models that reuse weights, such
       as a denoising loop unrolled into one graph, most of all in FP32 builds with
       ``disable_tf32=True`` and in refittable engines. TRT may pick other kernels, so
       results can round differently, and some models need more memory instead, so
       measure it. Under ``torch.compile`` the weights are engine inputs, not
       constants, so they are not shared.

----

Graph Partitioning
-------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``use_fast_partitioner``
     - ``True``
     - Use the adjacency (``fast_partition``) partitioner. Set to ``False`` to use the
       globally-optimal ``global_partition`` which minimizes engine count but is slower
       to compile. See :ref:`partitioning`.
   * - ``assume_dynamic_shape_support``
     - ``False``
     - Skip per-converter dynamic shape checks; treat all converters as dynamic-capable.
       Use when you have already validated all your ops with dynamic shapes and want
       to skip the safety gate.
   * - ``enable_experimental_decompositions``
     - ``False``
     - Enable the full set of core ATen decompositions instead of the curated subset.
       May expose more ops to TRT conversion at the cost of potential numerical
       differences.
   * - ``use_distributed_mode_trace``
     - ``False``
     - Use ``aot_autograd`` for tracing instead of the default path. Required when the
       model contains ``DTensor`` or other distributed tensors.
   * - ``decompose_attention``
     - ``False``
     - Decompose attention layers into smaller operations instead of using the attention
       converters. When combined with ``use_fp32_acc=True``, decomposed FP16 attention
       keeps its intermediate calculation in FP32 and casts only the final output back
       to FP16.
   * - ``fold_shared_kv_attention``
     - ``False``
     - For attention where all query heads share one key/value head (multi-query
       attention), compute it against that one head instead of the copies that
       Hugging Face models make for each query head. TensorRT then runs two plain
       matrix products instead of its fused attention kernel. This can be faster or
       slower depending on the GPU, so measure it. In FP16 the result can round
       differently; ``use_fp32_acc=True`` reduces that. Only static shapes are
       rewritten, and ``scaled_dot_product_attention`` also needs
       ``decompose_attention=True``. Both preserved matmuls and the reshape/``bmm``
       form produced by AOT tracing under ``torch.compile`` are supported for
       ``repeat_kv`` style graphs. In the ``bmm`` form, broadcasting a single KV
       head with ``enable_gqa=True`` is not folded.
   * - ``store_repeated_constants_once``
     - ``False``
     - Store repeated constant data once, not once per copy. To do this, keep
       an ``expand`` or ``repeat`` of a constant out of constant folding when
       folding it would store over 1 MiB more. The engine then stores the small
       input once, and TensorRT makes the copies at run time. This shrinks
       engines that broadcast a constant over the batch, such as an attention
       mask or bias built from small tables. The size includes the clones,
       permutes, unsqueezes, expands, repeats and slices after the broadcast,
       since they only hand it on. Some broadcasts still fold. One that a
       matmul or a convolution reads folds, and so does the query, key or value
       of attention, because they run slower on a broadcast. One that a
       quantization op reads folds, because a kept int8 broadcast reaches it as
       int32, which TensorRT does not dequantize. So does one that a PT2E
       quantize or dequantize reads as its scale or zero point, which TensorRT
       needs as constants. One also folds when its reader has no other input
       that stays in the graph after folding (a graph input, for example), as
       with a cast, a reshape or a multiply by a number, because that reader
       would then run on every copy. With ``decompose_attention=True`` the
       attention mask usually folds for that reason, since the decomposition
       often inverts it or adds zeros to it first. A complex broadcast also
       folds when ``use_complex_decomposition`` is on, which is its default
       with PyTorch 2.14 or newer. A folded constant whose values repeat along
       a dimension, such as one of these broadcasts, is also stored as one
       slice along that dimension when that saves over 1 MiB, every reader is
       elementwise and gives an output of the same shape and strides from the
       slice, and the other inputs of those readers have static shapes. A
       refittable engine keeps the whole constant, since refitted weights may
       not repeat. Under ``torch.compile``, weights and buffers are engine
       inputs, not constants, so this setting does not change their broadcasts.
       It can change speed either way, so measure it.
   * - ``fallback_pytorch_plugin_ops``
     - ``False``
     - Run operators whose converters insert a TensorRT plugin that runs PyTorch,
       such as an accumulating ``aten.index_put`` (Torch-TensorRT's ScatterAdd
       plugin) or a generated plugin without an AOT kernel, in PyTorch instead of
       TensorRT. Set it for runtimes without PyTorch: ExecuTorch export refuses an
       engine that uses such a plugin.
       With it, an accumulating ``index_put`` with one 1-D index can stay in TensorRT
       through TensorRT's ScatterElements plugin, which needs no PyTorch. The data
       type and size limits are in the ExecuTorch guide.
   * - ``collapse_high_rank_permutes``
     - ``False``
     - Rewrite chains over more than 8 dimensions (TensorRT's limit) as chains of at
       most 8 dimensions that give the same values: a reshape, permute, reshape chain
       as reshapes and permutes, and an unsqueeze, expand, reshape chain as a reshape
       and an expand on 3 dimensions. Window and patch layouts build such chains, such
       as neighborhood attention and the patches made by the Qwen2-VL and Qwen3-VL
       processors in transformers. From 5.8 on, the Qwen2-VL image processor builds the
       expand chain instead of the permute chain. These patches are in the graph only
       when the preprocessing is exported with the model. Left in PyTorch, each chain
       splits the graph, and the partitioner can then hand many large tensors across
       one engine boundary.

       A chain stays in PyTorch when:

       * the permuted or repeated tensor does not have a static shape, or has a size
         of 0;
       * ``torch_executed_ops`` lists one of its ops, which keeps every chain of that
         kind there, or a clone or a reshape, which keeps every chain there;
       * ``torch_executed_modules`` keeps the permute, or an op of an expand chain, in
         PyTorch;
       * anything but a reshape or a clone reads the permuted or repeated tensor, a
         graph output included, or anything but a reshape reads such a clone;
       * in a permute chain, the reshape before the permute has another reader;
       * in an expand chain, the data is not float32, float16, bfloat16, int32, int64,
         uint8 or bool, the unsqueeze has another reader, the expand repeats more than
         the new dimension, or a reshape that reads it does not have a static shape or
         still has more than 8 dimensions after any permute rewrite.

       Fewer, larger engines can need much more time and memory to build and to run,
       so measure it.
   * - ``convert_antialiased_resize``
     - ``None``
     - Which antialiased resizes (``F.interpolate`` with ``antialias=True``) run in
       TensorRT instead of PyTorch, so they do not split the graph. ``None`` converts
       float32 bilinear downscales with at most 6 input pixels per output pixel along
       each axis (up to about 3x), except one that depends on another antialiased
       resize that converts with no convolution or ``torch.matmul`` between them, since
       TensorRT can fuse the two into one kernel that builds and runs slowly. It also
       keeps a resize in PyTorch when its output, directly or through pointwise
       operations, is read by anything other than the graph output, a convolution,
       another resize of the same kind, a Linear over the channels after
       ``permute(0, 2, 3, 1)`` or a matrix multiply along the height that takes the
       resize after ``permute(0, 1, 3, 2)`` as its left operand, since TensorRT can
       fuse it into a matrix multiply along the width and round differently. It
       converts no upscales, nothing on TensorRT-RTX, in hardware-compatible,
       version-compatible or Windows cross-compiled engines, or with
       ``optimization_level``, ``tiling_optimization_level``, ``l2_limit_for_tiling``,
       ``build_route``, ``tune_build_routes`` or ``tune_build_route_file`` changed from
       their defaults, and nothing with TensorRT versions other than 11.5 or on GPUs
       other than those of compute capability 8.6, 8.7 and 9.0 (such as A10G, Jetson
       Orin and H100), where it logs that once. Its output matched PyTorch's CUDA
       kernel bit for bit on H100, A10G and Jetson AGX Orin. ``True`` converts every
       bilinear and bicubic resize, float64 ones only with ``truncate_double=True``,
       and computes in float32. float32 inputs can then differ from PyTorch by a few
       float32 roundings, enough to change a value that is rounded to an integer
       afterwards, and float16 and bfloat16 inputs can differ at their own precision,
       since PyTorch's kernel rounds its weights and its first pass to the input dtype.
       ``False`` keeps them all in PyTorch, as does listing the operator, such as
       ``torch.ops.aten._upsample_bilinear2d_aa.default``, in ``torch_executed_ops``;
       use either to get PyTorch's exact output, for example before rounding to uint8.
       Only static input and output heights and widths and floating-point inputs are
       converted. Some sizes run slower than in PyTorch, so measure it.
   * - ``grouped_mm_kernel``
     - ``False``
     - Run ``aten._grouped_mm``, the grouped matrix multiply of mixture-of-experts
       layers, in TensorRT with a grouped GEMM kernel that computes only each row's own
       group. Large layers then skip the dense lowering's extra work, and a dynamic row
       count stays in TensorRT instead of splitting the graph, so a mixture-of-experts
       program can build as one engine. The cost: the kernel is a TensorRT plugin
       compiled with Triton when the engine is built, and its PTX is stored in the
       engine, so the engine needs a CUDA driver at least as new as the build machine's.
       It takes ops with bfloat16 or float16 matrices, int32 offsets, no bias,
       ``out_dtype`` unset or equal to the input dtype, static K, N and group count,
       and K and N that are multiples of 8, on
       GPUs with compute capability 8.0 or newer, with TensorRT plugins, Triton 3.5 or
       newer (3.7 or newer at compute capability 11.0, Jetson Thor, whose code the ptxas
       of older releases cannot build) and cuda-python installed (cuda-python reads the
       driver's PTX limit). It is not used for hardware-compatible engines or when
       cross-compiling for Windows. When the GPU, the installed packages or these
       settings rule it out, a warning says why. Refitting such a program converts it
       again, so it needs Triton and cuda-python, as the build does. On GPUs with
       compute capability 9.0 or newer it uses sm_80 instructions, the same code as on
       A100. On any GPU, A100 included, it can be slower than PyTorch's grouped matrix
       multiply at large row counts, so measure it. Other ops use the dense lowering and
       ``grouped_mm_dense_max_macs``.
   * - ``grouped_mm_dense_max_macs``
     - ``None``
     - Leave ``aten._grouped_mm``, the grouped matrix multiply of mixture-of-experts
       layers, to PyTorch when its TensorRT lowering would do more than this many
       multiply-adds (groups * rows * K * N). That lowering multiplies every row by
       every group's weight, while PyTorch computes only each row's own group.
       It applies only to ops the grouped GEMM kernel does not take (see
       ``grouped_mm_kernel``).
       ``None`` turns the limit off. The limit does not apply to an op with one group,
       under ``require_full_compilation=True``, or in
       ``convert_exported_program_to_serialized_trt_engine``, which cannot leave an
       operator to PyTorch. ``torch.compile`` turns ``require_full_compilation`` off, so
       there only ``None`` keeps such an op in TensorRT. The dense lowering handles
       static shapes only, so it never takes such an op with a dynamic row count,
       whatever this is: the op then runs in PyTorch, or the compile fails where no
       operator can be left to PyTorch. Keep ``None``
       where the op cannot run outside TensorRT: an ExecuTorch save without a
       partitioner that takes it (such as the CUDA partitioner) stops with a missing
       out variant, and where PyTorch has no fast kernel for it (such as float32, or
       bfloat16 on an A100) it copies the group offsets to the host,
       so the module cannot be captured whole by CUDA graphs. Above ``2**38`` the
       dense lowering was slower than PyTorch in every case measured on H100 and A100.
       With ``assume_dynamic_shape_support=True``, earlier releases converted an op
       with a dynamic row count by pinning it to the example size. A program saved
       that way cannot be refitted; compile it again.
   * - ``decode_attention_kernel``
     - ``False``
     - Run ``aten.scaled_dot_product_attention`` with a single query row, the
       attention of a decoding step, with a split attention kernel. It reads the key
       and value cache once, in parallel chunks, and skips cache rows that the mask
       sets to ``-inf`` for every query head, such as the empty end of a static cache.
       The cost: the kernel is a pair of TensorRT plugins compiled with Triton when the
       engine is built, and their PTX is stored in the engine, so the engine needs a
       CUDA driver at least as new as the build machine's. It takes ops with a static
       query length of 1, bfloat16 or float16 query, key and value, static head counts
       and head size, no dropout, ``is_causal=False``, and no mask, a bool mask
       (``True`` keeps a key, as in PyTorch) or a float32, float16 or bfloat16
       additive mask, broadcast at most over the batch and the query heads. The
       batch and the cache length may be dynamic. It needs a GPU
       with compute capability 8.0 or newer, TensorRT plugins, Triton 3.5 or newer
       (3.7 or newer at compute capability 11.0, Jetson Thor) and cuda-python. It is
       not used for hardware-compatible engines or when cross-compiling for Windows.
       When the GPU, the installed packages or these settings rule it out, a warning
       says why. Other attention ops are converted as before.
   * - ``replace_interleave_stack_with_cat``
     - ``False``
     - Write a stack whose only user is a reshape that merges the new axis into a
       neighbor axis, as in ``torch.stack([even, odd], dim=3).flatten(2, 3)`` for a
       2x upsample, as a concatenation of unsqueezed inputs. This can make large,
       image-sized interleaves faster on GPUs where TensorRT fuses the region around
       them, but slower where TensorRT runs them as separate layers and adds copies,
       so measure it. Only programs from ``torch.export`` are rewritten, not
       ``torch.compile`` graphs.

----

Compilation Workflow
---------------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``dryrun``
     - ``False``
     - Run the full partitioning pipeline without building any TRT engines.
       ``True`` prints a detailed partition report. A string path (e.g.
       ``"/tmp/report.txt"``) also saves the report to a file. See :ref:`dryrun`.
   * - ``lazy_engine_init``
     - ``False``
     - Defer TRT engine deserialization until all engines have been built.
       Works around resource contraints and builder overhad but engines
       may be less well tuned to their deployment resource availability

Use the :class:`~torch_tensorrt.dynamo.Debugger` context manager for verbose
compilation logs and graph captures.

----

Engine Caching
---------------

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``cache_built_engines``
     - ``False``
     - Persist compiled TRT engines to disk after building. Combine with
       ``reuse_cached_engines`` for faster subsequent compilations of the same graph.
   * - ``reuse_cached_engines``
     - ``False``
     - Load TRT engines from the disk cache on cache hit, skipping the build step.
       The cache key includes graph structure, input specs, and all engine-invariant
       settings (see :ref:`engine_cache`).
   * - ``timing_cache_path``
     - ``/tmp/torch_tensorrt_engine_cache/timing_cache.bin``
     - Path for TRT's timing cache file. The timing cache records kernel timing data
       across sessions, speeding up subsequent engine builds for similar subgraphs even
       when the engine cache itself is cold. Not used for TensorRT-RTX (no autotuning).
   * - ``runtime_cache_path``
     - ``/tmp/torch_tensorrt_engine_cache/runtime_cache.bin``
     - Path for the TensorRT-RTX runtime cache file. The runtime cache stores JIT
       compilation results at inference time, preventing repeated compilation of
       kernels and graphs across sessions. Uses file locking for concurrent access
       safety. Only used with TensorRT-RTX; ignored for standard TensorRT.

----

DLA Parameters
---------------

Deep Learning Accelerator (DLA) settings are only relevant when compiling for Jetson or
DRIVE platforms. Set ``engine_capability=EngineCapability.DLA_STANDALONE`` to target DLA.

.. list-table::
   :widths: 28 12 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``dla_sram_size``
     - ``1 MB``
     - Fast software-managed SRAM used by DLA for intra-layer communication (bytes).
   * - ``dla_local_dram_size``
     - ``1 GB``
     - Host DRAM used by DLA for intermediate tensor storage across layers (bytes).
   * - ``dla_global_dram_size``
     - ``512 MB``
     - Host DRAM used by DLA for weights and metadata (bytes).

----

Engine-Invariant Settings
--------------------------

Changing any of the following settings invalidates cached engines — the engine must be
rebuilt from scratch:

``max_aux_streams``, ``version_compatible``,
``optimization_level``, ``disable_tf32``, ``sparse_weights``,
``engine_capability``, ``hardware_compatible``, ``target_compute_capabilities``,
``refit_identical_engine_weights``,
``immutable_weights``, ``enable_weight_streaming``, ``tiling_optimization_level``,
``l2_limit_for_tiling``, ``enable_autocast``, ``autocast_low_precision_type``,
``autocast_excluded_nodes``, ``autocast_excluded_node_names``,
``autocast_excluded_ops``, ``autocast_max_output_threshold``,
``autocast_max_depth_of_reduction``, ``autocast_model_regions``,
``autocast_model_casts``,
``decompose_attention``,
``disabled_constant_fold_exclusions``, ``attn_bias_is_causal``,
``fold_shared_kv_attention``, ``store_repeated_constants_once``,
``deduplicate_weights``, ``build_route``,
``fallback_pytorch_plugin_ops``, ``collapse_high_rank_permutes``,
``convert_antialiased_resize``, ``grouped_mm_kernel``, ``grouped_mm_dense_max_macs``,
``decode_attention_kernel``, ``replace_interleave_stack_with_cat``, ``use_fp32_pointwise``.
On TensorRT older than 10.14, ``strip_engine_weights`` also invalidates cached engines.

Settings not in this list (e.g., ``dryrun`` and ``pass_through_build_failures``)
can be changed without invalidating the cache.
