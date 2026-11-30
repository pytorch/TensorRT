.. _troubleshooting:

Troubleshooting
===============

This guide lists the most common errors encountered when compiling or running
Torch-TensorRT models, with root-cause explanations and recommended fixes.

For systematic compilation debugging use the :ref:`debugger` context manager.
For pre-build coverage analysis use :ref:`dryrun`.

----

Compilation Errors
------------------

**"Lowering failed for node … No converter found"**

    A TensorRT converter does not exist for the ATen op in the graph. Options:

    * Check :ref:`supported_ops` to confirm the op is listed. If it is, the issue
      may be that the specific overload or dtype combination is not covered.
    * Add ``torch_executed_ops={<op>}`` to run that op in PyTorch instead of TRT.
    * If ``require_full_compilation=True``, remove it or add the op to
      ``torch_executed_ops``.
    * Lower ``min_block_size`` so the surrounding TRT-convertible ops form a block
      even without the failing op.

**"Block size … is smaller than min_block_size"**

    The TRT partition contains only a few convertible ops — fewer than
    ``min_block_size`` — and falls back to PyTorch. This is expected behavior.

    * Use ``dryrun=True`` to see which ops are unsupported and where the partitions
      form; see :ref:`dryrun`.
    * Lower ``min_block_size`` to allow smaller TRT blocks, or
    * Investigate whether the model can be restructured to group more ops together.

**"assert_size_stride ... Expected stride ... but got ..."**

    An input tensor's stride does not match what was used during tracing. Most often
    caused by non-contiguous tensors (e.g. after a ``permute`` with no explicit
    ``contiguous()`` call).

    * Add ``.contiguous()`` before passing the tensor to the model.
    * If you use complex inputs, see :ref:`complex tensor handling note <complex_inputs>`.

**Compilation hangs or takes very long (>30 minutes)**

    TRT engine compilation is CPU/GPU intensive and can legitimately take a long time for
    large models — especially with ``optimization_level=3`` (default) or higher.

    * Check that compilation is actually progressing by enabling debug logging:

      .. code-block:: python

          with torch_tensorrt.dynamo.Debugger(log_level="debug"):
              trt_model = torch_tensorrt.compile(model, ...)

      You should see per-layer TRT build messages. If the last message is stuck at the
      same layer for more than 10 minutes, compilation may be hung.

    * Reduce ``optimization_level`` to 0 or 1 during development. Use higher levels only
      for final production builds.

    * Large models (>1B parameters) may need ``offload_module_to_cpu=True`` to avoid
      OOM during compilation.

    * If using ``torch.compile(backend="torch_tensorrt")`` (JIT), compilation is
      triggered on the first forward pass — the call will block until done. For large
      models, prefer the AOT path (``ir="dynamo"``) to make the compilation step
      explicit.

    * Check whether the model contains ops that trigger very expensive TRT searches
      (e.g. very large convolutions). Use :ref:`dryrun` to identify the problematic ops
      and consider using ``torch_executed_ops`` to push them to PyTorch.

**Export fails with "Cannot export ..." / data-dependent control flow error**

    The model uses Python-level branching on tensor values which
    ``torch.export.export`` (strict mode) cannot trace.

    * Use ``torch_tensorrt.dynamo.trace(model, inputs, strict=False)`` to enable
      non-strict tracing (allows data-dependent control flow).
    * Alternatively, rewrite the dynamic branch as a TRT-compatible conditional.

**"ModuleNotFoundError: No module named 'modelopt'"**

    The model has INT8/FP8 quantization nodes but ModelOpt is not installed.

    .. code-block:: bash

        pip install nvidia-modelopt

    See :ref:`quantization` for the full quantization workflow.

----

Memory Errors During Compilation
---------------------------------

**CUDA out-of-memory during engine build**

    * Set ``offload_module_to_cpu=True`` in compilation settings to free the
      original model from GPU during compilation.
    * Reduce ``workspace_size`` (default is large to allow TRT to find optimal
      kernels).
    * Use ``lazy_engine_init=True`` to defer engine initialization until all
      subgraph compilations are complete.
    * See :ref:`resource_management` for a systematic memory reduction strategy.

**Process killed (OOM) on CPU**

    Compilation typically peaks at about 1× the model size in CPU memory, plus about
    2 GB for TensorRT's builder, or about 2× with ``offload_module_to_cpu=True``. In
    some cases TensorRT's engine build itself still reaches 2–3× the model size, for
    example when a large model is built as a single engine.

    * Make sure ``TORCHTRT_ENABLE_BUILDER_MALLOC_TRIM`` is not set to ``0``; trimming
      the builder's freed memory is on by default on Linux.
    * Disable ``offload_module_to_cpu`` (``False``) to drop another 1× copy.
    * Enable resource partitioning (``enable_resource_partitioning=True``) so each
      engine build holds only part of the model; see :ref:`resource_management`.

----

Runtime Errors
--------------

**"Engine failed to deserialize" / engine load fails**

    * The TRT version on the loading machine is older than the one used to build
      the engine. Upgrade TRT or rebuild with ``version_compatible=True``.
    * The GPU compute capability is lower than on the build machine. Rebuild with
      ``hardware_compatible=True`` (requires Ampere or newer).

**Shape mismatch at runtime / "Invalid input shape"**

    * The model was compiled for static shapes but receives a different shape at
      runtime. Recompile using :class:`~torch_tensorrt.Input` with
      ``min/opt/max`` shapes to enable dynamic shapes.
    * If using ``MutableTorchTensorRTModule``, call
      ``set_expected_dynamic_shape_range`` before the first forward pass.

**Wrong numerical results (large error vs PyTorch)**

    * Enable higher precision: cast model and inputs to ``float32``, or remove
      ``model.half()`` / ``model.bfloat16()`` calls. Strong typing is always enabled —
      set dtypes directly in the model and inputs.
    * TF32 is enabled by default on Ampere and newer GPUs. Disable it with
      ``disable_tf32=True`` for bit-exact FP32 comparison.
    * If using cross-compiled Windows engines, floating-point results may differ
      slightly due to driver differences. Use ``optimization_level=0`` to minimize
      kernel specialization.

**"DynamicOutputAllocator required" / nonzero / unique ops fail**

    The model contains data-dependent-shape ops (``nonzero``, ``unique``,
    ``masked_select``, etc.) which require TRT's output allocator.

    * Use :class:`~torch_tensorrt.runtime.TorchTensorRTModule` (or a compiled graph that wraps it)
      with ``requires_output_allocator=True`` so the runtime can use TRT's output allocator
      when the engine needs dynamic output allocation.
    * See :ref:`cuda_graphs` for ``DynamicOutputAllocator`` details.

----

Accuracy / Performance Issues
-------------------------------

**Model is slower than expected after compilation**

    * **Warm up** the model with at least 5 forward passes before measuring — TRT
      engines load kernels lazily on first use.
    * Use CUDA events for timing, not ``time.time()`` (wall-clock includes Python and
      CPU/GPU sync overhead).
    * Run with ``dryrun=True`` to check what fraction of ops are running in TRT
      vs PyTorch (high PyTorch fallback = low coverage = slow).
    * Increase ``optimization_level`` (0–5, default 3) to allow TRT more time to
      find faster kernels.
    * Use FP16 for throughput-critical workloads: ``model.half()`` with FP16 inputs,
      or ``enable_autocast=True`` + ``autocast_low_precision_type=torch.float16``.
    * Try ``use_fast_partitioner=False`` for global partitioning — it is slower to
      compile but may produce better-performing partitions.
    * See :ref:`performance_tuning` for a complete benchmarking guide.

**High latency with variable input sizes**

    * Set ``min/opt/max`` shapes on :class:`~torch_tensorrt.Input` — TRT
      optimizes for the ``opt`` shape. Make ``opt`` match the most frequent
      production input.
    * Use CUDAGraphs (``enable_cudagraphs=True``) for fixed-shape low-latency
      inference; see :ref:`cuda_graphs`.

**"How do I do weight-only quantization?"**

    Weight-only quantization compresses model weights while keeping activations in
    FP16/BF16. With ModelOpt, use INT4 block quantization of matmul weights, which
    makes those weights about 4x smaller. The gain is weight memory, not speed: in a
    BF16 MLP measured on an A100, INT4 weights ran slower than BF16 weights.

    .. code-block:: python

        import modelopt.torch.quantization as mtq

        mtq.quantize(model, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, forward_loop=calibration_loop)

        trt_model = torch_tensorrt.compile(
            model, ir="dynamo", arg_inputs=inputs,
        )

    TensorRT has INT4 weight-only kernels for matmul weights only, so a convolution
    weight in INT4 is quantized in PyTorch on every run, and TensorRT gets a 16-bit
    weight. ``INT4_BLOCKWISE_WEIGHT_ONLY_CFG`` also quantizes convolutions, so leave
    them out of the config. Add one entry for each convolution class the model uses.
    This one is for ``nn.Conv2d``; add ``nn.Conv1d`` or ``nn.Conv3d`` the same way.
    It needs ModelOpt 0.44.0 or later, where ``quant_cfg`` is a list:

    .. code-block:: python

        import copy

        quant_cfg = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
        quant_cfg["quant_cfg"].append(
            {"quantizer_name": "*weight_quantizer", "parent_class": "nn.Conv2d", "enable": False}
        )
        mtq.quantize(model, quant_cfg, forward_loop=calibration_loop)

    TensorRT fuses the INT4 dequantize into the matmul only when the layer's input
    size is a multiple of the block size (128). ModelOpt pads other weights, and
    their engine dequantizes a full 16-bit copy of the weight into scratch memory.

    Keep the default ``immutable_weights=True``. A refittable engine, which the
    engine cache needs, builds and can be refit, but TensorRT does not fuse its INT4
    dequantize into the matmul, so INT4 engines that refit or use the engine cache
    are slower. They dequantize every weight into scratch memory on each run. For a
    BF16 gated MLP (4096 to 14336 to 4096) on an A100, one token took 0.76 ms with a
    refittable INT4 engine, 0.27 ms with an immutable one, and 0.24 ms in BF16.

    With TensorRT 11.4, some deeper networks with INT4 weights fail with an illegal
    memory access when the engine runs in the process that built it. The same engine
    runs correctly in a new process, and ``optimization_level=1`` avoids it.

    INT8 weight-only quantization (``mtq.INT8_WEIGHT_ONLY_CFG``) compiles, but does not
    make the engine smaller: TensorRT keeps INT8 weights only for a matmul whose
    activations are INT8 too, and folds the others back into FP16/BF16 weights.

    See `NVIDIA ModelOpt documentation <https://nvidia.github.io/TensorRT-Model-Optimizer/>`_
    for the full list of built-in quantization configs and customization options.

    For **FP8 weight-only** quantization with TorchAO (no calibration loop), see
    :ref:`quantize_linear_fp8_woq` and :ref:`torch_export_flux_fp8_woq`. Those
    examples keep ``dequantize_affine`` in the graph so TensorRT can emit an
    ``IDequantizeLayer`` on an FP8 weight constant.

    For **static FP8** (activations and weights, with a calibration loop), see
    :ref:`quantize_linear_fp8_static`.

    For **INT4 weight-only** quantization with TorchAO, see
    :ref:`quantize_linear_int4_woq`, :ref:`torch_export_flux_int4_woq`, and
    :ref:`torch_export_qwen3_int4_woq`. Use symmetric INT4 (zero zero-point)
    and ``immutable_weights=True``, so TensorRT can fuse the INT4 dequantize into the
    matmul. The TensorRT 11.4 issue with INT4 weights above applies here too.

    For **NVFP4 weight-only** quantization with TorchAO, see
    :ref:`quantize_linear_nvfp4_woq` and :ref:`torch_export_flux_nvfp4_woq`.
    Export must keep ``dequantize_nvfp4`` so the engine can keep
    ``Datatype: FP4E2M1``.

    For **MXFP4** with TorchAO (``MXDynamicActivationMXWeightConfig``; there is
    no MXFP4 weight-only config), see :ref:`quantize_linear_mxfp4` and
    :ref:`torch_export_flux_mxfp4`. Export must keep ``dequantize_mxfp4`` so
    the engine can keep ``Datatype: FP4E2M1`` with E8M0 block scales.

----

Distributed / Tensor-Parallel Issues
--------------------------------------

**"DTensor inputs detected but use_distributed_mode_trace=False"**

    The model uses ``DTensor`` parameters (from ``parallelize_module``) but the
    default export path does not handle them.

    * Set ``use_distributed_mode_trace=True`` in compilation options.
    * See :ref:`distributed_inference` for the full tensor-parallel workflow.

----

Getting More Information
-------------------------

1. **Enable debug logging** — wrap the compilation call in the
   :class:`~torch_tensorrt.dynamo.Debugger` context with ``log_level="debug"``
   and inspect ``<logging_dir>/torch_tensorrt_logging.log``.

2. **Capture FX graphs** — use ``capture_fx_graph_before`` /
   ``capture_fx_graph_after`` in the :class:`~torch_tensorrt.dynamo.Debugger` to
   see what the graph looks like at each lowering-pass boundary.

3. **Dryrun** — compile with ``dryrun=True`` to see the partition layout and
   coverage percentage without actually building TRT engines.

4. **Layer info** — compile with ``save_layer_info=True`` in the Debugger and
   inspect ``engine_layer_info.json`` to see what TRT kernels were selected.

5. **File a bug** — include the output of the above and the model's
   ``exported_program.print_readable()`` when reporting issues at
   https://github.com/pytorch/TensorRT/issues.
