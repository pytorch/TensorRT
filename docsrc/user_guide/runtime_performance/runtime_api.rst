.. _runtime_api:

Runtime API
===========

``torch_tensorrt.runtime`` exposes a set of context managers and utility functions for
controlling TRT engine execution behavior **after** compilation. These APIs let you
opt in to CUDA graph capture, pre-allocated output buffers, and weight streaming
without recompiling the engine.

----

.. _global_engine_profiling:

Global C++ Engine Profiling
---------------------------

The ``torch.ops.tensorrt`` profiling controls configure engines in the C++ runtime
without requiring an engine handle. This is useful for TensorRT engines hidden
inside an AOTInductor package:

.. code-block:: python

    from pathlib import Path

    import torch
    import torch_tensorrt  # Registers the native runtime operators.

    runner = torch._inductor.aoti_load_package("model.pt2")
    profile_dir = Path("profiles")
    profile_dir.mkdir(parents=True, exist_ok=True)

    torch.ops.tensorrt.set_profile_path_prefix(str(profile_dir))
    torch.ops.tensorrt.set_profile_format("perfetto")  # Or "trex".
    torch.ops.tensorrt.set_profile_execution(True)
    try:
        output = runner(*inputs)
    finally:
        torch.ops.tensorrt.set_profile_execution(False)

The corresponding getters are ``get_profile_path_prefix()``,
``get_profile_format()``, and ``get_profile_execution()``. Profiling is disabled
by default. These controls require the C++ runtime.

Global and Per-Engine Precedence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These settings are **process-wide**, not specific to a runner or package. They
also affect engines in ordinary ``TorchTensorRTModule`` instances in the same
process.

Each global setter publishes a new configuration generation. Each engine checks
that generation before execution and before a local profiling change. If it has
changed, the engine applies the global configuration: it replaces its output
path, enables or disables profiling, and selects the global trace format.

Local setters synchronize **before** applying the requested change. This applies
to assigning ``engine.profile_path_prefix`` and calling ``enable_profiling()``,
``disable_profiling()``, or ``set_profile_format()`` on the engine. You can therefore
set globals first and then customize an accessible engine, without a warm-up
execution. A format selected while profiling is disabled is retained for the next
local enablement.

.. important::

    Local settings persist until a **later global update** is applied. Changing
    only the global enabled flag still publishes the entire configuration and
    can overwrite an earlier local path or format. These are ordered settings,
    not persistent per-engine overrides.

    Each engine synchronizes independently; executing or configuring one does
    not synchronize other engines. Calling a global setter again, even with the
    same value, publishes another update.

For an accessible ``TorchTensorRTModule`` named ``engine_module``, the following
ordering preserves a custom path until the next global update:

.. code-block:: python

    local_dir = Path("engine1")
    local_dir.mkdir(parents=True, exist_ok=True)

    torch.ops.tensorrt.set_profile_execution(True)
    # Synchronize this engine first, then apply its local path.
    engine_module.engine.profile_path_prefix = str(local_dir)
    engine_module(*engine_inputs)  # First execution already uses the local path.

The module-level ``engine_module.enable_profiling(profiling_results_dir=...,
profile_format=...)`` method uses these same setters.

The usual AOTInductor runner interface does not expose these per-engine handles.
Use the global controls for its hidden engines. Applications temporarily changing
the process-wide configuration should save and restore all three values; restoring
them also publishes updates that engines apply on their next execution or local
profiling change.

----

``enable_cudagraphs``
---------------------

Wraps a compiled ``torch.fx.GraphModule`` so that forward calls are captured and
replayed as a CUDA graph. See :ref:`cuda_graphs` for a full explanation of the two
modes (whole-graph vs per-subgraph).

.. code-block:: python

    import torch_tensorrt

    trt_model = torch_tensorrt.compile(model, ir="dynamo", arg_inputs=inputs)

    with torch_tensorrt.runtime.enable_cudagraphs(trt_model) as cg_model:
        # First call records the graph; subsequent calls replay it
        output = cg_model(*inputs)
        output = cg_model(*inputs)  # fast replay
    # CUDA graph recording is torn down on exit; trt_model is restored

**Mode selection** is automatic: if the model contains PyTorch fallback subgraphs,
the whole graph is captured using ``CudaGraphsTorchTensorRTModule`` (whole-graph mode);
if the model is pure TRT, per-subgraph CUDA graph capture is used.

Whole-graph CUDA graph capture requires fixed input shapes. If your model uses
data-dependent-shape ops, use ``enable_output_allocator`` instead (incompatible with
CUDA graphs).

----

``enable_pre_allocated_outputs``
----------------------------------

Allocates output tensors **once** at the start of the context and reuses them for
every subsequent forward call. This eliminates the overhead of output buffer allocation
on the critical path and is useful for latency-sensitive inference loops.

.. code-block:: python

    with torch_tensorrt.runtime.enable_pre_allocated_outputs(trt_model) as pre_model:
        for batch in dataloader:
            output = pre_model(batch.cuda())
            # output is valid until the next call
    # Output pre-allocation is released on exit

.. warning::

   The output tensors are **overwritten in-place** on each call. Copy them before the
   next forward pass if you need to retain the values:

   .. code-block:: python

       with torch_tensorrt.runtime.enable_pre_allocated_outputs(trt_model) as pre_model:
           result = pre_model(*inputs).clone()  # clone before next call

----

``enable_output_allocator``
-----------------------------

Activates TRT's dynamic output allocator for models with **data-dependent output
shapes** — ops like ``nonzero``, ``unique``, ``masked_select``, or ``nms`` whose
output size is not known at compile time.

.. code-block:: python

    with torch_tensorrt.runtime.enable_output_allocator(trt_model) as dds_model:
        # Works with variable-length outputs
        indices = dds_model(mask_tensor)

On entry, ``use_output_allocator`` is enabled on each TRT submodule; on exit it is
disabled and the module reverts to standard static-allocation execution.

.. note::

   ``enable_output_allocator`` is **incompatible with CUDA graphs** — do not nest
   it inside ``enable_cudagraphs``.

----

``weight_streaming``
--------------------

See :ref:`resource_management` for a complete guide. In brief:

.. code-block:: python

    with torch_tensorrt.runtime.weight_streaming(trt_model) as ctx:
        # Limit GPU memory used for weights to 1 GiB
        ctx.device_budget = 1 * 1024**3
        output = trt_model(*inputs)
    # Budget is restored to the original value on exit

``weight_streaming`` requires the model to be compiled with
``enable_weight_streaming=True``.

----

``set_cudagraphs_mode`` / ``get_cudagraphs_mode``
--------------------------------------------------

Low-level global CUDA graph mode control (useful for testing or profiling):

.. code-block:: python

    from torch_tensorrt.runtime import (
        set_cudagraphs_mode,
        get_cudagraphs_mode,
        get_whole_cudagraphs_mode,
    )

    # Enable per-subgraph CUDA graphs globally
    set_cudagraphs_mode(True)
    print(get_cudagraphs_mode())       # True
    print(get_whole_cudagraphs_mode()) # False

    # Enable whole-graph CUDA graphs via the context manager
    with torch_tensorrt.runtime.enable_cudagraphs(trt_model) as cg_model:
        print(get_whole_cudagraphs_mode())  # True (if model has fallback subgraphs)

Prefer ``enable_cudagraphs`` over manual ``set_cudagraphs_mode`` calls — the context
manager handles mode restoration on exit automatically.

----

``set_multi_device_safe_mode``
-------------------------------

Enables a thread-safe mode for running the same compiled TRT module on multiple CUDA
devices concurrently. When enabled, the runtime serializes device context switches
before each engine execution:

.. code-block:: python

    torch_tensorrt.runtime.set_multi_device_safe_mode(True)

    # Now safe to call trt_model from multiple threads on different devices
    output = trt_model(*inputs)

    torch_tensorrt.runtime.set_multi_device_safe_mode(False)

This incurs a small overhead per forward call. Only enable it when genuinely running
across multiple devices from the same Python process.
