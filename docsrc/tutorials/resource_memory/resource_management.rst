.. _resource_management:

Resource Management
===================

Overview
--------

Efficient control of CPU and GPU memory is essential for successful model compilation, 
especially when working with large models such as LLMs or diffusion models. 
Uncontrolled memory growth can cause compilation failures or process termination. 
This guide describes the symptoms of excessive memory usage and provides methods 
to reduce both CPU and GPU memory consumption.

Memory Usage Control
--------------------

Peak memory during compilation, as multiples of the model's weight size, measured on a
3 GiB fp16 model. The GPU column includes the model's own copy. TensorRT's builder also
needs about 2 GB of host working memory that does not grow with the model.

.. list-table::
   :header-rows: 1

   * - Setting
     - Peak CPU memory
     - Peak GPU memory
   * - Default
     - ~1x
     - ~2x
   * - ``offload_module_to_cpu=True``
     - ~2x
     - ~1x

Once compilation finishes, the compiled module holds only the TensorRT engine, about 1x
the weight size on the GPU. Delete the original PyTorch model if you no longer need it.
Models whose lowering creates new weight tensors (for example by folding transposes or
casts of weights) need more.

CPU Memory
^^^^^^^^^^

**Common symptoms of high CPU memory usage:**

- Program freeze  
- Process terminated by the operating system  

**Ways to lower CPU memory usage:**

1. **Keep memory trimming enabled**

   On Linux, Torch-TensorRT returns the memory the TensorRT builder frees to the
   operating system after each engine build (glibc ``malloc_trim``). Without it the
   process keeps on the order of gigabytes of freed builder memory for the rest of its
   life. Trimming is on by default; to turn it off, set:

   .. code-block:: bash

      export TORCHTRT_ENABLE_BUILDER_MALLOC_TRIM=0

2. **Disable CPU offloading**

   In compilation settings, set:

   .. code-block:: python

      offload_module_to_cpu = False

   The weights then stay on the GPU instead of moving to the CPU. TensorRT still builds
   from a host copy of them, but that copy is freed as soon as the engine is built.

GPU Memory
^^^^^^^^^^

**Common symptoms of high GPU memory usage:**

- CUDA out-of-memory errors
- TensorRT compilation errors

**Ways to lower GPU memory usage:**

1. **Enable offloading to CPU**

   In compilation settings, set:

   .. code-block:: python

      offload_module_to_cpu = True

   This moves the model's weights to CPU memory before the engine builds, a block at a
   time, and TensorRT reads them there in place. Peak GPU memory drops to about the size
   of the engine (**1x**), while CPU memory holds the weights for the rest of
   compilation (about **2x** at peak, while the engine is handed to the runtime).

Unified Memory Systems
^^^^^^^^^^^^^^^^^^^^^^

On systems where the CPU and GPU share physical memory, such as Jetson or DGX Spark,
CPU and GPU allocations come out of the same pool, so budget for their sum. Counting
the model itself, compilation peaks at about **3.8x** the weight size with default
settings and about **3.2x** with ``offload_module_to_cpu=True``. Moving the weights to
the CPU frees no memory on these systems, but TensorRT then builds from them directly
instead of from a second copy.

----

Runtime Weight Streaming
------------------------

Weight streaming allows a compiled TRT engine to use **less GPU VRAM at inference time**
by streaming model weights from CPU memory to the GPU on demand. This is useful for very
large models (LLMs, diffusion models) that exceed available VRAM.

**Enable during compilation:**

.. code-block:: python

    trt_model = torch_tensorrt.compile(
        model,
        ir="dynamo",
        arg_inputs=inputs,
        enable_weight_streaming=True,
    )

**Adjust the GPU memory budget at runtime:**

Use ``torch_tensorrt.runtime.weight_streaming`` as a context manager to set how much GPU
memory the engine is allowed to use for weights. Setting a smaller budget forces more
streaming from CPU:

.. code-block:: python

    import torch_tensorrt

    # Allocate 2 GiB on GPU for weights; the rest streams from CPU
    with torch_tensorrt.runtime.weight_streaming(trt_model) as ctx:
        ctx.device_budget = 2 * 1024**3  # bytes
        output = trt_model(*inputs)
    # Budget is reset to the original value on exit

**Query available budget information:**

.. code-block:: python

    with torch_tensorrt.runtime.weight_streaming(trt_model) as ctx:
        # Total streamable bytes across all TRT submodules
        print(f"Total streamable: {ctx.total_device_budget} bytes")
        # Automatically selected optimal budget
        auto_budget = ctx.get_automatic_weight_streaming_budget()
        print(f"Auto budget: {auto_budget} bytes")
        ctx.device_budget = auto_budget
        output = trt_model(*inputs)

.. note::

   Weight streaming requires ``enable_weight_streaming=True`` at compile time. If the
   model was not compiled with this flag, ``ctx.total_device_budget`` will be ``0`` and
   setting ``device_budget`` will raise a ``RuntimeError``.

----

Dynamic Resource Allocation
----------------------------

By default, TRT submodules allocate GPU memory **statically** at module initialization.
The ``ResourceAllocationStrategy`` context manager temporarily switches all TRT
submodules in a compiled graph module to **dynamic** allocation — resources are allocated
and freed per forward call rather than held for the module lifetime.

This can reduce peak GPU memory when running multiple compiled models concurrently, at
the cost of slightly higher per-call latency:

.. code-block:: python

    from torch_tensorrt.dynamo.runtime import ResourceAllocationStrategy

    trt_model = torch_tensorrt.compile(model, ir="dynamo", arg_inputs=inputs)

    with ResourceAllocationStrategy(trt_model, dynamically_allocate_resources=True):
        output = trt_model(*inputs)
    # Submodules revert to static allocation on exit

Some memory stays allocated between calls. With CUDA graphs on, the C++ runtime keeps
each engine's memory for as long as its captured graph, because a replay writes to the
memory the graph was recorded with. The Python runtime keeps each engine's memory from
its last call, with or without CUDA graphs, until a later call replaces it or a settings
change drops it.

Use ``dynamically_allocate_resources=False`` to force static allocation inside the
context (the opposite direction — useful for profiling or benchmarking).

----

Compiling from Memory-Mapped Weights
------------------------------------

.. note::

   ``low_memory``, ``map_weights``, ``save_weights_for_mapping`` and ``checkpoint_source`` are
   **experimental**. In 2.15, ``low_memory`` took a function that builds the model and a weights file.
   In 2.16 you build the model inside the block and pass it to ``low_mem.map_weights``.

To compile, a model's weights normally have to be loaded into host memory first, all of them, before
the first engine is built. ``torch_tensorrt.dynamo.tools.map_weights`` instead points the model's weights at
zero-copy views of a safetensors file:

- ``torch.export`` reads only shapes, so a weight's pages become resident only when TensorRT reads them,
  while it builds the engine that uses the weight.
- The pages are dropped again once the last engine that reads the weight is built. A mapped weight stays
  valid; its pages are read back if it is used again.

``torch_tensorrt.dynamo.low_memory`` sets this up in one ``with`` block. With
``stream_weights_from_disk=True``, parameters of a model built inside the block are created on ``meta`` device,
so building it allocates no memory for its weights. Buffers are created as usual.
When ``existing_weights_file_for_mapping`` is omitted, ``low_mem.map_weights(model)`` saves the weights
to a file in the system temporary directory and maps that file. Checkpoint weights are
read 64 MiB at a time and cast to the model's dtypes as they are written.

For a Hugging Face model built with ``from_config``, ``map_weights`` finds the checkpoint from
``model.config._name_or_path``. For other models, pass ``checkpoint``: a safetensors file, a sharded
checkpoint's ``model.safetensors.index.json``, a folder holding either, or a Hugging Face Hub repo id. If
the checkpoint names its tensors differently from the model, also pass ``checkpoint_key``, a function
from a model tensor's name to the checkpoint's.

To reuse an existing memory-mappable safetensors weights file and save disk space, pass
``low_mem.map_weights(model, existing_weights_file_for_mapping=path)``. This maps the file directly
without making a temporary copy. The file must be structurally valid and contain the model's
parameters, persistent buffers, and any uninitialized (``meta``) buffers, with matching names,
shapes, and dtypes. An incomplete or incompatible file raises an error without changing the model's
tensors or writing a replacement. The check reads the header, not the tensor values.
Do not pass ``checkpoint`` or ``checkpoint_key`` with this option. Torch-TensorRT never deletes the
supplied file; keep it in place and unchanged for as long as any tensor uses it.

.. code-block:: python

    import torch
    import torch_tensorrt
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained("meta-llama/Llama-3.2-1B")
    with torch_tensorrt.dynamo.low_memory(
        stream_weights_from_disk=True, cpu_memory_budget=8 << 30
    ) as low_mem:
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()
        low_mem.map_weights(model)
        exported = torch.export.export(model, (example,))
        trt_model = torch_tensorrt.dynamo.compile(
            exported, inputs=[example.cuda()], **low_mem.compile_settings
        )

.. warning::

   Build the model with ``from_config(config)`` or ``MyModel(config)``, not ``from_pretrained(...)``.
   ``from_pretrained`` still reads the whole checkpoint into memory, only for its weights to be
   discarded onto ``meta``, so the memory is spent anyway. ``low_memory`` logs a warning when this happens.

``cpu_memory_budget`` is the host memory the compiling process may use, including what it already uses.
Each engine gets up to a quarter of what is left. In :ref:`compile_from_mapped_weights`, a model with
192 MiB of weights built this way as 12 engines never had more than 16 MiB of its weights file resident
while compiling, compared with all 192 MiB when built as one engine. To get the same split on every run,
set ``max_partition_size`` (weight bytes per engine) instead of ``cpu_memory_budget``.

``low_memory`` accepts the compile settings that reduce memory during compilation:
``offload_module_to_cpu``, ``enable_resource_partitioning``, ``cpu_memory_budget``,
``max_partition_size`` and ``release_weights_after_build``. ``low_mem.compile_settings`` holds the ones
you set, and turns on ``offload_module_to_cpu`` and ``enable_resource_partitioning`` unless you set them.
With ``stream_weights_from_disk=True``, ``offload_module_to_cpu`` can't be turned off (``False`` is
ignored with a warning): the mapped weights are on the CPU, and offloading is what moves the weights of
the parts that run in PyTorch to the GPU once the engines are built. The settings only apply to the
``compile`` calls you pass them to; other models compiled inside the block keep their own.

Because the checkpoint is read in chunks with plain file reads, it doesn't accumulate in the process's
memory, and peak memory is set by the largest single engine build rather than by the model size. Peak
host plus GPU memory, from starting Python to the saved program, for a Llama-shaped bfloat16 model saved
with ``torch_tensorrt.compile_and_save`` as 0.5 GiB engines (A40, warm timing cache):

.. list-table::
   :header-rows: 1

   * - Weights
     - ``low_memory``
     - ``from_pretrained``, same engines
   * - 2.00 GiB
     - 4.63 GiB
     - 5.72 GiB
   * - 3.88 GiB
     - 4.64 GiB
     - 7.38 GiB
   * - 8.03 GiB
     - 4.75 GiB
     - 11.79 GiB

With ``from_pretrained``, every weight TensorRT reads stays resident. About 3.4 GiB of the
``low_memory`` peak is fixed: the Python, PyTorch and TensorRT libraries, the CUDA context and
TensorRT's builder memory. Models with more than about 4.7 GiB of weights therefore compile in less
memory than their weights take. Smaller engines lower the peak further; with 0.25 GiB engines the
2.00 GiB model peaked at 4.11 GiB. Writing the weights file peaked at 1.20 to 1.26 GiB of host memory
at every size. For pi0.5, writing the file from its 14.5 GB float32 checkpoint took 22 s and peaked at
2.00 GiB, and the full export with a warm timing cache peaked at 5.49 GiB.

Without ``stream_weights_from_disk``, ``low_memory`` doesn't change how the model is built, and
``low_mem.compile_settings`` works without calling ``map_weights``. You can still call
``low_mem.map_weights(model)`` on a model that is already loaded: it writes the model's weights to the
file and swaps them for views of it, which frees the loaded copy before compilation. That doesn't undo
the memory spent loading the model, so ``map_weights`` logs a warning if the model came from
``from_pretrained``. If something outside the model still references the loaded weights, such as an
autograd graph, a ``state_dict`` copy or an optimizer, they stay in memory, and ``map_weights`` warns
when that adds up to 1 MiB or more.

When ``existing_weights_file_for_mapping`` is omitted, the temporary file is written to
``torch_tensorrt_private_<uid>/offloaded_weights`` in the system temporary directory (usually ``/tmp``;
set ``TMPDIR`` to move it), which only you can access. If others can access a directory already at that
path, a new private one is used instead, and a warning names it. That directory needs to be on disk: on a RAM-backed
tmpfs, the file uses up the memory it was meant to save. The file is deleted once no tensors use it or
Python exits, and files left behind by killed processes are deleted the next time ``map_weights``
creates a temporary file. On Windows, pass ``existing_weights_file_for_mapping``; the temporary-file path
is not supported because Windows can't delete a memory-mapped file.

**What to know:**

- **Compile on the CPU.** Mapped weights are CPU tensors, so keep the model and its example inputs on
  the CPU for ``torch.export``. TensorRT takes weights as host pointers and reads each one in place:
  there's no GPU copy and no host copy of the weights.
- **Checkpoints.** Any safetensors file maps if its tensors have the names, dtypes and shapes the model
  uses; a mismatch raises. A checkpoint stored in other dtypes than the model runs in, for example
  float32 for a bfloat16 model, is converted once, as below. The file is checked from its header before
  anything is mapped: a truncated file, bytes after the last tensor, or tensors whose bytes overlap, leave
  gaps or don't hold their dtype and shape raise. Damage inside a tensor's bytes isn't detected, since
  that would mean reading the whole file. Tied weights, and distinct tensors that are one view of a
  storage (``w`` and ``Parameter(w.detach())``), are stored once and mapped to one view, so they stay
  shared; tensors that share a storage otherwise raise.
- **Converting without loading.** ``save_weights_for_mapping(model, path, source=...)`` writes a model
  built on ``meta`` straight from a checkpoint. It writes one tensor at a time. For each tensor it calls
  ``source(name, tensor)``, which returns the data whole or in chunks along dimension 0, and it casts
  each chunk to the model's dtype. ``checkpoint_source(checkpoint, key=...)`` is a ready source that
  reads a safetensors file, or a sharded checkpoint's ``model.safetensors.index.json``, in 64 MiB chunks,
  so even a float32 checkpoint is never loaded. Change the meta model the way the compiled model will be
  changed first, such as casting it to bfloat16, so the file holds the dtypes and shapes the export maps.
  For pi0.5, converting the 14.5 GB float32 checkpoint held 0.9 GiB of process memory, against 9.3 GiB
  for loading it on the CPU and writing the loaded model. A tensor the source doesn't store (it raises
  ``KeyError``) is written from the model, with a warning if it is persistent, so buffers a checkpoint
  doesn't store, such as non-persistent rotary frequencies, must be real tensors, not on ``meta``.
  accelerate's ``init_empty_weights()`` builds a model that way, and its persistent buffers, such as batch
  norm statistics, still come from the checkpoint. ``save_weights_for_mapping(model, path)`` without a
  source writes a model that is already loaded.

  .. code-block:: python

      from torch_tensorrt.dynamo.tools import checkpoint_source, save_weights_for_mapping

      with torch.device("meta"):
          model = MyModel().to(torch.bfloat16)
      save_weights_for_mapping(
          model, "weights.safetensors", source=checkpoint_source("checkpoint.safetensors")
      )

- **Missing names:** ``map_weights`` raises for any name in the model's ``state_dict`` that the file
  doesn't store. Non-persistent buffers, such as rotary frequencies, aren't required, so recompute those
  or write them with ``save_weights_for_mapping``. With ``strict=False``, ``map_weights`` lists missing
  names in its result's ``missing`` and leaves them as they were. A missing tensor on ``meta`` stays
  there, with no values, and a warning names it: a model that reads it can't be exported or compiled,
  and ``compile`` names it; one that never reads it is fine. On any error the model is left unchanged.
- **The file must stay in place and unchanged** while the model or its weights are in use: rewriting it
  changes or invalidates the weights. ``map_weights`` maps it copy-on-write and never writes to it. It
  reserves no memory for the mapping, so a file larger than RAM and swap maps too, except with
  ``vm.overcommit_memory=2``. Weights are read when compilation first uses them, so ``compile`` checks
  that the file of each mapped weight the program reads is still the one mapped (same inode, size and
  modification time) and raises otherwise; reading a weight past the end of a file truncated since would
  kill the process with ``SIGBUS``. ``release_weights_after_build=True`` also frees weights that aren't
  mapped, which the source model then can't use.
- **Releasing pages uses** ``madvise``. Where the process owns the weights file or may write to it,
  ``MADV_PAGEOUT`` (Linux 5.4 and later) drops a weight's pages and keeps writes made to it; it leaves
  pages another process maps too. Elsewhere, such as a root-owned file in a container image read by a
  normal user, ``MADV_DONTNEED`` drops them and discards such writes, so the weight reverts to the file's
  data. The bytes reported released are the pages that left the process's memory. On Windows the mapping
  works, but pages stay resident until the file is unmapped, and a warning says so.

With mapped weights, CPU compilation and the resource partitioner, the host's peak stays near the
largest single engine build instead of the whole model. For pi0.5 (6.7 GiB of bfloat16 weights), host
RSS before compilation went from 8.7 to 2.9 GiB. See :ref:`compile_from_mapped_weights` for a runnable
example.


