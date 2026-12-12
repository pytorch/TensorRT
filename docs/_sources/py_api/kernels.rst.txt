.. _torch_tensorrt_kernels_py:

torch_tensorrt.kernels
======================

.. currentmodule:: torch_tensorrt.kernels

.. automodule:: torch_tensorrt.kernels

.. note::

   This module is **experimental**. All entry points require TensorRT
   ``>=10.7.0`` (and not ``10.14.x``) with Quick Deployable Plugin (QDP)
   support. CUDA C++ kernels require ``cuda-python`` and ``cuda-core``;
   :func:`triton_op` requires ``triton>=3.5.0`` while registering and compiling
   the kernel. CuTe DSL kernels require ``nvidia-cutlass-dsl>=4.8.1,<5``.
   cuTile kernels additionally require ``cuda-tile`` and
   ``tileiras`` as described below. From a source checkout, install the
   frontend packages with ``pip install --group kernels``, or
   ``pip install --group kernels-cutedsl`` to add CuTe DSL. A serialized AOT
   engine embeds the resulting PTX and does not need Triton, CuTe DSL, cuTile,
   or the Python registration callback to execute.

Overview
--------

The ``kernels`` module registers custom kernels — CUDA C++ compiled with
NVRTC, Triton, CuTe DSL, or cuTile — as TensorRT Quick Deployable Plugins. Tensor-only
declarative kernels use Ahead-of-Time (AOT) plugin launches when
available; kernels with ``ScalarInput`` compile through TensorRT's QDP JIT
path because QDP AOT extra arguments currently support symbolic integer
expressions, not arbitrary runtime floats.

Five entry points share one registration funnel:

* :func:`cuda_kernel_op` handles both the declarative case (drive
  everything from a :class:`KernelSpec` dataclass) and the override case
  (supply ``meta_fn`` / ``eager_fn`` / ``aot_fn`` / ``schema`` keyword
  arguments when the declarative DSL doesn't cover your kernel).
* :func:`ptx_op` registers kernels that are already compiled to PTX bytes.
* :func:`triton_op` registers a ``@triton.jit`` kernel, compiling it to
  PTX and deriving the AOT launch for you.
* :func:`cutedsl_op` registers a raw ``@cute.kernel`` CuTe DSL kernel,
  compiling it to PTX and deriving the AOT launch for you.
* :func:`cutile_op` registers a ``@ct.kernel`` cuTile program, compiling it
  to PTX and deriving the AOT launch for you.

:func:`triton_op`, :func:`cutedsl_op`, and :func:`cutile_op` take the same
``pointer_alignment`` option: the byte alignment, a power of two from 1 to 256,
that the compiled kernel may assume for its tensor pointers. The default,
``None``, assumes only each pointer's element alignment, which every tensor of
its dtype meets. A larger value, such as 16 for 128-bit loads and stores, is a
promise about every buffer the engine binds, which a view at a smaller offset
of a larger buffer breaks.

Entry points
------------

.. autofunction:: cuda_kernel_op

KernelSpec DSL
^^^^^^^^^^^^^^

.. autoclass:: KernelSpec
   :members:

.. autoclass:: InputDecl
   :members:

.. autoclass:: ScalarInput
   :members:

``ScalarInput`` values are represented as TensorRT plugin attributes during
compilation and are forwarded by value to the CUDA kernel.  Tensor-only
``cuda_kernel_op`` registrations use AOT plugin launches; registrations with
``ScalarInput`` use QDP JIT plugin execution so scalar floats / ints / bools can
be passed correctly. A user ``aot_fn`` cannot currently be combined with a
scalar Torch schema because the QDP AOT callback receives only tensor
descriptors; the registration rejects that combination instead of dropping the
scalar values.

.. autoclass:: OutputDecl
   :members:

Shape relations
"""""""""""""""

.. autoclass:: SameAs
   :members:

.. autoclass:: ReduceDims
   :members:

Extra scalar args
"""""""""""""""""

Extras are passed to the kernel between the input and output pointer
lists in :class:`KernelSpec` order.

.. autoclass:: Numel
   :members:

.. autoclass:: DimSize
   :members:

Launch geometry
"""""""""""""""

.. autoclass:: Elementwise
   :members:

.. autoclass:: Reduction
   :members:

.. autoclass:: Custom
   :members:

Override path
^^^^^^^^^^^^^

Pass any of the optional keyword arguments to :func:`cuda_kernel_op` to
bypass the corresponding auto-derivation:

* ``meta_fn`` — fake/meta impl: shape + dtype inference for tracing.
  When supplied, ``spec.outputs`` may be omitted.
* ``eager_fn`` — CUDA device impl invoked when the op runs in PyTorch
  eager. Same positional signature as ``meta_fn``.
* ``aot_fn`` — TensorRT AOT impl with signature
  ``(inputs, outputs, tactic) -> (KernelLaunchParams, SymExprs | None)``.
  When both ``eager_fn`` and ``aot_fn`` are supplied, ``spec.geometry``
  may be omitted. See :ref:`kernels_shared_memory_limit` for ``shared_mem``.
* ``schema`` — explicit Torch schema (for example
  ``"(Tensor x, float alpha) -> Tensor"``). Falls back to deriving from
  ``spec.inputs`` / ``spec.outputs`` if both are present, else to
  inferring from ``meta_fn`` type hints.

QDP schemas must declare every input positionally. Keyword-only Tensor or
scalar inputs are rejected because the generated TensorRT converter binds the
plugin ABI in schema order.

Use the override path for shape-changing kernels, multi-output kernels,
or anything that doesn't fit the Elementwise / Reduction conventions. AOT
override registrations must use Tensor-only schemas. For ``ScalarInput``, omit
``aot_fn`` and provide launch geometry so the registration selects the QDP JIT
path explicitly.

Pre-compiled PTX entry point
----------------------------

.. autofunction:: ptx_op

``ptx_op`` validates that ``ptx`` is non-empty UTF-8 text containing the
requested ``.entry`` symbol before it mutates the PyTorch or TensorRT global
registries. Its AOT path requires a Tensor-only Torch schema. Treat PTX and its
entry name as trusted build artifacts: this API validates the registration ABI,
not the behavior or memory safety of arbitrary device code.

Triton entry point
------------------

.. autofunction:: triton_op

:func:`triton_op` is the Triton analogue of :func:`cuda_kernel_op`. It
compiles the kernel ahead of time with ``triton.compile``, then registers the
PyTorch custom op, the TRT plugin descriptor, the AOT impl embedding the
PTX, and the Torch-TensorRT converter — replacing the hand-written
``@trtp.aot_impl`` boilerplate in the :ref:`aot_plugin` example::

    import tensorrt.plugin as trtp
    import torch
    import triton
    import triton.language as tl
    import torch_tensorrt.kernels as ttk

    @triton.jit
    def add_one_kernel(x_ptr, n_elements, y_ptr, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(y_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask)

    def add_one_meta(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    ttk.triton_op(
        "torch_tensorrt_example::triton_add_one",
        kernel=add_one_kernel,
        signature={"x_ptr": "*fp32", "n_elements": "i32", "y_ptr": "*fp32"},
        constexprs={"BLOCK_SIZE": 256},
        grid=lambda inputs, outputs: (trtp.cdiv(inputs[0].shape_expr.numel(), 256),),
        meta_fn=add_one_meta,
        extra_args_fn=lambda inputs, outputs: [inputs[0].shape_expr.numel()],
    )

This entry point requires Triton ``>=3.5.0``. That is the first release whose
NVIDIA compiler metadata exposes the complete scratch-memory and launch ABI
needed to validate that a compiled kernel can be launched safely through
TensorRT QDP. Older releases are rejected before compilation with an upgrade
command instead of producing a generic missing-compiler-metadata error after
an expensive compile.

``signature`` lists the kernel's non-constexpr parameters in declaration
order (pointers as an exact ``*<dtype>`` spelling, scalars as the bare dtype) and
``constexprs`` supplies the ``tl.constexpr`` values baked into the PTX.
``grid`` and ``extra_args_fn`` receive ``trtp.TensorDesc`` objects, so use
``.shape_expr`` to stay symbolic and keep one engine valid across shapes.
The signature keys must exactly match the kernel declaration after its
``tl.constexpr`` parameters are removed. The AOT ABI currently supports only
``i32`` scalar parameters; ``extra_args_fn`` must return exactly one ``int`` or
shape expression, such as ``inputs[0].shape_expr[0]``, for each scalar entry,
and concrete integers must fit the signed 32-bit range. The Torch custom-op
schema itself must be Tensor-only:
these kernel scalars are launch metadata derived from ``TensorDesc`` shapes,
not user-facing Torch scalar attributes.

``triton_op`` declares dynamic-shape support by default, but one engine remains
valid across shapes only when ``meta_fn``, ``grid``, and ``extra_args_fn`` keep
their shape calculations symbolic. Pass ``eager_fn`` to also give the op a CUDA
implementation outside TensorRT. ``num_warps`` and ``num_stages`` are forwarded
to ``triton.compile``; ``num_warps`` also sets the launch's threads-per-block.
``num_warps`` must be a power of two from 1 to 32 and ``num_stages`` must be a
positive integer. Invalid callbacks, names, and options are rejected before
compilation. Duplicate operator names are also checked before compilation and
rechecked under the registration lock.

Registration compiles for the current CUDA device. For a different device,
register inside ``with torch.cuda.device(device):``. The compiled artifact
records its target, and conversion and AOT construction reject a different GPU
architecture. Use a separate operator name for each architecture. Triton's
existing cache handles repeated compilation of the same target/configuration;
Torch-TensorRT does not maintain a second persistent compilation cache.

The calling convention is enforced at registration time, because violating
it does not fail loudly — the kernel would read whatever TensorRT happened
to place in those argument slots.  :func:`triton_op` raises
:class:`ValueError` if ``signature`` begins or ends with a scalar,
interleaves scalars between pointers, disagrees with ``meta_fn``'s arity,
differs from the kernel declaration, contains an unknown pointer dtype or a
non-``i32`` scalar, or declares scalars without an ``extra_args_fn`` to supply
them. The launch is also rejected if ``extra_args_fn`` returns the wrong number
or type of values. Constant scalar values must fit in signed 32-bit integers,
including symbolic constants. ``grid`` must return one to three
dimensions: X must be between 1 and 2**31 - 1, and Y and Z between 1 and 65535.
These limits are checked for ordinary integers and symbolic constants.

For expressions that depend on input shapes, ``grid`` and ``extra_args_fn``
must stay within those limits for every shape allowed by the input profile.
The adapter does not prove bounds for dynamic expressions. Empty inputs need
a positive launch grid and a kernel that masks every load and store.

.. note::

   A ``triton_op`` registration compiles a single PTX for the given
   ``signature`` and ``constexprs``. Supported pointer spellings are ``bf16``,
   ``fp16``, ``fp32``, ``fp8e4nv``, ``i1``, ``i8``, ``i32``, ``i64``, and
   ``u8``. Input and output pointer dtypes may differ from one another, but
   ``meta_fn`` must report each output dtype exactly as compiled. Inputs or
   outputs whose dtypes differ from the compiled ones, or whose FX tensor
   metadata is unavailable, are declined during conversion with a warning.
   They can run as a PyTorch fallback only if the surrounding partition and
   ``eager_fn`` allow it; otherwise compilation fails instead of installing an
   unchecked pointer binding. Register a second op for a second dtype —
   multi-config autotuning and dtype specialization are not yet supported.

   A kernel whose static shared arrays leave it less dynamic shared memory than
   it needs is declined the same way (see :ref:`kernels_shared_memory_limit`).
   Fewer ``num_stages`` or smaller tiles reduce the requirement.

   Triton emits PTX at the ISA version of its own bundled ``ptxas``, which
   can be newer than the installed CUDA driver accepts.  ``triton_op``
   attempts to detect the driver's maximum ISA and recompiles at that version
   when needed. If version discovery succeeds, this prevents embedding PTX
   newer than the active driver. The PTX is otherwise embedded exactly as
   Triton produced it.

   The AOT launcher currently supports ordinary, non-clustered CUDA launches.
   Registration fails closed if Triton's compiler metadata layout is incomplete
   or reports non-zero global/profile scratch, multiple CTAs per cluster, a
   non-32 warp size, cooperative launch, programmatic dependent launch, more
   tensor memory columns than an SM has (512, or 576 on sm_107, as in the
   loader of Triton 3.9), or tensor-descriptor metadata. A kernel that uses tensor memory
   (``tcgen05`` code) allocates it itself, so an ordinary launch serves it.
   Zero-sized scratch parameters are retained in Triton's PTX and rely on
   TensorRT padding unused arguments with null. This launch behavior has been
   validated with TensorRT 11.2 and Triton 3.5.0 and 3.8.0. Kernels that use
   tensor memory have been run only on Jetson Thor (sm_110), with TensorRT 11.4
   and Triton 3.9.0. The general QDP API version requirement above does not
   imply that this Triton launch behavior has been validated on every earlier
   release.

Measuring and tuning configurations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``tools/benchmark_triton_op.py`` compares a bounded set of block sizes and warp
counts. It checks correctness at each shape and reports compilation,
registration, engine-build, direct-Triton, and TensorRT execution timings as
JSON. Use a fresh Triton cache directory to measure cold compilation::

    TRITON_CACHE_DIR=$(mktemp -d) python tools/benchmark_triton_op.py \
        --blocks 128 256 512 --warps 4 8 --sizes 1024 262144 1048576 \
        --output triton-benchmark.json

The benchmark uses a fused elementwise kernel; repeat the measurements with
your workload before choosing a configuration. One configuration remains fixed
for each registered operator. Pointers are assumed 16-byte aligned only with
``pointer_alignment=16`` or more, a promise that an offset input pointer, such
as one input of a concatenation TensorRT eliminated, breaks; Triton specializes
no smaller pointer alignment. An ``i32`` extra gets Triton's
multiple-of-16 hint only where the engine fixes its value: TensorRT asks for
the launch once, while it builds the engine, and an extra that is then a
constant multiple of 16 selects PTX compiled with that hint. A dimension that
the input profile lets vary stays symbolic there, so extras derived from it
keep the registered PTX. All embedded PTX is exactly Triton's compiler output,
including its hidden zero-sized scratch parameters, compiled without source
line information, which shortens TensorRT's per-enqueue module load.
Compilation may select a compatible PTX ISA, but no generated PTX text or
parameter lists are rewritten. Registration rejects a kernel that needs more
shared memory than a TensorRT plugin launch provides, the device's default
per-block amount of 48 KiB, because TensorRT does not opt plugin kernels into
more: its engine would build and then fail at every enqueue.

The fast CI suite ``kernels-triton`` covers registration and GPU integration.
Nightly kernel tests also run against Triton 3.5.0 in an isolated subprocess.
To reproduce that compatibility run without replacing the installed Triton::

    python -m tests.ci.triton_compat 3.5.0

CuTe DSL entry point
--------------------

.. autofunction:: cutedsl_op

See the :ref:`cutedsl_op` example for a complete kernel and dynamic-shape
engine. Registration uses a generated ``@cute.jit`` host wrapper and the
shared :func:`ptx_op` registration path. Inference launches embedded PTX
without importing CuTe DSL.

The current CUDA device determines the target, including architecture-specific
instructions such as ``sm_90a``. Use ``with torch.cuda.device(device):`` to
select another target. If CuTe emits a PTX ISA newer than the loaded driver
supports, the frontend recompiles for that driver and verifies the result
with a driver load. Kernels that require a newer ISA still need a compatible
driver; serialized engines retain these compatibility requirements.

Kernels index contiguous TensorRT buffers and must guard their loads and
stores. ``meta_fn`` must describe contiguous outputs with the compiled dtypes.
The caller must provide enough ``shared_mem`` for the kernel; launch limits
and scalar ranges must hold throughout the input profile, and ``shared_mem``
has a limit (see :ref:`kernels_shared_memory_limit`). Empty tensors require a
positive grid. Native tensor arguments, TMA
descriptors, clusters, and compiler-added workspaces are unsupported; kernels
may construct CuTe tensors internally from pointers.

By default each pointer assumes the alignment of its element type, such as 4
bytes for ``float32``: every tensor of that dtype meets it, and CuTe's
vectorized copies need at least that much. Pass ``pointer_alignment=16`` (or a
mapping from pointer names to byte alignments, where unlisted pointers keep
their element size) to let CuTe emit 128-bit loads and stores; every buffer
TensorRT binds must then meet that alignment, or the kernel faults. TensorRT
can bind a plugin to a view at a smaller offset of a larger buffer, such as one
input of an eliminated concatenation. ``pointer_alignment=1`` assumes only
byte alignment. Like :func:`triton_op`, the op is not lowered into
``hardware_compatible=True`` engines, because its PTX targets the registering
GPU's exact architecture.

Registration compiles the kernel. Set ``TORCH_TENSORRT_CUTEDSL_CACHE_DIR`` to a
directory to reuse compiled PTX across processes. The cache key covers the
kernel's defining module, its constants, signature, launch configuration,
target, driver PTX ISA, and the CuTe DSL version; clear the directory after
editing helpers that the kernel imports from other modules. Cached PTX is
still validated and loaded by the driver before use.

cuTile entry point
------------------

.. autofunction:: cutile_op

:func:`cutile_op` is the cuTile analogue of :func:`cuda_kernel_op`.  It
compiles the kernel once with ``cuda.tile.compilation.export_kernel``, then
registers the PyTorch custom op, the TRT plugin descriptor, the AOT impl
embedding the PTX, and the Torch-TensorRT converter::

    import cuda.tile as ct
    import tensorrt.plugin as trtp
    import torch
    import torch_tensorrt.kernels as ttk

    TILE = 128

    @ct.kernel
    def add_one_kernel(x, out, tile_size: ct.Constant[int]):
        pid = ct.bid(0)
        ct.store(out, index=(pid,),
                 tile=ct.load(x, index=(pid,), shape=(tile_size,)) + 1.0)

    def add_one_meta(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    ttk.cutile_op(
        "cutile_example::add_one",
        kernel=add_one_kernel,
        signature={"x": "fp32", "out": "fp32"},
        meta_fn=add_one_meta,
        grid=lambda inputs, outputs: (
            trtp.cdiv(inputs[0].shape_expr.numel(), TILE),
        ),
        constants={"tile_size": TILE},
    )

Install the AOT API with ``pip install 'cuda-tile>=1.3,<2'`` and expose
``tileiras`` from a system CUDA Toolkit compatible with the installed
``cuda-tile`` through ``PATH`` or ``CUDA_HOME``. In environments without
separately pinned CUDA Toolkit packages, the ``cuda-tile[tileiras]`` extra can
provide the compiler instead; its CUDA package constraints must match the rest
of the environment.

``signature`` lists the kernel's array parameters in declaration order —
inputs first, then outputs — mapped to their element type: a
:class:`torch.dtype`, a dtype name like ``"float32"``, or a short alias
like ``"fp32"``.  ``constants`` supplies the ``ct.Constant`` values baked
into the compiled symbol.  ``grid`` receives ``trtp.TensorDesc`` objects, so use
``.shape_expr`` to stay symbolic and keep one engine valid across shapes.
Signature dtypes must have an exact TensorRT representation: ``float64`` and
``int16``, for example, are rejected before compilation. ``truncate_double``
cannot make an fp64 kernel compatible with float32 engine buffers. Actual
input and output descriptor dtypes are checked again before the AOT launch
callback, including when a custom ``aot_fn`` is supplied.
Input names and order must match the Torch schema inferred from ``meta_fn``;
this is how each TensorRT pointer is tied to its intended kernel parameter.

Because the launch is built from symbolic shape expressions, ``cutile_op``
supports dynamic shapes by default.  Pass ``eager_fn`` to also give the op
a CUDA implementation outside TensorRT, or ``aot_fn`` to replace the
derived launch entirely.  Threads-per-block comes from the ``.reqntid`` the
compiled kernel declares — cuTile vectorizes, so this is often below the
tile size, and it is a hard requirement rather than a hint.

A custom ``aot_fn`` must return the extents and strides described by
``signature`` in a ``trtp.SymIntExprs`` container, in input-then-output order.
``cutile_op`` checks the container, item type, and count, but the caller owns
the symbolic values and their order; a semantic mismatch can silently corrupt
the result. Block dimensions must be build-time constants and must exactly
match the compiled kernel's ``.reqntid`` when one is present. Caller-supplied
dynamic shared memory is unsupported and must be zero. These launch properties
are checked before TensorRT accepts the launch.

.. note::

   cuTile groups each array's parameters as ``(ptr, extents..., strides...)``
   in kernel-declaration order, which is *not* the
   ``(input_ptrs..., extra_args..., output_ptrs...)`` order TensorRT's AOT
   launcher uses.  ``cutile_op`` permutes the compiled PTX's ``.entry``
   parameter list and supplies the matching extents and strides as AOT extra
   arguments.  A mismatch here does not fail loudly — the kernel would read
   whatever TensorRT placed in each slot — so the parameter count of the
   compiled PTX is checked against the signature at registration time and a
   disagreement raises :class:`RuntimeError`.

   ``ndim`` (default 1) is the rank each array is compiled for; a rank-1
   array's extent is the tensor's element count, which is what a kernel
   written against a flattened view expects and what lets one registration
   accept any input shape.  Pass ``ndim=`` or a ``"<dtype>[rank]"`` signature
   entry for kernels that index multi-dimensional tiles.

   A ``cutile_op`` registration compiles a single PTX for the given dtypes
   and ``constants``.  Inputs or outputs whose dtypes differ from the
   compiled ones are detected during conversion: the op is left out of the
   engine and runs in PyTorch, with a warning naming the mismatch.  Register
   a second op if you need a second dtype — multi-config autotuning is not
   yet supported.

   The Torch operator schema must contain Tensor inputs and Tensor outputs
   only. Runtime scalar parameters cannot be forwarded by this AOT ABI; make
   them ``ct.Constant`` parameters and supply them through ``constants``.

   This frontend requires CUDA Toolkit **13.2 or newer** and a loaded CUDA
   driver supporting **PTX ISA 9.2 or newer** (CUDA driver API 13.2+). This
   requirement applies even when cross-compiling with ``arch_override``.
   The selected ``tileiras`` toolkit version must not exceed the CUDA version
   supported by the loaded driver. For example, a CUDA 13.2 driver requires
   a 13.2 compiler; a CUDA 13.4 driver permits compilers from 13.2 through 13.4.
   Keep ``tileiras``, ``ptxas``, and ``libnvvm`` on matching toolkit major/minor
   versions. The frontend logs the selected versions and toolkit guidance,
   and rejects incompatible combinations before compilation.

   This path extracts PTX from cuTile's CUBIN and gives that PTX to TensorRT
   QDP. Installing a newer toolkit does not upgrade the driver's PTX JIT.
   Native cuTile's R580 support therefore does not establish support for this
   frontend. Upgrade the driver or configure supported CUDA forward-compatibility
   libraries when the loaded driver API is older than 13.2.

   The exact compiled PTX is also loaded through the driver at registration
   and rejected if incompatible. ``max_ptx_version=`` must be at least ``92``;
   it does not bypass the driver/toolkit checks or make newer instructions
   compatible with an older driver.

   ``arch_override=`` may be used to cross-compile for another GPU. PTX for the
   current device is checked by loading it through the CUDA driver; a different
   target cannot be checked locally and must be validated on that target before
   deployment.

.. _kernels_shared_memory_limit:

Shared memory limit
-------------------

TensorRT launches plugin kernels without CUDA's opt-in for large shared memory
(`pytorch/TensorRT#5010 <https://github.com/pytorch/TensorRT/issues/5010>`_).
So a launch gets only the CUDA driver's default limit on dynamic shared memory
for its kernel. The limit is usually 48 KiB minus the kernel's static shared
memory, and the driver reports it for each kernel. A launch over it fails when
the engine runs, and TensorRT gives no reason. The entry points check it:

* :func:`cuda_kernel_op` and :func:`ptx_op`: when ``aot_fn`` returns a constant
  ``shared_mem`` over the limit, or a negative one, the engine build fails and
  says why. A ``shared_mem`` that depends on input shapes is not checked, and a
  warning says so. TensorRT asks ``aot_fn`` for a launch per custom tactic and
  per type and format combination of an autotune, and it can build with
  another one. So for those such a launch only logs a warning. If the engine
  uses that launch, for example because it is the op's only tactic or
  matches the input types, the engine fails when it runs.
* :func:`triton_op` and :func:`cutedsl_op`: a kernel over the limit is declined
  at conversion with a warning, and it runs in PyTorch through its ``eager_fn``
  when the surrounding partition allows it. Registration checks the limit too.

  ``cutedsl_op`` reads the exact limit when registration loads the PTX, and a
  PTX the driver cannot load fails registration. Over the limit with an
  ``eager_fn``, registration succeeds and logs a warning that the op is never
  lowered to TensorRT. Without an ``eager_fn`` the op could not run anywhere, so
  registration raises ``RuntimeError``.

  ``triton_op`` rejects a kernel over 48 KiB at registration, with or without
  an ``eager_fn``, and checks the exact limit at conversion. Static shared
  arrays from inline assembly lower the exact limit, so give such a Triton
  kernel an ``eager_fn``. Without one, a kernel under 48 KiB but over its exact
  limit registers and then cannot run.
* :func:`triton_op` with Torch-TensorRT's ``CompiledKernel`` plugin, which the
  runtime library and the ExecuTorch delegate register: a kernel over 48 KiB
  of dynamic shared memory runs through this plugin instead of an AOT plugin.
  It opts the kernel in to the shared memory it needs, so the kernel is
  lowered to TensorRT. A kernel
  over the GPU's limit for a block fails registration with ``ValueError``.
  Conversion also counts static
  shared arrays from inline assembly, and declines a kernel they push over
  that limit, so give such a kernel an ``eager_fn``. The plugin records the
  ``meta_fn``, ``grid`` and ``extra_args_fn`` as expressions of the input
  sizes, with the sizes that are static in the graph as constants. A launch
  it cannot record, such as a ``trtp.SymInt32`` value, a
  ``grid`` or ``extra_args_fn`` that compares a size or branches on one, an
  output shape that depends on a comparison of sizes, or a callable that
  raises an error on symbolic sizes, runs through the
  ``eager_fn``, and without one conversion fails. Check the inputs in
  ``meta_fn`` with ``torch._check`` rather than ``assert`` or ``if``. A
  comparison of a dynamic size with 0 or 1, such as ``a.shape[0] == 1``, is
  checked only at the
  smallest input shapes the engine allows, so one that changes the output
  shape only when some sizes are 0 or 1 and others are above their minimum
  is not detected. A
  serialized engine with such a kernel needs the plugin registered before it
  is deserialized, so load the runtime library or the ExecuTorch delegate
  first. The lean ExecuTorch delegate does not register the plugin, so it
  cannot load such an engine. Builds without the plugin, for a CUDA runtime
  older than 12.8 or for TensorRT-RTX, follow the rule above.

The exact limit is read with ``cuda-python``, once per kernel and GPU.
``triton_op`` and the engine build read it when a graph is converted or an
engine is built. Without ``cuda-python``, or when the driver cannot load the
PTX, a warning says so, once per kernel and GPU, and the next build tries
again. ``triton_op`` conversion then uses 48 KiB, the limit registration
checked. For a kernel the ``CompiledKernel`` plugin launches, it uses the
kernel's own size, because registration checked it against the GPU's limit
for a block. The engine build does not check the launch. It does not assume
48 KiB, because a kernel with more than 48 KiB of static arrays can launch
with more than 48 KiB on some GPUs.

Kernel signature convention
---------------------------

The Triton, CuTe DSL, and tensor-only precompiled AOT paths use this fixed order::

    (input_ptrs..., extras..., output_ptrs...)

This matches the order TensorRT passes tensor pointers and AOT extra
arguments. In a Triton or CuTe DSL kernel, pointers are the ``*<dtype>`` parameters
specified in ``signature`` and extras follow the order returned by
``extra_args_fn``; no PTX rewriting is needed. A cuTile kernel declares its
arrays in ``(inputs..., outputs...)`` order, and :func:`cutile_op` rewrites
the compiled PTX into the layout above, deriving extents and strides from
the signature as extra arguments.

A declarative CUDA C++ kernel receives every :attr:`KernelSpec.inputs` entry
in declaration order (tensor pointer or ``ScalarInput`` value), then
:attr:`KernelSpec.extras`, then output pointers. For :func:`ptx_op` and the
CUDA override path, ``aot_fn`` owns the launch and extra-argument order;
their Torch schemas must remain Tensor-only when AOT is selected.

Error behavior
--------------

:func:`cuda_kernel_op` validates the :class:`KernelSpec` at registration
time and raises :class:`ValueError` for the common authoring mistakes:

- Empty or duplicate-named ``inputs`` / ``outputs``.
- ``ReduceDims(input_idx=...)`` or ``SameAs(input_idx=...)`` where the
  reference is an out-of-range integer or a name that is not a tensor input.
  Both forms are accepted: an integer position into the tensor-only input
  list, or the input ``name`` (preferred — survives input reordering).
- ``Numel`` / ``DimSize`` referencing a name that is not an input.
- ``dtype_from`` pointing at an unknown input.
- ``Elementwise(layout='flat')`` with a multi-dimensional block tuple.
- Invalid block sizes, ``block_size`` in :class:`Reduction`, or a
  non-callable :attr:`Custom.fn`.
- A DSL field is missing and the corresponding override keyword argument
  was not supplied (e.g. ``outputs`` omitted without a ``meta_fn``).

Shape-dependent errors — for example
``Elementwise(layout='nd', block=(16, 16))`` invoked against a 1-D
output — are raised at launch time in a clear ``ValueError`` because
the offending ranks are only known when concrete tensors arrive.
