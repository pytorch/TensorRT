# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Public entry points for ``torch_tensorrt.kernels``.

Kernel frontends share one registration funnel:

* :func:`cuda_kernel_op` — declarative entry for CUDA C++ source. Reads
  a :class:`KernelSpec` and derives meta / eager / aot / schema, with
  override keyword arguments for cases outside the DSL.
* :func:`ptx_op` — escape hatch for pre-compiled PTX bytes (Triton output,
  cached NVRTC artifact). User supplies meta / eager / aot directly.
* :func:`triton_op` — declarative entry for a ``@triton.jit`` kernel. Compiles
  the kernel to PTX for you and derives the AOT launch, so callers don't
  hand-write the ``@trtp.aot_impl`` compile boilerplate.
* :func:`cutile_op` — declarative entry for a ``@ct.kernel`` cuTile program.
  Compiles the kernel to PTX for you, reorders its parameters into TensorRT's
  launch order, and derives the AOT launch.
* :func:`cutedsl_op` — compile a pointer-based ``@cute.kernel`` CuTe DSL program
  to PTX and derive its AOT launch.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt.dynamo.conversion._ConverterRegistry import ConverterPriority
from torch_tensorrt.kernels import _common, _derive, _validation
from torch_tensorrt.kernels._dsl import KernelSpec, ScalarInput

_LOGGER = logging.getLogger(__name__)


def _require_qdp_plugin() -> None:
    """Raise unless the installed TensorRT exposes Quick Deployable Plugins."""
    if not ENABLED_FEATURES.qdp_plugin:
        raise RuntimeError(
            "TensorRT QDP plugins are not available. "
            "Requires TensorRT >= 10.7.0 (and not 10.14.x)."
        )


def cuda_kernel_op(
    op_name: str,
    spec: KernelSpec,
    *,
    meta_fn: Optional[Callable[..., Any]] = None,
    eager_fn: Optional[Callable[..., Any]] = None,
    aot_fn: Optional[Callable[..., Any]] = None,
    schema: Optional[str] = None,
    supports_dynamic_shapes: bool = True,
    requires_output_allocator: bool = False,
    priority: ConverterPriority = ConverterPriority.STANDARD,
    capability_validator: Optional[Callable[..., Any]] = None,
) -> None:
    """Register a CUDA kernel as a TensorRT QDP plugin end-to-end.

    Two paths share one entry point:

    * **Declarative** — pass a fully-populated :class:`KernelSpec` and the
      meta fn, eager fn, AOT fn, and PyTorch schema are all derived for you.
      Covers Elementwise / Reduction kernels out of the box.
    * **Override** — pass any of ``meta_fn`` / ``eager_fn`` / ``aot_fn`` /
      ``schema`` as keyword arguments and the corresponding ``KernelSpec``
      fields become optional. Use this for shape-changing kernels,
      multi-output kernels, or anything outside the declarative DSL.

    Override rules (validated at registration time):

    * ``meta_fn`` provided → ``spec.outputs`` may be omitted.
    * ``eager_fn`` and ``aot_fn`` both provided → ``spec.geometry`` may be omitted.
    * ``schema`` provided → falls back to inferring from ``spec.inputs`` /
      ``spec.outputs`` if both exist, else from ``meta_fn`` type hints.

    The kernel must follow the calling convention
    ``(input_ptrs..., scalar_inputs..., extras..., output_ptrs...)``.

    TensorRT launches plugin kernels without CUDA's opt-in for large shared
    memory (pytorch/TensorRT#5010), so the CUDA driver limits the dynamic
    ``shared_mem`` of a launch, usually to 48 KiB minus the kernel's static shared
    memory. A constant ``shared_mem`` from ``aot_fn`` over that limit fails the
    engine build for the default tactic of an op without an autotune. For a
    custom tactic or an op with an autotune, it only logs a warning. When the
    limit cannot be read, a warning says so and the launch is not checked (see
    :ref:`kernels_shared_memory_limit`).
    """
    _require_qdp_plugin()

    # Late import to avoid circular imports and keep the decorator cheap.
    from torch_tensorrt.kernels._register import (
        register_precompiled_qdp_plugin,
        validate_registration,
    )

    validate_registration(
        op_name,
        check_available=True,
        meta_fn=meta_fn,
        eager_fn=eager_fn,
        aot_fn=aot_fn,
        capability_validator=capability_validator,
    )
    _validation._validate_spec(
        spec,
        has_meta_fn=meta_fn is not None,
        has_eager_fn=eager_fn is not None,
        has_aot_fn=aot_fn is not None,
    )

    # Module-qualified call so tests can monkeypatch ``_derive._compile_kernel``.
    ptx, device, kernel_obj = _derive._compile_kernel(spec)

    final_meta = meta_fn if meta_fn is not None else _derive._make_meta_fn(spec)
    final_eager = (
        eager_fn
        if eager_fn is not None
        else _derive._make_eager_fn(spec, kernel_obj, device)
    )
    final_aot = aot_fn if aot_fn is not None else _derive._make_aot_fn(spec)

    if schema is not None:
        final_schema: Optional[str] = schema
    elif spec.inputs and spec.outputs:
        final_schema = _derive._build_schema(spec)
    else:
        # Let the common registrar fall back to _infer_schema(meta_fn).
        final_schema = None

    # A user-supplied aot_fn takes ownership of the AOT path; only the
    # auto-derived path needs the ScalarInput → JIT fallback because QDP
    # AOT extras don't currently support runtime float / bool scalars.
    if aot_fn is not None:
        use_aot = True
    else:
        use_aot = not any(
            isinstance(input_spec, ScalarInput) for input_spec in (spec.inputs or [])
        )

    register_precompiled_qdp_plugin(
        op_name=op_name,
        ptx=ptx,
        kernel_name=spec.kernel_name,
        aot_fn=final_aot,
        eager_fn=final_eager,
        meta_fn=final_meta,
        supports_dynamic_shapes=supports_dynamic_shapes,
        requires_output_allocator=requires_output_allocator,
        priority=priority,
        capability_validator=capability_validator,
        schema=final_schema,
        use_aot_if_available=use_aot,
    )
    _LOGGER.info("cuda_kernel_op '%s' registered (schema: %s)", op_name, final_schema)


def ptx_op(
    op_name: str,
    ptx: bytes,
    kernel_name: str,
    meta_fn: Callable[..., Any],
    eager_fn: Optional[Callable[..., Any]],
    aot_fn: Callable[..., Any],
    *,
    supports_dynamic_shapes: bool = False,
    requires_output_allocator: bool = False,
    priority: ConverterPriority = ConverterPriority.STANDARD,
    capability_validator: Optional[Callable[..., Any]] = None,
    schema: Optional[str] = None,
) -> None:
    """Register a pre-compiled PTX kernel as a TensorRT QDP plugin.

    Use this when the PTX comes from an external compiler (Triton, a cached
    NVRTC output, etc.) and NVRTC compilation should be skipped.

    TensorRT launches plugin kernels without CUDA's opt-in for large shared
    memory (pytorch/TensorRT#5010), so the CUDA driver limits the dynamic
    ``shared_mem`` of a launch, usually to 48 KiB minus the kernel's static shared
    memory. A constant ``shared_mem`` from ``aot_fn`` over that limit fails the
    engine build for the default tactic of an op without an autotune. For a
    custom tactic or an op with an autotune, it only logs a warning. When the
    limit cannot be read, a warning says so and the launch is not checked (see
    :ref:`kernels_shared_memory_limit`).
    """
    _require_qdp_plugin()

    from torch_tensorrt.kernels._register import register_precompiled_qdp_plugin

    register_precompiled_qdp_plugin(
        op_name=op_name,
        ptx=ptx,
        kernel_name=kernel_name,
        aot_fn=aot_fn,
        eager_fn=eager_fn,
        meta_fn=meta_fn,
        supports_dynamic_shapes=supports_dynamic_shapes,
        requires_output_allocator=requires_output_allocator,
        priority=priority,
        capability_validator=capability_validator,
        schema=schema,
    )


def triton_op(
    op_name: str,
    kernel: Any,
    signature: Dict[str, str],
    constexprs: Dict[str, Any],
    grid: Callable[..., Any],
    meta_fn: Callable[..., Any],
    *,
    extra_args_fn: Optional[Callable[..., Any]] = None,
    eager_fn: Optional[Callable[..., Any]] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    supports_dynamic_shapes: bool = True,
    priority: ConverterPriority = ConverterPriority.STANDARD,
    capability_validator: Optional[Callable[..., Any]] = None,
    schema: Optional[str] = None,
    pointer_alignment: Optional[int] = None,
) -> None:
    """Register a ``@triton.jit`` kernel as a TensorRT AOT QDP plugin.

    This is the Triton analogue of :func:`cuda_kernel_op`: it compiles the
    Triton kernel to PTX at registration time and wires it through the
    same registration funnel as ``ptx_op`` — registering the PyTorch custom op,
    the TRT plugin descriptor, the AOT impl (embedding the PTX), and the
    Torch-TensorRT converter. It removes the hand-written ``@trtp.aot_impl``
    compile boilerplate shown in ``examples/dynamo/aot_plugin.py``.

    Calling convention — the Triton kernel's *runtime* parameters (everything
    except ``tl.constexpr`` args) must be declared in this order::

        (input_ptrs..., extra_scalars..., output_ptrs...)

    and ``signature`` must list those same parameters in the same order. This
    matches the order TensorRT passes tensor pointers and AOT extra args, so no
    PTX rewriting is needed.

    TensorRT's AOT plugin launch gives a kernel at most 48 KiB of dynamic shared
    memory. A kernel that needs more runs through Torch-TensorRT's own
    ``CompiledKernel`` plugin instead, which its runtime library registers. Its
    ``grid`` and ``extra_args_fn`` then get stand-ins for ``trtp.TensorDesc``
    whose ``shape_expr`` supports ``numel()`` and whose dimensions support
    ``is_fake``, ``is_constant`` and ``constant_value()``, and ``+``, ``-``,
    ``*``, ``//``, ``trtp.cdiv``, ``trtp.max`` and ``trtp.min`` with the
    dimension expression first, as in ``x + 1`` and ``trtp.cdiv(x, 64)``.
    Sizes that are static in the graph are constants there, as on the AOT
    path, so ``is_constant`` holds for them. A dimension cannot be
    compared or used as a condition, as in ``x == 1`` or ``if x``.
    Return ints and these expressions themselves; a ``trtp.SymInt32`` wrapper
    is not supported there. Its ``meta_fn`` runs on symbolic sizes, and the
    output shape must not depend on a comparison of sizes: check the inputs with
    ``torch._check`` rather than ``assert`` or ``if``, and use ``torch.sym_min``
    and ``torch.sym_max``. A launch outside these rules runs through the
    ``eager_fn``, and without one conversion fails. A comparison with 0 or 1,
    such as ``a.shape[0] == 1``, is checked only at the smallest input shapes
    the engine allows, so one that changes the output shape only when some
    sizes are 0 or 1 and others are above their minimum is not detected.
    Which path a kernel takes depends on the shared memory Triton gives it on
    the current GPU, so callables written to this contract work on every GPU;
    the AOT path accepts it too.

    Args:
        op_name: qualified op name ``"ns::name"``. After registration
            ``torch.ops.ns.name`` exists and is lowered to the QDP plugin
            during ``torch_tensorrt.compile``.
        kernel: the ``@triton.jit`` kernel function.
        signature: Triton signature for the non-constexpr parameters, in
            declaration order, e.g.
            ``{"x_ptr": "*fp32", "n_elements": "i32", "y_ptr": "*fp32"}``.
        constexprs: ``tl.constexpr`` values baked into the PTX,
            e.g. ``{"BLOCK_SIZE": 256}``.
        grid: ``callable(inputs, outputs) -> int | tuple`` returning the launch
            grid, where ``inputs`` / ``outputs`` are ``trtp.TensorDesc`` objects
            (use ``.shape_expr`` for symbolic dims). Up to three dims are used
            for ``grid_x`` / ``grid_y`` / ``grid_z``.
        meta_fn: the fake / meta kernel used for shape+dtype inference. The
            PyTorch schema is inferred from its type hints unless ``schema`` is
            passed. Triton registrations currently require a Tensor-only Torch
            schema; kernel ``i32`` extras are derived separately from tensor
            descriptors by ``extra_args_fn``.
        extra_args_fn: optional ``callable(inputs, outputs) -> list`` returning
            exactly one runtime argument per scalar signature entry. Every
            value must be an ``int`` or a shape expression (on the AOT path
            also a ``trtp.SymInt32``) and every scalar signature entry must be
            ``i32``. Omit if the kernel has no scalar args.
        eager_fn: optional CUDA eager implementation registered on the torch
            op. Omit if the op is only used through ``torch_tensorrt.compile``.
        num_warps: warps per block for the compiled kernel, and hence the
            launch's threads-per-block. Defaults to Triton's own choice.
        num_stages: software pipelining depth. Defaults to Triton's own choice.
        capability_validator: optional extra predicate gating conversion. It is
            combined with the dtype check derived from ``signature`` — both
            must pass for the op to be lowered to the plugin.
        schema: optional explicit Tensor-only Torch schema. Use this when
            ``meta_fn`` cannot carry complete resolvable type annotations.
        pointer_alignment: byte alignment the kernel may assume for every
            tensor pointer, a power of two from 1 to 256, or None (the default)
            for no assumption beyond each pointer's element alignment. Triton
            specializes pointers only on 16-byte alignment, so 16 or more
            compiles them as 16-byte aligned, letting Triton vectorize loads
            and stores as its JIT does for aligned tensors, and smaller values
            change nothing. TensorRT allocations are aligned, but an engine can
            pass a plugin a view at an odd offset of a fused buffer, such as
            one input of an eliminated concatenation; leave this unset unless
            the graph rules that out.

    ``i32`` extras whose values are constants at engine build time, as static
    shapes make them, and are multiples of 16 are compiled with that fact, as
    Triton's JIT specializes such arguments. The PTX carries no source line
    information, which shortens TensorRT's per-enqueue module load.

    Raises:
        ValueError: if ``signature`` does not exactly match the kernel's runtime
            declaration order, does not follow the calling convention, has an
            unsupported type, disagrees with ``meta_fn``'s tensor arity, or has
            no source for its scalar arguments, or if the kernel needs more
            shared memory than a TensorRT plugin launch provides.
        RuntimeError: if Triton's compiled launch metadata is incomplete or
            requires a feature the TensorRT AOT path cannot reproduce.

    .. note::
        Compilation targets the current CUDA device. Register inside
        ``torch.cuda.device(device)`` for a specific target; conversion rejects
        a different GPU architecture. PTX is embedded exactly as Triton emits
        it, and repeated compilations reuse Triton's own cache.

        This initial implementation compiles a single PTX for the given
        ``signature`` (fixed input dtypes) and ``constexprs`` (single config).
        Inputs whose dtypes don't match the compiled ones are declined at
        conversion time, as are ``hardware_compatible=True`` engines, which
        could run on architectures the PTX does not target. Such inputs can
        fall back to PyTorch only when the surrounding partition and
        ``eager_fn`` permit it. A kernel whose static shared arrays from inline
        assembly leave it less shared memory than it uses is declined too.
        Registration does not see such arrays, so give such a kernel an
        ``eager_fn`` (see :ref:`kernels_shared_memory_limit`). Multi-config
        autotuning and dtype specialization are follow-up work.
    """
    _require_qdp_plugin()

    import torch
    from torch_tensorrt.kernels import _native, _triton
    from torch_tensorrt.kernels._register import (
        analyze_op_schema,
        register_precompiled_qdp_plugin,
        validate_registration,
    )

    validate_registration(
        op_name,
        check_available=True,
        eager_fn=eager_fn,
        capability_validator=capability_validator,
    )
    _triton.validate_compile_options(num_warps, num_stages)
    if not callable(grid):
        raise ValueError(f"grid for triton_op '{op_name}' must be callable.")

    schema_info = analyze_op_schema(
        meta_fn,
        schema,
        require_complete_hints=schema is None,
        tensor_inputs_only=True,
    )

    # Validate before compiling: nothing here needs the kernel built, and every
    # rule it enforces would otherwise surface as wrong numbers, not an error.
    layout = _triton.validate_triton_config(
        op_name,
        kernel,
        signature,
        constexprs,
        (len(schema_info.tensor_arg_names), schema_info.num_outputs),
        extra_args_fn,
    )

    if pointer_alignment is not None:
        _common.validate_pointer_alignment(
            op_name, pointer_alignment, frontend="triton_op"
        )
    artifact = _triton.compile_triton_to_ptx(
        kernel,
        signature,
        constexprs,
        num_warps=num_warps,
        num_stages=num_stages,
        pointer_alignment=pointer_alignment,
    )
    # The AOT launch cannot opt a kernel in to more than 48 KiB, and the plugin can.
    if artifact.shared_mem > _common.AOT_MAX_SHARED_MEM and _native.available():
        max_shared_mem = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).shared_memory_per_block_optin
        if artifact.shared_mem > max_shared_mem:
            raise ValueError(
                f"triton_op '{op_name}' kernel '{artifact.kernel_name}' "
                + _common.shared_mem_limit_message(
                    artifact.shared_mem, max_shared_mem, opt_in=True
                )
                + ". Use smaller tiles or num_stages=1."
            )
        _native.register_triton_kernel(
            _native.TritonKernelLaunch(op_name, artifact, layout, grid, extra_args_fn),
            meta_fn,
            eager_fn,
            schema_info,
            capability_validator=_triton.make_dtype_capability_validator(
                op_name, layout, capability_validator, artifact=artifact, aot=False
            ),
            priority=priority,
            supports_dynamic_shapes=supports_dynamic_shapes,
        )
        _LOGGER.info(
            "triton_op '%s' registered for the %s plugin (kernel: %s, %d bytes of "
            "shared memory)",
            op_name,
            _native.PLUGIN_NAME,
            artifact.kernel_name,
            artifact.shared_mem,
        )
        return
    _triton.check_plugin_shared_memory(op_name, artifact)

    final_validator = _triton.make_dtype_capability_validator(
        op_name, layout, capability_validator, artifact=artifact
    )
    aot_fn = _common.make_pointer_aot_fn(
        op_name,
        layout,
        grid,
        # Triton reports occupancy in warps; TRT wants threads per block.
        (artifact.num_warps * 32, 1, 1),
        artifact.shared_mem,
        extra_args_fn,
        lambda: _triton.validate_target(artifact),
        frontend="triton_op",
    )
    if layout.scalars:
        aot_fn = _triton.specialize_on_constant_extras(
            aot_fn,
            layout,
            _triton.specialization_compiler(
                op_name,
                kernel,
                signature,
                constexprs,
                artifact,
                num_warps=num_warps,
                num_stages=num_stages,
                pointer_alignment=pointer_alignment,
            ),
        )

    register_precompiled_qdp_plugin(
        op_name=op_name,
        ptx=artifact.ptx,
        kernel_name=artifact.kernel_name,
        aot_fn=aot_fn,
        eager_fn=eager_fn,
        meta_fn=meta_fn,
        supports_dynamic_shapes=supports_dynamic_shapes,
        priority=priority,
        capability_validator=final_validator,
        schema=schema_info.schema,
        use_aot_if_available=True,
    )
    _LOGGER.info(
        "triton_op '%s' registered (kernel: %s, target: %s, PTX ISA: %s)",
        op_name,
        artifact.kernel_name,
        artifact.target,
        artifact.ptx_version,
    )


def cutile_op(
    op_name: str,
    kernel: Any,
    signature: Mapping[str, Any],
    meta_fn: Callable[..., Any],
    *,
    grid: Optional[Callable[..., Any]] = None,
    constants: Optional[Mapping[str, Union[bool, int, float]]] = None,
    ndim: int = 1,
    block_size: Optional[Union[int, Sequence[int]]] = None,
    aot_fn: Optional[Callable[..., Any]] = None,
    eager_fn: Optional[Callable[..., Any]] = None,
    arch_override: Optional[str] = None,
    max_ptx_version: Optional[int] = None,
    pointer_alignment: Optional[int] = None,
    static_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    supports_dynamic_shapes: bool = True,
    requires_output_allocator: bool = False,
    priority: ConverterPriority = ConverterPriority.STANDARD,
    capability_validator: Optional[Callable[..., Any]] = None,
    schema: Optional[str] = None,
) -> None:
    """Register a ``@ct.kernel`` cuTile program as a TensorRT AOT QDP plugin.

    The cuTile analogue of :func:`cuda_kernel_op`: compiles the kernel once with
    ``cuda.tile.compilation.export_kernel``, permutes the compiled PTX into
    TensorRT's launch order, and hands the result to :func:`ptx_op`.

    A cuTile kernel declares its *array* parameters first, inputs then outputs,
    followed by its ``ct.Constant`` parameters::

        @ct.kernel
        def relu(x, out, tile_size: ct.Constant[int]): ...

    ``signature`` names the arrays in that order; ``constants`` supplies the
    ``ct.Constant`` values. The cuTile entry-point documentation explains why
    the PTX has to be permuted.

    Args:
        op_name: qualified op name ``"ns::name"``. After registration
            ``torch.ops.ns.name`` exists and is lowered to the QDP plugin
            during ``torch_tensorrt.compile``.
        kernel: the ``@ct.kernel`` program object.
        signature: the kernel's array parameters in declaration order, inputs
            then outputs, mapped to their element type — e.g.
            ``{"x": "fp32", "out": "fp32"}``. Values may be a
            :class:`torch.dtype` or its name (``"float32"``, ``"fp32"``).
        meta_fn: the fake / meta kernel used for shape+dtype inference. The
            PyTorch schema is inferred from its type hints unless ``schema`` is
            passed.
        grid: ``callable(inputs, outputs) -> int | tuple`` returning the launch
            grid in tiles, where ``inputs`` / ``outputs`` are ``trtp.TensorDesc``
            objects (use ``.shape_expr`` for symbolic dims). Up to three dims
            become ``grid_x`` / ``grid_y`` / ``grid_z``. Required unless
            ``aot_fn`` is given, which replaces it.
        constants: ``ct.Constant`` parameter values, in declaration order,
            baked into the compiled symbol — e.g. ``{"tile_size": 256}``. The
            AOT launch path cannot supply runtime scalars, so every non-array
            parameter must be a constant.
        ndim: the rank each array is compiled for. Defaults to 1, matching
            kernels written against a flattened view; a rank-1 array's extent is
            the tensor's element count, so such an op accepts any input shape.
        block_size: one to three block dimensions. Defaults to the ``.reqntid``
            the compiled kernel declares, which is authoritative. Pass this only
            for kernels that declare none and only with the derived ``grid`` path.
        aot_fn: optional replacement for the derived AOT launch
            (``callable(inputs, outputs, tactic) -> (KernelLaunchParams,
            extra_args)``), used instead of ``grid``. The PTX is still permuted,
            so the override must emit extra arguments in cuTile ABI order:
            every input array's extents and strides, then every output's, in a
            ``trtp.SymIntExprs`` container. The wrapper checks the container,
            item type, and count, but the caller owns the values and order. Its
            block dimensions must be static and exactly match the compiled
            kernel's ``.reqntid`` when one is declared; dynamic shared memory
            must be zero.
        eager_fn: optional CUDA eager implementation registered on the torch
            op. Omit if the op is only used through ``torch_tensorrt.compile``.
        arch_override: target architecture such as ``"sm_100"``. Defaults to the
            current device's compute capability. An override for a different
            architecture is a cross-compile, so its PTX cannot be driver-checked
            locally and must be verified on the target device.
        max_ptx_version: explicit ISA ceiling for the embedded PTX, as a
            ``92``-style int (``.version 9.2``), minimum 92. It does not bypass
            the CUDA 13.2+ driver/toolkit requirements. The compiler's header is left
            unchanged by default. A capped candidate is verified by the driver.
        pointer_alignment: byte alignment cuTile may assume for every array's
            base address, a power of two from 1 to 256. The default, None,
            like 1, assumes nothing beyond each array's element alignment.
            16 or more lets cuTile emit 128-bit loads and stores, but the
            caller must guarantee it: TensorRT can bind a plugin to a
            sub-buffer view at a smaller offset, and a violated assumption
            faults or reads wrong data. Such a kernel is compiled without TMA,
            whose descriptors the AOT launch cannot pass.
        static_shapes: the exact shape of each array's tensor, keyed by
            ``signature`` name, for an op that only runs at those shapes. It
            requires ``supports_dynamic_shapes=False`` and the derived ``grid``
            launch. cuTile then also assumes the divisibility of every extent
            and stride, and conversion declines tensors of other shapes.
        capability_validator: optional extra predicate gating conversion. It is
            combined with the dtype check derived from ``signature`` — both must
            pass for the op to be lowered to the plugin.

    Raises:
        ValueError: if ``signature`` disagrees with ``meta_fn``'s arity, names a
            dtype cuTile cannot be compiled for, overlaps ``constants``, or if
            neither / both of ``grid`` and ``aot_fn`` are given.
        RuntimeError: if the compiled kernel's PTX parameter list does not match
            the signature — most often a rank mismatch or a runtime scalar the
            AOT launch path cannot supply.

    .. note::
        Compiles a single PTX for the dtypes in ``signature`` and the values in
        ``constants``. Inputs of other dtypes are declined at conversion time and
        left to PyTorch. Multi-config autotuning is follow-up work.
    """
    _require_qdp_plugin()

    from torch_tensorrt.kernels import _cutile
    from torch_tensorrt.kernels._register import validate_registration

    validate_registration(
        op_name,
        check_available=True,
        eager_fn=eager_fn,
        aot_fn=aot_fn,
        capability_validator=capability_validator,
    )
    schema_info = _cutile.analyze_tensor_schema(op_name, meta_fn, schema)
    raw_constants = {} if constants is None else constants

    # Validate before compiling: nothing here needs the kernel built, and every
    # rule it enforces would otherwise surface as wrong numbers, not an error.
    layout = _cutile.validate_cutile_config(
        op_name,
        signature,
        raw_constants,
        (len(schema_info.tensor_arg_names), schema_info.num_outputs),
        default_ndim=ndim,
        input_names=schema_info.tensor_arg_names,
    )
    constants_dict = dict(raw_constants)

    if aot_fn is None:
        if not callable(grid):
            raise ValueError(
                f"cutile_op '{op_name}' needs a callable grid= to derive the "
                "launch, or a callable aot_fn= to replace it."
            )
    else:
        if grid is not None:
            raise ValueError(
                f"cutile_op '{op_name}' was given both grid= and aot_fn=; the "
                "custom aot_fn builds the whole launch, so grid would be ignored."
            )
        if block_size is not None:
            raise ValueError(
                f"cutile_op '{op_name}' block_size is only used with the derived "
                "grid launch and would be ignored by the custom aot_fn."
            )
    if static_shapes is not None and supports_dynamic_shapes:
        raise ValueError(
            f"cutile_op '{op_name}' static_shapes requires "
            "supports_dynamic_shapes=False, since the kernel assumes those shapes."
        )
    array_facts = _cutile.array_layout_facts(
        op_name,
        layout,
        pointer_alignment=pointer_alignment,
        static_shapes=static_shapes,
        derived_launch=aot_fn is None,
    )

    ptx, kernel_name, reqntid = _cutile.compile_cutile_to_ptx(
        op_name,
        kernel,
        layout,
        constants_dict,
        arch_override,
        max_ptx_version,
        array_facts,
    )

    if aot_fn is None:
        assert grid is not None
        aot_fn = _cutile.make_aot_fn(
            op_name,
            layout,
            grid,
            _cutile.resolve_block_dims(op_name, kernel_name, reqntid, block_size),
        )
    else:
        aot_fn = _cutile.make_checked_aot_fn(
            op_name, kernel_name, layout, reqntid, aot_fn
        )

    # Compilation can execute arbitrary toolchain code, so check again in case
    # it registered the name re-entrantly before handing off to ``ptx_op``.
    validate_registration(op_name, check_available=True)

    # Everything past this point is "register pre-compiled PTX", which is
    # exactly what ptx_op is; the only cuTile-specific addition is the dtype
    # gate derived from the signature.
    ptx_op(
        op_name,
        ptx,
        kernel_name,
        meta_fn=meta_fn,
        eager_fn=eager_fn,
        aot_fn=_common.check_aot_dtypes(
            op_name,
            aot_fn,
            [param.dtype for param in layout.inputs],
            [param.dtype for param in layout.outputs],
        ),
        supports_dynamic_shapes=supports_dynamic_shapes,
        requires_output_allocator=requires_output_allocator,
        priority=priority,
        capability_validator=_cutile.make_dtype_capability_validator(
            op_name, layout, capability_validator, static_shapes
        ),
        schema=schema_info.schema,
    )
    _LOGGER.info("cutile_op '%s' registered (kernel: %s)", op_name, kernel_name)


def cutedsl_op(
    op_name: str,
    kernel: Any,
    signature: Dict[str, str],
    meta_fn: Callable[..., Any],
    *,
    grid: Callable[..., Any],
    block_size: Union[int, Sequence[int]],
    constants: Optional[Mapping[str, Any]] = None,
    extra_args_fn: Optional[Callable[..., Any]] = None,
    eager_fn: Optional[Callable[..., Any]] = None,
    shared_mem: int = 0,
    pointer_alignment: Optional[Union[int, Mapping[str, int]]] = None,
    supports_dynamic_shapes: bool = True,
    priority: ConverterPriority = ConverterPriority.STANDARD,
    capability_validator: Optional[Callable[..., Any]] = None,
    schema: Optional[str] = None,
) -> None:
    """Register a pointer-based NVIDIA CuTe DSL kernel as a TensorRT AOT plugin.

    ``kernel`` is a ``@cute.kernel`` function. ``signature`` lists its runtime
    parameters in declaration order: input pointers, optional ``i32`` extras,
    then output pointers. For example, ``{"x": "*fp32", "n": "i32", "y": "*fp32"}``.
    ``constants`` supplies all ``cutlass.Constexpr`` parameters.

    ``meta_fn`` describes a functional, Tensor-only Torch op. ``grid(inputs,
    outputs)`` computes up to three launch dimensions from TensorRT descriptors;
    ``extra_args_fn(inputs, outputs)`` returns one int or ``trtp.SymInt32`` per
    scalar parameter. Use symbolic shapes in both callbacks for dynamic inputs.
    ``block_size`` is a static CUDA thread count or tuple. ``shared_mem`` is the
    required dynamic shared-memory size in bytes. The CUDA driver limits it,
    usually to 48 KiB minus the kernel's static ``.shared`` arrays, because
    TensorRT launches plugin kernels without CUDA's opt-in (pytorch/TensorRT#5010).
    A larger op is not lowered, and without an ``eager_fn`` registration raises
    ``RuntimeError`` (see :ref:`kernels_shared_memory_limit`). ``eager_fn``
    optionally defines the op's CUDA implementation outside TensorRT.

    ``pointer_alignment`` is the byte alignment CuTe may assume for every tensor
    pointer, a power of two from 1 to 256, or a mapping from pointer names to
    alignments. The default, None, and a mapping's unlisted pointers assume
    each pointer's element size, which every tensor of that dtype meets
    (CuTe's vectorized copies need at least that).
    Declaring 16 lets CuTe emit 128-bit vectorized loads and stores, but the
    caller must guarantee every bound buffer meets it, since a misaligned
    pointer faults at runtime; TensorRT can bind sub-buffer views at smaller
    offsets.

    Compilation targets the current CUDA device with fixed pointer dtypes.
    Kernels may construct CuTe tensors from their pointers, but descriptor
    arguments, clusters, and compiler-added workspaces are unsupported. The op
    is not lowered when ``hardware_compatible=True``, because its PTX is tied to
    the registering GPU's architecture. The resulting engine embeds PTX and does
    not need CuTe DSL at runtime. Set ``TORCH_TENSORRT_CUTEDSL_CACHE_DIR`` to
    reuse compiled PTX across processes. Requires ``nvidia-cutlass-dsl>=4.8.1,<5``.
    """
    _require_qdp_plugin()

    from torch_tensorrt.kernels import _cutedsl
    from torch_tensorrt.kernels._register import (
        analyze_op_schema,
        validate_registration,
    )

    validate_registration(
        op_name,
        check_available=True,
        eager_fn=eager_fn,
        capability_validator=capability_validator,
    )
    if not callable(grid):
        raise ValueError(f"cutedsl_op '{op_name}' grid must be callable.")
    block = _common.normalize_block_dims(op_name, block_size, frontend="cutedsl_op")
    if (
        isinstance(shared_mem, bool)
        or not isinstance(shared_mem, int)
        or not 0 <= shared_mem < 2**31
    ):
        raise ValueError("cutedsl_op shared_mem must be a non-negative i32 byte count.")
    schema_info = analyze_op_schema(
        meta_fn,
        schema,
        require_complete_hints=schema is None,
        tensor_inputs_only=True,
    )
    constants = {} if constants is None else constants
    layout = _cutedsl.validate_config(
        op_name,
        kernel,
        signature,
        constants,
        (len(schema_info.tensor_arg_names), schema_info.num_outputs),
        extra_args_fn,
    )
    alignments = _cutedsl.normalize_pointer_alignment(
        op_name, layout, pointer_alignment
    )
    artifact = _cutedsl.compile_to_ptx(
        kernel, constants, layout, block, shared_mem, alignments
    )
    _common.require_eager_fn_above_shared_mem_limit(
        op_name,
        "cutedsl_op",
        artifact.shared_mem,
        eager_fn,
        artifact.max_shared_mem,
    )

    ptx_op(
        op_name,
        artifact.ptx,
        artifact.kernel_name,
        meta_fn,
        eager_fn,
        _common.make_pointer_aot_fn(
            op_name,
            layout,
            grid,
            artifact.block,
            artifact.shared_mem,
            extra_args_fn,
            lambda: _cutedsl.validate_target(artifact),
            frontend="cutedsl_op",
        ),
        supports_dynamic_shapes=supports_dynamic_shapes,
        priority=priority,
        capability_validator=_cutedsl.make_capability_validator(
            op_name, layout, artifact, capability_validator
        ),
        schema=schema_info.schema,
    )
    _LOGGER.info(
        "cutedsl_op '%s' registered (kernel: %s)", op_name, artifact.kernel_name
    )
