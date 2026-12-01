"""cuTile backend for ``torch_tensorrt.kernels.cutile_op``.

Compiles a ``@ct.kernel`` cuTile program ahead of time and reshapes the result
into what TensorRT's AOT Quick Deployable Plugin launcher expects.

Pipeline
--------
1. **Signature validation** — the ``signature`` names the kernel's array
   parameters (inputs then outputs) and ``constants`` the ``ct.Constant[...]``
   parameters that follow them. Both are checked against the op's arity before
   anything is compiled.
2. **CUBIN compilation** — ``cuda.tile.compilation.export_kernel`` builds a
   CUBIN for a ``KernelSignature`` of ``ArrayConstraint`` / ``ConstantConstraint``
   entries derived from the signature.
3. **PTX extraction** — the CUBIN embeds its PTX in a debug section; it is
   recovered from the raw ELF bytes.
4. **Parameter reordering** — the cuTile kernel ABI groups parameters per array
   as ``(ptr, extents..., strides...)``, in declaration order. TRT's AOT
   launcher passes ``(input_ptrs..., extra_args..., output_ptrs...)``. The
   ``.entry`` parameter list is permuted so the two agree, and
   :func:`build_extra_args` produces the matching extents / strides.

Every step that could silently bind the wrong argument raises instead. A
misordered launch does not fail — the kernel reads whatever TensorRT happened
to place in those slots and returns plausible-looking garbage.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import io
import logging
import math
import re
import struct
import subprocess
import threading
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch_tensorrt.kernels import _common

if TYPE_CHECKING:
    from torch_tensorrt.kernels._register import OpSchemaInfo

_LOGGER = logging.getLogger(__name__)

# Short element-type spellings accepted in a ``signature``, mapped to the torch
# dtype name. Any torch dtype name is also accepted directly, so this only has
# to cover the abbreviations; both cuTile and torch spell the canonical names
# identically ("float32", "bfloat16", ...), which is what lets a single name
# serve for the dtype lookup and the ``cuda.tile`` attribute lookup.
_DTYPE_ALIASES = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "fp64": "float64",
    "i1": "bool",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
}


def _dtype_name(dtype: torch.dtype) -> str:
    """``torch.bfloat16`` -> ``"bfloat16"`` — also the ``cuda.tile`` attribute."""
    return str(dtype).rsplit(".", 1)[-1]


class ArrayParam(NamedTuple):
    """One array parameter of a cuTile kernel, decoded from ``signature``."""

    name: str
    dtype: torch.dtype
    ndim: int

    @property
    def num_slots(self) -> int:
        """cuTile array ABI: ``ptr`` + one extent and one stride per dimension.

        The single statement of that shape. :func:`cutile_param_order` places
        the slots and :func:`build_extra_args` fills the non-pointer ones, so
        the two must agree on this count.
        """
        return 1 + 2 * self.ndim


class SignatureLayout(NamedTuple):
    """A ``signature`` split into the op's input and output arrays."""

    inputs: List[ArrayParam]
    outputs: List[ArrayParam]

    @property
    def arrays(self) -> List[ArrayParam]:
        """All arrays in kernel-declaration order: inputs, then outputs."""
        return self.inputs + self.outputs

    @property
    def num_slots(self) -> int:
        return sum(p.num_slots for p in self.arrays)


_NDIM_SUFFIX_RE = re.compile(r"^(?P<element>[^\[\]]+)\[(?P<ndim>\d+)\]$")


def _parse_array_type(name: str, spelling: Any, default_ndim: int) -> ArrayParam:
    """Decode one ``signature`` entry into a dtype and a rank.

    Accepts a :class:`torch.dtype`, a dtype name (``"float32"``) or one of the
    :data:`_DTYPE_ALIASES` abbreviations (``"fp32"``), each optionally carrying
    an explicit rank as ``"fp32[2]"`` for kernels whose arrays differ in rank.
    """
    ndim = default_ndim
    if isinstance(spelling, torch.dtype):
        dtype: Optional[torch.dtype] = spelling
    else:
        text = str(spelling).strip()
        suffix = _NDIM_SUFFIX_RE.match(text)
        if suffix is not None:
            text, ndim = suffix.group("element").strip(), int(suffix.group("ndim"))
        canonical = _DTYPE_ALIASES.get(text.lower(), text.lower())
        candidate = getattr(torch, canonical, None)
        dtype = candidate if isinstance(candidate, torch.dtype) else None

    if dtype is None:
        raise ValueError(
            f"cutile_op signature entry '{name}' has unknown element type "
            f"{spelling!r}. cuTile must be told the exact dtype to compile for; "
            f"pass a torch.dtype, a dtype name such as 'float32', or one of: "
            f"{', '.join(sorted(_DTYPE_ALIASES))}."
        )
    if ndim < 1:
        raise ValueError(
            f"cutile_op signature entry '{name}' declares rank {ndim}; "
            "cuTile arrays have rank >= 1."
        )
    _common.to_trt_dtype(dtype)
    return ArrayParam(name, dtype, ndim)


def analyze_tensor_schema(
    op_name: str, meta_fn: Callable[..., Any], schema: Optional[str]
) -> OpSchemaInfo:
    """Apply cuTile's exact parameter contract to the shared Tensor-only schema."""
    from torch_tensorrt.kernels._register import (
        analyze_op_schema,
        validate_registration,
    )

    validate_registration(op_name)
    info = analyze_op_schema(
        meta_fn, schema, require_complete_hints=True, tensor_inputs_only=True
    )
    parsed = torch._C.parse_schema(f"{op_name}{info.schema}")
    if any(
        arg.alias_info is not None or arg.has_default_value()
        for arg in parsed.arguments
    ) or any(ret.alias_info is not None for ret in parsed.returns):
        raise ValueError(
            f"cutile_op '{op_name}' does not support aliased, mutable, or "
            "defaulted Tensor schemas."
        )
    meta_params = list(inspect.signature(meta_fn).parameters.values())
    schema_names = info.tensor_arg_names
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    if tuple(param.name for param in meta_params) != schema_names or any(
        param.kind not in positional or param.default is not inspect.Parameter.empty
        for param in meta_params
    ):
        raise ValueError(
            f"cutile_op '{op_name}' meta_fn parameters must exactly match the "
            f"schema's positional inputs {list(schema_names)}."
        )
    if schema is not None:
        # An explicit schema permits unannotated callbacks, but cannot contradict
        # an output count that their complete annotations already establish.
        try:
            inferred = torch.library.infer_schema(meta_fn, mutates_args=())
        except Exception:
            inferred = None
        if (
            inferred is not None
            and len(torch._C.parse_schema(f"{op_name}{inferred}").returns)
            != info.num_outputs
        ):
            raise ValueError(
                f"cutile_op '{op_name}' schema declares {info.num_outputs} "
                "outputs but meta_fn annotations declare a different count."
            )
    return info


def validate_kernel_parameters(
    op_name: str,
    kernel: Any,
    layout: SignatureLayout,
    constants: Mapping[str, Any],
) -> None:
    """Require the declarative parameter order to match the ``@ct.kernel``."""
    pyfunc = getattr(kernel, "_pyfunc", None)
    if not callable(pyfunc):
        raise ValueError(
            f"cutile_op '{op_name}' kernel must be a cuda.tile @ct.kernel object "
            "with inspectable parameter metadata."
        )
    try:
        declared = inspect.signature(pyfunc).parameters.values()
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cutile_op '{op_name}' kernel must be a cuda.tile @ct.kernel object "
            "with inspectable parameter metadata."
        ) from exc

    params = list(declared)
    expected = [param.name for param in layout.arrays] + list(constants)
    actual = [param.name for param in params]
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    if actual != expected or any(param.kind not in positional for param in params):
        raise ValueError(
            f"cutile_op '{op_name}' declares parameters {expected}, but the "
            f"@ct.kernel declares {actual}. signature= arrays must come first "
            "(inputs then outputs), followed by constants=, all in exact "
            "declaration order."
        )


def validate_cutile_config(
    op_name: str,
    signature: Mapping[str, Any],
    constants: Mapping[str, Any],
    arity: Tuple[int, int],
    default_ndim: int = 1,
    input_names: Optional[Sequence[str]] = None,
) -> SignatureLayout:
    """Check a ``cutile_op`` registration and return its signature layout.

    ``signature`` lists the kernel's array parameters in declaration order,
    inputs first then outputs; ``ct.Constant`` parameters are not part of it.
    ``arity`` is the ``(tensor inputs, outputs)`` of the op being registered and
    is what decides where the inputs end.

    Everything here is answerable before anything is compiled, and every rule,
    left unchecked, produces wrong numbers rather than an error.
    """
    if isinstance(default_ndim, bool) or not isinstance(default_ndim, int):
        raise ValueError(
            f"cutile_op '{op_name}' ndim must be an integer; got {default_ndim!r}."
        )
    if default_ndim < 1:
        raise ValueError(
            f"cutile_op '{op_name}' was given ndim={default_ndim}; "
            "cuTile arrays have rank >= 1."
        )

    if not isinstance(signature, Mapping) or not isinstance(constants, Mapping):
        raise ValueError(
            f"cutile_op '{op_name}' signature and constants must be mappings."
        )

    for kind, values in (("signature", signature), ("constants", constants)):
        invalid = [name for name in values if not isinstance(name, str) or not name]
        if invalid:
            raise ValueError(
                f"cutile_op '{op_name}' {kind} has invalid parameter names: {invalid}."
            )

    overlap = sorted(set(signature) & set(constants))
    if overlap:
        raise ValueError(
            f"cutile_op '{op_name}' declares {overlap} in both signature and "
            "constants. Array parameters belong in signature; ct.Constant "
            "parameters belong in constants."
        )

    for name, value in constants.items():
        if type(value) not in (bool, int, float):
            raise ValueError(
                f"cutile_op '{op_name}' constant '{name}' is {value!r}; cuTile "
                "ct.Constant values must be bool, int, or float."
            )

    params = [
        _parse_array_type(name, spelling, default_ndim)
        for name, spelling in signature.items()
    ]
    if not params:
        raise ValueError(
            f"cutile_op '{op_name}' signature is empty; it must declare the "
            "kernel's array parameters (inputs then outputs) in declaration "
            "order. Scalars belong in constants=, not signature=."
        )

    num_inputs, num_outputs = arity
    if num_inputs + num_outputs != len(params):
        raise ValueError(
            f"cutile_op '{op_name}' signature declares {len(params)} array "
            f"parameter(s) ({', '.join(p.name for p in params)}) but the op "
            f"takes {num_inputs} tensor input(s) and returns {num_outputs} "
            "output(s). The signature must list every input array followed "
            "by every output array."
        )

    layout = SignatureLayout(inputs=params[:num_inputs], outputs=params[num_inputs:])
    declared_inputs = tuple(param.name for param in layout.inputs)
    if input_names is not None and declared_inputs != tuple(input_names):
        raise ValueError(
            f"cutile_op '{op_name}' signature input order {list(declared_inputs)} "
            f"does not match the Torch schema input order {list(input_names)}. "
            "These names and their order must match so TensorRT binds each "
            "pointer to the intended kernel parameter."
        )
    return layout


def _static_shape_validator(
    op_name: str,
    layout: SignatureLayout,
    static_shapes: Mapping[str, Sequence[int]],
    user_validator: Optional[Callable[..., bool]],
) -> Callable[..., bool]:
    """Decline tensors whose shapes differ from the ones the kernel assumes."""
    expected = [tuple(static_shapes[param.name]) for param in layout.arrays]

    def _value(node: Any) -> Any:
        meta = getattr(node, "meta", None)
        return meta.get("val") if isinstance(meta, dict) else None

    def _shape(value: Any) -> Optional[Tuple[Optional[int], ...]]:
        if not isinstance(value, torch.Tensor):
            return None
        # A symbolic dimension can take other values, so it never matches.
        return tuple(dim if isinstance(dim, int) else None for dim in value.shape)

    def _validator(node: Any, settings: Any = None) -> bool:
        if user_validator is not None and not user_validator(node, settings):
            return False
        produced = _value(node)
        values = [_value(arg) for arg in getattr(node, "args", ())]
        values += list(produced) if isinstance(produced, (tuple, list)) else [produced]
        actual = [_shape(value) for value in values]
        if actual != expected:
            _LOGGER.warning(
                "Not lowering '%s' to its cuTile plugin: tensor shapes %s differ "
                "from the static_shapes %s it was compiled for.",
                op_name,
                actual,
                expected,
            )
            return False
        return True

    return _validator


def make_dtype_capability_validator(
    op_name: str,
    layout: SignatureLayout,
    user_validator: Optional[Callable[..., bool]] = None,
    static_shapes: Optional[Mapping[str, Sequence[int]]] = None,
) -> Callable[..., bool]:
    """Require tensor metadata matching every compiled cuTile array.

    With ``static_shapes``, also require exactly those tensor shapes.
    """
    if static_shapes is not None:
        user_validator = _static_shape_validator(
            op_name, layout, static_shapes, user_validator
        )
    return _common.make_dtype_capability_validator(
        op_name,
        "cuTile",
        [param.dtype for param in layout.inputs],
        [param.dtype for param in layout.outputs],
        user_validator,
    )


def cutile_param_order(layout: SignatureLayout) -> Tuple[int, ...]:
    """The permutation mapping TensorRT's slot order onto cuTile's.

    cuTile declares, for each array in kernel order, ``(ptr, extents...,
    strides...)``. TensorRT's AOT launcher fills the parameter slots with
    ``(input_ptrs..., extra_args..., output_ptrs...)``. ``permutation[i]`` is
    the cuTile parameter index that must be moved into physical slot ``i``, so
    the extras land exactly where :func:`build_extra_args` puts them: every
    input's extents and strides, then every output's.
    """
    offsets: List[int] = []
    total = 0
    for param in layout.arrays:
        offsets.append(total)
        total += param.num_slots

    def pointer(index: int) -> int:
        return offsets[index]

    def extents_strides(index: int) -> range:
        start = offsets[index] + 1
        return range(start, start + 2 * layout.arrays[index].ndim)

    inputs = range(len(layout.inputs))
    outputs = range(len(layout.inputs), len(layout.arrays))
    return tuple(
        [pointer(i) for i in inputs]
        + [slot for i in inputs for slot in extents_strides(i)]
        + [slot for i in outputs for slot in extents_strides(i)]
        + [pointer(i) for i in outputs]
    )


# ---------------------------------------------------------------------------
# PTX post-processing
# ---------------------------------------------------------------------------

_ELF_MAGIC = b"\x7fELF"

_UNSUPPORTED_LAUNCH_RE = re.compile(
    r"\.(?:maxntid|explicitcluster|reqnctapercluster|maxclusterrank)\b"
)
_PTX_VERSION_RE = re.compile(r"\.version\s+(\d+)\.(\d+)")


def _elf_section(cubin: bytes, wanted: bytes) -> Optional[bytes]:
    """Return one named ELF64 section, or ``None`` for malformed/ambiguous data."""
    if len(cubin) < 64 or cubin[:4] != _ELF_MAGIC or cubin[4] != 2:
        return None
    if cubin[5] == 1:
        byte_order = "<"
    elif cubin[5] == 2:
        byte_order = ">"
    else:
        return None

    try:
        section_offset = struct.unpack_from(f"{byte_order}Q", cubin, 40)[0]
        entry_size, count, names_index = struct.unpack_from(
            f"{byte_order}HHH", cubin, 58
        )
    except struct.error:
        return None
    if (
        entry_size < 64
        or count == 0
        or names_index >= count
        or section_offset > len(cubin)
        or count > (len(cubin) - section_offset) // entry_size
    ):
        return None

    def _header(index: int) -> Optional[Tuple[int, int, int, int]]:
        offset = section_offset + index * entry_size
        try:
            name, section_type = struct.unpack_from(f"{byte_order}II", cubin, offset)
            data_offset, size = struct.unpack_from(
                f"{byte_order}QQ", cubin, offset + 24
            )
        except struct.error:
            return None
        # SHT_NOBITS (8), such as CUDA shared memory, reserves memory without
        # occupying bytes in the CUBIN. Its size need not fit inside the file.
        if section_type != 8 and (
            data_offset > len(cubin) or size > len(cubin) - data_offset
        ):
            return None
        return name, section_type, data_offset, size

    names_header = _header(names_index)
    if names_header is None:
        return None
    _, names_type, names_offset, names_size = names_header
    if names_type == 8:
        return None
    names = cubin[names_offset : names_offset + names_size]

    matches = []
    for index in range(count):
        header = _header(index)
        if header is None:
            return None
        name_offset, section_type, data_offset, size = header
        if name_offset >= len(names):
            return None
        name_end = names.find(b"\x00", name_offset)
        if name_end < 0:
            return None
        if names[name_offset:name_end] == wanted:
            if section_type == 8:
                return None
            matches.append(cubin[data_offset : data_offset + size])
    return matches[0] if len(matches) == 1 else None


def extract_ptx_from_cubin(cubin: bytes) -> Optional[str]:
    """Recover the PTX cuTile embeds in a CUBIN's debug section.

    Reading the embedded debug text is a compatibility workaround.
    ``export_kernel`` currently offers only ``output_format="cubin"`` /
    ``"tileir_bytecode"``. A public ``"ptx"`` output would remove this need.
    Until then, reading the complete ``.nv_debug_ptx_txt`` ELF section avoids
    truncating module initializers or helper functions around the entry point.
    """
    section = _elf_section(cubin, b".nv_debug_ptx_txt")
    if section is None:
        return None
    start = section.find(b".version")
    if start < 0 or section.find(b".version", start + 1) >= 0:
        return None
    try:
        text = section[start:].rstrip(b"\x00").replace(b"\x00", b"\n").decode()
    except UnicodeDecodeError:
        return None
    return "\n".join(line for line in text.splitlines() if line.strip()) + "\n"


def reorder_entry_params(
    ptx: str, order: Sequence[int], parsed: Optional[_common.ParsedEntry] = None
) -> str:
    """Permute the ``.entry`` parameter declarations so slot ``i`` holds ``order[i]``.

    Only the declaration list is rewritten; the body keeps referring to each
    parameter by its own name, so moving the declarations is what changes which
    incoming argument each name binds to. ``parsed`` reuses an earlier
    :func:`_common.parse_entry` result rather than re-scanning the whole module.
    """
    if parsed is None:
        parsed = _common.parse_entry(ptx)
    match, _name, params = parsed
    if match is None:
        raise RuntimeError(
            "cuTile PTX has no '.entry' declaration to reorder; the compiled "
            "kernel cannot be wired to TensorRT's AOT launch."
        )
    if len(params) != len(order):
        raise RuntimeError(
            f"cuTile PTX entry declares {len(params)} parameter(s) but the "
            f"reorder expects {len(order)}."
        )
    reordered = ",\n\t".join(params[i] for i in order)
    return (
        ptx[: match.start()]
        + match.group(1)
        + "\n\t"
        + reordered
        + "\n"
        + match.group(4)
        + ptx[match.end() :]
    )


def unsupported_launch_directive(ptx: str) -> Optional[str]:
    """Return a PTX launch contract this frontend cannot represent, if any."""
    uncommented = _common.mask_ptx_comments(ptx)
    entry, _, _ = _common.parse_entry(uncommented)
    if entry is None:
        return None
    body_start = uncommented.find("{", entry.end())
    if body_start < 0:
        return None
    match = _UNSUPPORTED_LAUNCH_RE.search(uncommented, entry.end(), body_start)
    return match.group() if match is not None else None


def parse_ptx_version(ptx: str) -> Optional[int]:
    """``.version 9.3`` -> ``93``, the encoding used for ISA comparisons."""
    match = _PTX_VERSION_RE.search(_common.mask_ptx_comments(ptx))
    if match is None:
        return None
    return int(match.group(1)) * 10 + int(match.group(2))


def cap_ptx_version(ptx: str, max_version: int) -> str:
    """Lower the ``.version`` header to ``max_version`` if it exceeds it.

    Only reached when a caller passes ``max_ptx_version=``; nothing lowers a
    header on its own. See :func:`verify_driver_accepts_ptx` for why.
    """
    emitted = parse_ptx_version(ptx)
    if emitted is None or emitted <= max_version:
        return ptx
    return set_ptx_version(ptx, max_version)


def set_ptx_version(ptx: str, version: int) -> str:
    """Rewrite the ``.version`` header, e.g. ``90`` -> ``.version 9.0``."""
    match = _PTX_VERSION_RE.search(_common.mask_ptx_comments(ptx))
    if match is None:
        return ptx
    replacement = f".version {version // 10}.{version % 10}"
    return ptx[: match.start()] + replacement + ptx[match.end() :]


def _cutile_driver_version() -> Tuple[int, int]:
    """Query the loaded driver, including any configured compatibility libraries."""
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        from cuda import cuda

    status, version = cuda.cuDriverGetVersion()
    if int(status) != 0 or version <= 0:
        raise RuntimeError("could not query the loaded CUDA driver API version")
    return version // 1000, (version % 1000) // 10


def _cutile_compiler_version() -> Tuple[int, int]:
    """Inspect the compiler selected by cuTile, not nvcc or torch.version.cuda."""
    from cuda.tile._compile import _find_compiler_bin

    compiler = _find_compiler_bin()
    path = getattr(compiler, "path", compiler)
    result = subprocess.run(
        [str(path), "--version"], check=True, capture_output=True, text=True, timeout=10
    )
    match = re.search(r"release\s+(\d+)\.(\d+)", result.stdout + result.stderr)
    if match is None:
        raise RuntimeError(f"could not determine CUDA Toolkit version of {path}")
    return int(match[1]), int(match[2])


def validate_cutile_toolchain(op_name: str) -> Tuple[int, int]:
    """Require CUDA 13.2+ and a driver that supports the compiler's PTX ISA."""
    try:
        driver = _cutile_driver_version()
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"cutile_op '{op_name}': cannot determine driver PTX support: {exc}"
        ) from exc
    driver_label = f"{driver[0]}.{driver[1]}"
    if driver < (13, 2):
        raise RuntimeError(
            f"cutile_op '{op_name}' requires CUDA Toolkit 13.2+ and a loaded "
            f"driver supporting PTX ISA 9.2+ (CUDA driver API 13.2+); detected "
            f"driver CUDA {driver_label}. Upgrade the driver or configure supported "
            "CUDA forward-compatibility libraries. Installing a newer toolkit "
            "alone does not upgrade the driver's PTX JIT compiler."
        )
    guidance = (
        f"Use CUDA Toolkit 13.2 through {driver_label} with matching tileiras, "
        "ptxas, and libnvvm components to generate PTX supported by this driver. "
        "Select the matching compiler through cuTile's compiler discovery "
        "(PATH/CUDA_HOME or matching Python compiler packages)."
    )
    try:
        compiler = _cutile_compiler_version()
    except (
        ImportError,
        AttributeError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        raise RuntimeError(
            f"cutile_op '{op_name}': cannot inspect the selected tileiras compiler: "
            f"{exc}. {guidance}"
        ) from exc
    if compiler < (13, 2) or compiler > driver:
        raise RuntimeError(
            f"cutile_op '{op_name}': selected tileiras CUDA {compiler[0]}.{compiler[1]} "
            f"is incompatible with this frontend and driver CUDA {driver_label}. "
            + guidance
        )
    _LOGGER.info(
        "cutile_op '%s': driver CUDA %s, tileiras CUDA %s.%s. %s",
        op_name,
        driver_label,
        *compiler,
        guidance,
    )
    return driver


def verify_driver_accepts_ptx(op_name: str, kernel_name: str, ptx: str) -> None:
    """Fail unless the running driver JITs the exact PTX that will be embedded.

    ``tileiras`` emits the ISA of the toolkit it was built against, which can be
    newer than the installed driver loads. Nothing catches that on its own:
    TensorRT builds the engine happily, and at inference the plugin fails with
    ``onShapeChange status -1`` on stderr while ``enqueue`` still returns -- so
    the model silently produces garbage. Verifying here, against the same
    ``cuModuleLoadData`` the driver will use later, is what makes the mismatch
    visible at registration.

    Lowering a PTX header does not prove semantic compatibility, so this helper
    never rewrites it automatically. A caller may explicitly opt into a header
    ceiling with ``max_ptx_version``; that candidate is still verified here.
    """
    try:
        from cuda.bindings import driver as cuda
    except ImportError:  # cuda-python < 12.8
        from cuda import cuda

    try:
        err, _ = _common.load_ptx(ptx, kernel_name)
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"cutile_op '{op_name}' could not verify the PTX for kernel "
            f"'{kernel_name}' with the CUDA driver; refusing to embed unchecked "
            "code. Ensure CUDA is initialized and cuda-python is installed."
        ) from exc

    if err == cuda.CUresult.CUDA_SUCCESS:
        return

    error_name = str(err).split(".")[-1].split(":")[0]
    emitted = parse_ptx_version(ptx)
    version = (
        f" PTX ISA {emitted // 10}.{emitted % 10}" if emitted is not None else " PTX"
    )
    raise RuntimeError(
        f"cutile_op '{op_name}': the CUDA driver could not load{version} and "
        f"resolve kernel '{kernel_name}' ({error_name}). Align the CUDA driver "
        "with the cuda-tile toolchain and ensure the compiled entry is present. "
        "If you have independently verified compatibility, max_ptx_version= can "
        "explicitly cap the header before this check."
    )


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


def _cutile_import() -> Any:
    """Import ``cuda.tile``, raising an actionable error if it is unavailable."""
    try:
        import cuda.tile as ct

        return ct
    except ImportError as exc:
        raise ImportError(
            "cuda-tile is required for cutile_op plugins. "
            "Install it with: pip install 'cuda-tile>=1.3,<2'"
        ) from exc


def _cutile_dtype(ct: Any, dtype: torch.dtype) -> Any:
    """The ``cuda.tile`` dtype object matching a torch dtype.

    Both spell the canonical names identically, so the torch name is also the
    attribute name; looking it up with ``getattr`` means a dtype this cuda-tile
    build does not expose raises here rather than deep inside the compiler.
    """
    value = getattr(ct, _dtype_name(dtype), None)
    if value is None:
        raise ValueError(f"cuTile has no dtype corresponding to {dtype}.")
    return value


def _default_arch() -> str:
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _should_verify_ptx(arch_override: Optional[str]) -> bool:
    """Whether the compiled target can be meaningfully loaded on this device."""
    if arch_override is None:
        return True
    return torch.cuda.is_available() and arch_override == _default_arch()


def array_layout_facts(
    op_name: str,
    layout: SignatureLayout,
    *,
    pointer_alignment: Optional[int] = None,
    static_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    derived_launch: bool = True,
) -> List[Dict[str, Any]]:
    """``ArrayConstraint`` assumptions that hold for every launch, per array.

    The derived launch passes TensorRT's dense row-major extents and strides
    (:func:`build_extra_args`), so the last stride is always 1. Static shapes
    also fix each extent and stride; their divisibility facts follow cuTile's
    own JAX integration: extents by 16 elements, strides by 16 bytes. A base
    address alignment is the caller's promise, since TensorRT can bind a plugin
    to a sub-buffer view at a smaller offset; ``None`` and 1 promise none.
    """
    if pointer_alignment is not None:
        _common.validate_pointer_alignment(
            op_name, pointer_alignment, frontend="cutile_op"
        )
    names = [param.name for param in layout.arrays]
    if static_shapes is not None:
        if not isinstance(static_shapes, Mapping) or set(static_shapes) != set(names):
            raise ValueError(
                f"cutile_op '{op_name}' static_shapes must map exactly the "
                f"signature's arrays {names} to their tensor shapes."
            )
        for param in layout.arrays:
            shape = static_shapes[param.name]
            if (
                isinstance(shape, (str, bytes))
                or not isinstance(shape, Sequence)
                or any(
                    isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
                    for dim in shape
                )
                or (param.ndim != 1 and len(shape) != param.ndim)
            ):
                raise ValueError(
                    f"cutile_op '{op_name}' static_shapes['{param.name}'] must be a "
                    f"sequence of non-negative ints with {param.ndim} dimension(s) "
                    f"(or any shape for a rank-1 array); got {shape!r}."
                )
        if not derived_launch:
            raise ValueError(
                f"cutile_op '{op_name}' static_shapes describes the derived grid "
                "launch; a custom aot_fn supplies its own extents and strides."
            )
    facts: List[Dict[str, Any]] = []
    for param in layout.arrays:
        fact: Dict[str, Any] = {}
        if pointer_alignment is not None and pointer_alignment > 1:
            fact["base_addr_divisible_by"] = pointer_alignment
        if derived_launch:
            fact["stride_constant"] = (None,) * (param.ndim - 1) + (1,)
        if static_shapes is not None:
            shape = static_shapes[param.name]
            # A rank-1 array is the flattened view build_extra_args describes.
            extents = [math.prod(shape)] if param.ndim == 1 else list(shape)
            strides = [math.prod(extents[i + 1 :]) for i in range(param.ndim)]
            vector = max(1, 16 // param.dtype.itemsize)
            fact["stride_constant"] = tuple(
                1 if stride == 1 else None for stride in strides
            )
            fact["stride_divisible_by"] = tuple(
                vector if stride != 1 and stride % vector == 0 else 1
                for stride in strides
            )
            fact["shape_divisible_by"] = tuple(
                16 if extent % 16 == 0 else 1 for extent in extents
            )
        facts.append(fact)
    return facts


# Serializes the process-wide patch of cuTile's view load and store code
# generation; see _without_tma.
_TMA_LOCK = threading.RLock()


def _tma_hints() -> Optional[Tuple[Any, ...]]:
    """cuTile's view load and store operations, or ``None`` if they moved.

    Their ``allow_tma`` argument becomes the bytecode hint that keeps an
    operation from using TMA. The pointer loads and stores that ``ct.gather``
    and ``ct.scatter`` compile to never use TMA, and tileiras rejects the hint
    on them.
    """
    try:
        from cuda.tile._ir.ops import TileLoad, TileStore

        operations = (TileLoad, TileStore)
        for operation in operations:
            fields = {field.name for field in dataclasses.fields(operation)}
            # The class's own method, so restoring it leaves the class as it was.
            method = vars(operation)["generate_bytecode"]
            parameters = list(inspect.signature(method).parameters)
            if "allow_tma" not in fields or parameters != ["self", "ctx"]:
                return None
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return None
    return operations


def _view_without_tma(generate_bytecode: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a view operation's code generation to pass ``allow_tma=False``."""

    def without_tma(self: Any, ctx: Any) -> Any:
        allow_tma = self.allow_tma
        self.allow_tma = False
        try:
            return generate_bytecode(self, ctx)
        finally:
            # The operation belongs to the kernel's IR; leave it as it was.
            self.allow_tma = allow_tma

    return without_tma


@contextlib.contextmanager
def _without_tma(operations: Sequence[Any]) -> Iterator[None]:
    """Compile every cuTile view load and store as if it passed ``allow_tma=False``.

    TMA needs a tensor-map descriptor built on the host, which cuTile adds as
    extra kernel parameters; TensorRT's AOT launch can pass only pointers and
    32-bit integers. cuda-tile has no compile option for this, only the
    ``allow_tma`` argument of ``ct.load``, ``ct.store`` and the other view
    loads and stores, so for the duration of the export the plugin build
    generates every such operation's bytecode as if that argument were
    ``False``. Pointer loads and stores, such as those of ``ct.gather`` and
    ``ct.scatter``, are left alone: they never use TMA, and tileiras rejects
    the hint on them.

    The code generation is a method of cuTile's operation classes, so the
    change is process-wide: while the scope is open, every cuTile compilation
    in any thread is TMA-free, including the first ``ct.launch`` of an
    unrelated kernel, whose JIT cache then keeps that code. Scopes hold a lock
    for their whole duration and read the methods they restore only once they
    hold it, so overlapping scopes in different threads cannot restore each
    other's patch and leave TMA disabled for the rest of the process.
    """
    with _TMA_LOCK:
        originals = [
            (operation, operation.generate_bytecode) for operation in operations
        ]
        try:
            for operation, original in originals:
                operation.generate_bytecode = _view_without_tma(original)
            yield
        finally:
            for operation, original in originals:
                operation.generate_bytecode = original


def compile_cutile_to_ptx(
    op_name: str,
    kernel: Any,
    layout: SignatureLayout,
    constants: Mapping[str, Any],
    arch_override: Optional[str] = None,
    max_ptx_version: Optional[int] = None,
    array_facts: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[bytes, str, Optional[Tuple[int, int, int]]]:
    """Compile a cuTile kernel to TRT-ready PTX.

    Args:
        op_name: the op being registered, used only in error messages.
        kernel: the ``@ct.kernel`` program object.
        layout: the validated signature split into input and output arrays.
        constants: ``ct.Constant`` parameter values, in declaration order,
            baked into the compiled symbol.
        arch_override: target architecture (e.g. ``"sm_90"``). Defaults to the
            current device's compute capability.
        max_ptx_version: Explicit ISA ceiling as a ``92``-style int (minimum 92), pinning the
            ``.version`` header. By default the emitted version header is unchanged.
        array_facts: per-array ``ArrayConstraint`` assumptions from
            :func:`array_layout_facts`, in signature order. A base address
            alignment of 16 bytes or more compiles without TMA, whose
            descriptors the AOT launch cannot pass.

    Returns:
        ``(ptx_bytes, kernel_name, reqntid)`` — the reordered PTX to embed in
        the engine, the entry symbol inside it, and the three-dimensional block
        size the kernel requires (``None`` if it declares none).
    """
    validate_kernel_parameters(op_name, kernel, layout, constants)
    if max_ptx_version is not None and (
        isinstance(max_ptx_version, bool)
        or not isinstance(max_ptx_version, int)
        or max_ptx_version < 92
        or max_ptx_version > 999
    ):
        raise ValueError(
            f"cutile_op '{op_name}' max_ptx_version must be an integer encoded "
            f"at least 92 for PTX 9.2; got {max_ptx_version!r}."
        )

    validate_cutile_toolchain(op_name)
    ct = _cutile_import()
    try:
        from cuda.tile.compilation import (
            ArrayConstraint,
            CallingConvention,
            ConstantConstraint,
            KernelSignature,
            export_kernel,
        )
    except ImportError as exc:
        raise ImportError(
            f"cutile_op '{op_name}' needs the cuda.tile.compilation API to "
            "compile ahead of time. Install 'cuda-tile>=1.3,<2'."
        ) from exc

    facts = [dict(fact) for fact in array_facts or [{}] * len(layout.arrays)]
    if len(facts) != len(layout.arrays):
        raise ValueError(
            f"cutile_op '{op_name}' has {len(facts)} array_facts for "
            f"{len(layout.arrays)} arrays."
        )
    tma_context = None
    if any(fact.get("base_addr_divisible_by", 1) >= 16 for fact in facts):
        tma_context = _tma_hints()
        if tma_context is None:
            # TMA would add descriptor parameters the AOT launch cannot pass.
            _LOGGER.warning(
                "cutile_op '%s': this cuda-tile release offers no way to disable "
                "TMA, so the plugin is compiled without the pointer alignment "
                "assumption.",
                op_name,
            )
            for fact in facts:
                fact.pop("base_addr_divisible_by", None)
    parameters: List[Any] = [
        ArrayConstraint(
            dtype=_cutile_dtype(ct, param.dtype),
            ndim=param.ndim,
            index_dtype=ct.int32,
            # cuTile rejects negative strides by default; TRT only ever hands
            # the plugin non-negative ones.
            stride_lower_bound_incl=0,
            alias_groups=(),
            may_alias_internally=False,
            **fact,
        )
        for param, fact in zip(layout.arrays, facts)
    ]
    parameters.extend(ConstantConstraint(value) for value in constants.values())

    signature = KernelSignature(
        parameters=tuple(parameters),
        calling_convention=CallingConvention.cutile_python_v1(),
        symbol=None,
    )

    buffer = io.BytesIO()
    try:
        with (
            contextlib.nullcontext()
            if tma_context is None
            else _without_tma(tma_context)
        ):
            export_kernel(
                kernel,
                [signature],
                buffer,
                gpu_code=arch_override or _default_arch(),
                output_format="cubin",
            )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"cutile_op '{op_name}' could not find the 'tileiras' compiler. "
            "Expose tileiras from a CUDA Toolkit compatible with the installed "
            "cuda-tile through "
            "PATH or CUDA_HOME. In an environment without conflicting pinned "
            "CUDA packages, 'cuda-tile[tileiras]>=1.3,<2' is an alternative."
        ) from exc
    cubin = buffer.getvalue()

    ptx = extract_ptx_from_cubin(cubin)
    if ptx is None:
        raise RuntimeError(
            f"cutile_op '{op_name}': could not recover PTX from the compiled "
            "CUBIN. The AOT plugin path needs PTX text to reorder the kernel's "
            "parameters into TensorRT's launch order."
        )

    emitted_version = parse_ptx_version(ptx)
    if emitted_version is None or emitted_version < 92:
        raise RuntimeError(
            f"cutile_op '{op_name}': expected PTX ISA 9.2+ from CUDA Toolkit "
            "13.2+. Select matching CUDA 13.2+ compiler components."
        )
    parsed = _common.parse_entry(ptx)
    _, kernel_name, params = parsed
    if not kernel_name:
        entry_count = len(list(_common.ENTRY_RE.finditer(ptx)))
        raise RuntimeError(
            f"cutile_op '{op_name}': expected exactly one compiled PTX '.entry' "
            f"declaration, found {entry_count}; its parameters cannot be matched "
            "unambiguously to TensorRT's launch order."
        )

    order = cutile_param_order(layout)
    if len(params) != len(order):
        described = ", ".join(f"{p.name} (rank {p.ndim})" for p in layout.arrays)
        raise RuntimeError(
            f"cutile_op '{op_name}': kernel '{kernel_name}' compiled to "
            f"{len(params)} PTX parameter(s) but the signature describes "
            f"{len(order)} — {described}, each contributing one pointer plus one "
            f"extent and one stride per dimension. "
            f"{_diagnose_param_count(layout, len(params))}"
        )

    ptx = reorder_entry_params(ptx, order, parsed)
    # tileiras appends the Tile IR source as a trailing section that some drivers reject as INVALID_PTX
    ptx = ptx.split(".nv_intermediate_source_section", 1)[0]
    if max_ptx_version is not None:
        ptx = cap_ptx_version(ptx, max_ptx_version)
    if _should_verify_ptx(arch_override):
        # Only meaningful when the PTX targets the device we can load it on;
        # a deliberate cross-compile is the caller's to verify on its target.
        verify_driver_accepts_ptx(op_name, kernel_name, ptx)

    unsupported = unsupported_launch_directive(ptx)
    if unsupported is not None:
        raise RuntimeError(
            f"cutile_op '{op_name}': kernel '{kernel_name}' declares PTX launch "
            f"directive {unsupported}, which this frontend cannot represent. "
            "Refusing a launch whose requirements would be silently ignored."
        )
    reqntid = _common.parse_reqntid(ptx)
    _LOGGER.debug(
        "Compiled cuTile kernel '%s' -> PTX (%d bytes, reqntid=%s)",
        kernel_name,
        len(ptx),
        reqntid,
    )
    return ptx.encode("utf-8"), kernel_name, reqntid


def _diagnose_param_count(layout: SignatureLayout, actual: int) -> str:
    """Suggest what a mismatched PTX parameter count most likely means."""
    num_arrays = len(layout.arrays)
    if num_arrays and actual % num_arrays == 0:
        per_array = actual // num_arrays
        if per_array >= 3 and per_array % 2 == 1:
            return (
                f"The kernel looks like it was compiled for rank "
                f"{(per_array - 1) // 2} arrays; pass ndim="
                f"{(per_array - 1) // 2} (or a '<dtype>[rank]' signature entry)."
            )
    if actual > layout.num_slots:
        return (
            "The extra parameters are most likely runtime scalars, which the "
            "AOT QDP launch path cannot supply. Annotate them as "
            "ct.Constant[int] and pass their values in constants=."
        )
    return "Check the kernel's array parameters against the signature."


# ---------------------------------------------------------------------------
# AOT launch
# ---------------------------------------------------------------------------


def _trtp() -> Any:
    """The ``tensorrt.plugin`` module, resolved lazily.

    Indirected through a function rather than imported at module scope so the
    PTX and signature helpers above stay importable without a QDP-capable
    TensorRT, and so tests can substitute a stub for the symbolic-expression
    types, which only work inside a live plugin's expression builder.
    """
    import tensorrt.plugin as trtp

    return trtp


def _extents_and_strides(desc: Any, param: ArrayParam) -> List[Any]:
    """The ``(extents..., strides...)`` a cuTile array parameter expects.

    Rank 1 is the flattened view a 1-D cuTile kernel is written against, so its
    single extent is the tensor's element count regardless of how many
    dimensions the tensor has. Higher ranks map dimension for dimension onto
    the tensor's own shape, with row-major strides.
    """
    trtp = _trtp()

    shape = desc.shape_expr
    if param.ndim == 1:
        return [_common.as_symint32(shape.numel(), trtp), trtp.SymInt32(1)]

    dims = list(shape)
    if len(dims) != param.ndim:
        raise ValueError(
            f"cuTile array '{param.name}' is compiled for rank {param.ndim} but "
            f"received a rank-{len(dims)} tensor. Register with "
            f"ndim={len(dims)}, or reshape the tensor before the op."
        )

    # Row-major strides are the suffix products of the shape, so accumulate
    # once from the right instead of rebuilding each product from scratch.
    strides = [trtp.SymInt32(1)]
    for dim in reversed(dims[1:]):
        strides.append(
            _common.as_symint32(strides[-1] * _common.as_symint32(dim, trtp), trtp)
        )
    return [_common.as_symint32(d, trtp) for d in dims] + strides[::-1]


def build_extra_args(
    inputs: Sequence[Any], outputs: Sequence[Any], layout: SignatureLayout
) -> Any:
    """Build the ``SymIntExprs`` TensorRT passes between the in and out pointers.

    The order is every input array's extents and strides, then every output
    array's — exactly the slots :func:`cutile_param_order` routes them into.

    Raises:
        RuntimeError: if TensorRT hands over a different number of tensors than
            the signature describes. Registration validates the two agree, so
            this is a last line of defense — but it is the one place where a
            disagreement would go undetected: zipping the shorter of the two
            would quietly emit too few extra arguments and leave the kernel
            reading whatever occupied the unfilled parameter slots.
    """
    trtp = _trtp()

    for kind, descs, params in (
        ("input", inputs, layout.inputs),
        ("output", outputs, layout.outputs),
    ):
        if len(descs) != len(params):
            raise RuntimeError(
                f"cuTile launch received {len(descs)} {kind} tensor(s) but the "
                f"signature describes {len(params)} "
                f"({', '.join(p.name for p in params)}). The extra arguments "
                "would not line up with the kernel's parameters."
            )

    values: List[Any] = []
    for desc, param in zip(inputs, layout.inputs):
        values.extend(_extents_and_strides(desc, param))
    for desc, param in zip(outputs, layout.outputs):
        values.extend(_extents_and_strides(desc, param))

    return _common.pack_symint32_args(values, trtp)


def resolve_block_dims(
    op_name: str,
    kernel_name: str,
    reqntid: Optional[Tuple[int, int, int]],
    block_size: Any,
) -> Tuple[int, int, int]:
    """The block dimensions the compiled kernel must be launched with.

    ``.reqntid`` is a requirement, not a hint: cuTile vectorizes, so the thread
    count is usually below the tile size, and any other count traps.
    """
    if reqntid is None:
        if block_size is None:
            raise ValueError(
                f"cutile_op '{op_name}': kernel '{kernel_name}' declares no "
                ".reqntid, so the threads-per-block cannot be derived. Pass "
                "block_size= explicitly."
            )
        return _common.normalize_block_dims(op_name, block_size, frontend="cutile_op")

    required = _common.normalize_block_dims(op_name, reqntid, frontend="cutile_op")
    requested = (
        None
        if block_size is None
        else _common.normalize_block_dims(op_name, block_size, frontend="cutile_op")
    )
    if requested is not None and requested != required:
        raise ValueError(
            f"cutile_op '{op_name}' was given block_size={block_size} but kernel "
            f"'{kernel_name}' declares .reqntid {reqntid}, which must match the "
            "launch block exactly. Drop block_size."
        )
    return required


def validate_launch_grid(op_name: str, value: Any) -> Tuple[Any, ...]:
    try:
        return _common.validate_launch_grid(
            op_name, value, frontend="cutile_op", trtp=_trtp()
        )
    except TypeError as exc:
        # Keep this frontend's existing validation exception contract.
        raise ValueError(str(exc)) from exc


def _static_launch_dim(op_name: str, field: str, value: Any) -> int:
    """Read a build-time-constant launch dimension from TRT's symbolic type."""
    constant = _common.constant_int(value)
    if constant is None:
        raise ValueError(
            f"cutile_op '{op_name}' custom aot_fn must set {field} to a "
            "build-time integer."
        )
    return constant


def make_checked_aot_fn(
    op_name: str,
    kernel_name: str,
    layout: SignatureLayout,
    reqntid: Optional[Tuple[int, int, int]],
    aot_fn: Callable[..., Any],
) -> Callable[..., Any]:
    """Wrap a custom AOT launch with the invariants the derived path enforces."""
    expected_extras = layout.num_slots - len(layout.arrays)

    def _checked_aot_fn(inputs: Any, outputs: Any, tactic: int) -> Any:
        result = aot_fn(inputs, outputs, tactic)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn must return "
                "(KernelLaunchParams, extra_args)."
            )
        launch_params, extra_args = result
        trtp = _trtp()
        if not isinstance(launch_params, trtp.KernelLaunchParams):
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn must return a "
                "TensorRT KernelLaunchParams as its first value."
            )

        try:
            grid = tuple(
                getattr(launch_params, field)
                for field in ("grid_x", "grid_y", "grid_z")
            )
            block = tuple(
                _static_launch_dim(op_name, field, getattr(launch_params, field))
                for field in ("block_x", "block_y", "block_z")
            )
            shared_mem = _static_launch_dim(
                op_name, "shared_mem", launch_params.shared_mem
            )
        except AttributeError as exc:
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn returned incomplete "
                "KernelLaunchParams."
            ) from exc

        validate_launch_grid(op_name, grid)
        actual_block = _common.normalize_block_dims(
            op_name, block, frontend="cutile_op"
        )
        if shared_mem != 0:
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn set shared_mem to "
                f"{shared_mem}; cutile_op does not support caller-supplied "
                "dynamic shared memory, so it must be 0."
            )
        if reqntid is not None and actual_block != reqntid:
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn launches block "
                f"{actual_block}, but kernel '{kernel_name}' declares .reqntid "
                f"{reqntid}, which must match exactly."
            )

        if not isinstance(extra_args, trtp.SymIntExprs):
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn must return TensorRT "
                "SymIntExprs as its second value."
            )
        actual_extras = len(extra_args)
        if actual_extras != expected_extras:
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn returned {actual_extras} "
                f"extra argument(s), but the signature requires {expected_extras} "
                "extents and strides."
            )
        if any(not isinstance(value, trtp.SymInt32) for value in extra_args):
            raise ValueError(
                f"cutile_op '{op_name}' custom aot_fn extra_args must contain "
                "only TensorRT SymInt32 values."
            )
        return result

    return _checked_aot_fn


def make_aot_fn(
    op_name: str,
    layout: SignatureLayout,
    grid: Callable[..., Any],
    block_dims: Tuple[int, int, int],
) -> Callable[..., Any]:
    """Derive the AOT launch function from the user's ``grid`` and the layout."""

    def _aot_fn(inputs: Any, outputs: Any, tactic: int) -> Any:
        trtp = _trtp()

        dims = validate_launch_grid(op_name, grid(inputs, outputs))

        launch_params = trtp.KernelLaunchParams()
        launch_params.grid_x = dims[0]
        launch_params.grid_y = dims[1] if len(dims) > 1 else 1
        launch_params.grid_z = dims[2] if len(dims) > 2 else 1
        launch_params.block_x, launch_params.block_y, launch_params.block_z = block_dims
        launch_params.shared_mem = 0

        return launch_params, build_extra_args(inputs, outputs, layout)

    return _aot_fn
