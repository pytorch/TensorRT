# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Grouped matrix multiply kernels that read NVFP4 or MXFP8 expert weights, as TensorRT plugins.

They compute ``tensorrt.grouped_mm_{nvfp4,mxfp8}`` (rows grouped by offsets) and
``tensorrt.gather_mm_{nvfp4,mxfp8}`` (each row names its group): each row is
multiplied only by its own group's weight, dequantized on the fly, so a decode step
reads 4 or 8 bits per weight instead of 16. One program computes one
row against a block of output columns. That suits the few rows per group of
decoding, where reading the weights is the whole cost; at many rows per group each
row reads its group's weights again.

The packed weights and scales reach the kernel as int32 tensors holding the same
bytes, since TensorRT has no 4-bit or E8M0 tensor type a plugin can take.
"""

import functools
import threading
from typing import Any, Dict, Tuple, Union

import tensorrt as trt
import tensorrt.plugin as trtp
import triton
import triton.language as tl
from torch_tensorrt.kernels import _common, _qdp, _triton

PLUGIN_NAMES = {
    (True, False): "torch_tensorrt::grouped_mm_nvfp4",
    (False, False): "torch_tensorrt::grouped_mm_mxfp8",
    (True, True): "torch_tensorrt::gather_mm_nvfp4",
    (False, True): "torch_tensorrt::gather_mm_mxfp8",
}

# BLOCK_N and BLOCK_K bounds, measured on H100 and DGX Spark.
_BLOCK_N = 8
_MIN_BLOCK_K = 64
_MAX_BLOCK_K = 256
_NUM_WARPS = 2

_TRITON_DTYPES = {trt.bfloat16: "bf16", trt.float16: "fp16"}

_lock = threading.Lock()
_registered = False


@triton.jit  # type: ignore[misc]
def _row_group(offs_ptr, row, GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr):  # type: ignore[no-untyped-def]
    # The group whose rows [offs[g - 1], offs[g]) hold this row; GROUPS past the last offset.
    group_ids = tl.arange(0, GROUPS_POW2)
    ends = tl.load(offs_ptr + group_ids, mask=group_ids < GROUPS, other=2147483647)
    return tl.sum((ends <= row).to(tl.int32), axis=0)


@triton.jit
def _e2m1_to_bf16x2(words):  # type: ignore[no-untyped-def]
    # One int32 word (eight E2M1 codes, code p holding K offset p) per call. Each code's
    # sign goes to bit 15 of a bf16 and its three magnitude bits to the exponent and
    # mantissa boundary, which reads the code as its value times 2^-126; a bf16x2
    # multiply by 2^126 then gives the exact value. The four outputs are bf16 pairs for
    # K offsets (3, 7), (2, 6), (1, 5) and (0, 4), low half first.
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 q, s, t, c, z;
        mov.b32 q, $4;
        mov.b32 c, 0x7E807E80;
        mov.b32 z, 0x80008000;
        and.b32 s, q, 0x80008000; shr.b32 t, q, 6; and.b32 t, t, 0x01C001C0; or.b32 t, t, s; fma.rn.bf16x2 $0, t, c, z;
        shl.b32 q, q, 4;
        and.b32 s, q, 0x80008000; shr.b32 t, q, 6; and.b32 t, t, 0x01C001C0; or.b32 t, t, s; fma.rn.bf16x2 $1, t, c, z;
        shl.b32 q, q, 4;
        and.b32 s, q, 0x80008000; shr.b32 t, q, 6; and.b32 t, t, 0x01C001C0; or.b32 t, t, s; fma.rn.bf16x2 $2, t, c, z;
        shl.b32 q, q, 4;
        and.b32 s, q, 0x80008000; shr.b32 t, q, 6; and.b32 t, t, 0x01C001C0; or.b32 t, t, s; fma.rn.bf16x2 $3, t, c, z;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[words],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit  # type: ignore[misc]
def _bf16x2_dot(pair, a_ptrs, mask, LOW: tl.constexpr):  # type: ignore[no-untyped-def]
    # pair holds the values for K offsets LOW and LOW + 4. A bf16 is the top half of the
    # float32 with the same value.
    low = (pair << 16).to(tl.float32, bitcast=True)
    high = (pair & -65536).to(tl.float32, bitcast=True)
    a_low = tl.load(a_ptrs + LOW, mask=mask, other=0.0).to(tl.float32)
    a_high = tl.load(a_ptrs + LOW + 4, mask=mask, other=0.0).to(tl.float32)
    return low * a_low[None] + high * a_high[None]


@triton.jit  # type: ignore[misc]
def _e4m3_to_f32(bits, NATIVE_FP8: tl.constexpr):  # type: ignore[no-untyped-def]
    if NATIVE_FP8:
        return bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    # GPUs before sm_89 have no FP8 conversion. The sign goes to bit 15 of a float16
    # and the other seven bits to the exponent and mantissa boundary, which reads the
    # E4M3 value times 2^-8, subnormals included; a multiply by 2^8 gives the value.
    b = bits.to(tl.uint16)
    half = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    value = half.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    # 0x7F and 0xFF are NaN in E4M3; the shift alone would read them as +-480.
    return tl.where((b & 0x7F) == 0x7F, float("nan"), value)


@triton.jit  # type: ignore[misc]
def _grouped_mm_nvfp4_kernel(  # type: ignore[no-untyped-def]
    a_ptr,
    w_ptr,
    s_ptr,
    gs_ptr,
    offs_ptr,
    M,
    c_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUPS_POW2: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INDEXED: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    row = pid // tiles_n
    cols = (pid % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    if row >= M:
        return
    if INDEXED:
        # offs_ptr holds each row's group index (gather_mm) rather than group offsets (grouped_mm).
        group = tl.load(offs_ptr + row).to(tl.int32)
        # A negative index counts from the last group, as weight[index] does in PyTorch.
        group = tl.where(group < 0, group + GROUPS, group)
    else:
        group = _row_group(offs_ptr, row, GROUPS, GROUPS_POW2)
    if group >= GROUPS or group < 0:
        # Rows past the last offset, or with an index outside the groups, belong to no
        # group. Zero them, as the dense lowering does, so the output never keeps stale
        # memory.
        tl.store(
            c_ptr + row.to(tl.int64) * N + cols,
            tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty),
            mask=col_mask,
        )
        return
    s_bytes = s_ptr.to(tl.pointer_type(tl.uint8))
    g = group.to(tl.int64)
    # Whole int32 words, so each word's eight codes stay together whatever layout
    # Triton picks for the load. Two words hold one 16-value scale block.
    KB: tl.constexpr = BLOCK_K // 16
    kb = tl.arange(0, KB)
    word = tl.arange(0, 2)
    w_rows = w_ptr + g * N * (K // 8) + cols.to(tl.int64)[:, None, None] * (K // 8)
    s_rows = s_bytes + g * N * (K // 16) + cols.to(tl.int64)[:, None] * (K // 16)
    a_row = a_ptr + row.to(tl.int64) * K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_mask = (k + kb * 16) < K
        words = tl.load(
            w_rows + (k // 8 + kb * 2)[None, :, None] + word[None, None, :],
            mask=col_mask[:, None, None] & k_mask[None, :, None],
            other=0,
        )
        a_words = a_row + k + kb[:, None] * 16 + word[None, :] * 8
        a_mask = k_mask[:, None]
        pair_3, pair_2, pair_1, pair_0 = _e2m1_to_bf16x2(words)
        block = tl.sum(
            _bf16x2_dot(pair_0, a_words, a_mask, 0)
            + _bf16x2_dot(pair_1, a_words, a_mask, 1)
            + _bf16x2_dot(pair_2, a_words, a_mask, 2)
            + _bf16x2_dot(pair_3, a_words, a_mask, 3),
            axis=2,
        )
        scale = tl.load(
            s_rows + (k // 16 + kb)[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0,
        )
        acc += tl.sum(block * _e4m3_to_f32(scale, NATIVE_FP8), axis=1)
    acc = acc * tl.load(gs_ptr + group)
    tl.store(
        c_ptr + row.to(tl.int64) * N + cols,
        acc.to(c_ptr.dtype.element_ty),
        mask=col_mask,
    )


@triton.jit  # type: ignore[misc]
def _grouped_mm_mxfp8_kernel(  # type: ignore[no-untyped-def]
    a_ptr,
    w_ptr,
    s_ptr,
    offs_ptr,
    M,
    c_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUPS_POW2: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INDEXED: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    row = pid // tiles_n
    cols = (pid % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    if row >= M:
        return
    if INDEXED:
        # offs_ptr holds each row's group index (gather_mm) rather than group offsets (grouped_mm).
        group = tl.load(offs_ptr + row).to(tl.int32)
        # A negative index counts from the last group, as weight[index] does in PyTorch.
        group = tl.where(group < 0, group + GROUPS, group)
    else:
        group = _row_group(offs_ptr, row, GROUPS, GROUPS_POW2)
    if group >= GROUPS or group < 0:
        tl.store(
            c_ptr + row.to(tl.int64) * N + cols,
            tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty),
            mask=col_mask,
        )
        return
    w_values = w_ptr.to(tl.pointer_type(tl.uint8))
    s_bytes = s_ptr.to(tl.pointer_type(tl.uint8))
    g = group.to(tl.int64)
    KB: tl.constexpr = BLOCK_K // 32
    kb = tl.arange(0, KB)
    offset = tl.arange(0, 32)
    w_rows = w_values + g * N * K + cols.to(tl.int64)[:, None, None] * K
    s_rows = s_bytes + g * N * (K // 32) + cols.to(tl.int64)[:, None] * (K // 32)
    a_row = a_ptr + row.to(tl.int64) * K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_mask = (k + kb * 32) < K
        w = tl.load(
            w_rows + (k + kb * 32)[None, :, None] + offset[None, None, :],
            mask=col_mask[:, None, None] & k_mask[None, :, None],
            other=0,
        )
        w = _e4m3_to_f32(w, NATIVE_FP8)
        a = tl.load(
            a_row + k + kb[:, None] * 32 + offset[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        block = tl.sum(w * a.to(tl.float32)[None], axis=2)
        exponent = tl.load(
            s_rows + (k // 32 + kb)[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=127,
        )
        # E8M0 holds a biased exponent: shifted into a float32's exponent field it is
        # 2^(e - 127), except code 0, whose 2^-127 is the subnormal 0x400000.
        bits = exponent.to(tl.int32) << 23
        bits = tl.where(exponent == 0, 0x400000, bits)
        acc += tl.sum(block * bits.to(tl.float32, bitcast=True), axis=1)
    tl.store(
        c_ptr + row.to(tl.int64) * N + cols,
        acc.to(c_ptr.dtype.element_ty),
        mask=col_mask,
    )


def _signature(pointer: str, nvfp4: bool, indexed: bool) -> Dict[str, str]:
    signature = {"a_ptr": pointer, "w_ptr": "*i32", "s_ptr": "*i32"}
    if nvfp4:
        signature["gs_ptr"] = "*fp32"
    signature.update({"offs_ptr": "*i32", "M": "i32", "c_ptr": pointer})
    return signature


def _block_k(k: int) -> int:
    """The largest BLOCK_K up to _MAX_BLOCK_K that divides K, so no block is half masked."""
    size = _MAX_BLOCK_K
    while size > _MIN_BLOCK_K and k % size:
        size //= 2
    return size


def compile_kernel(
    pointer: str, nvfp4: bool, groups: int, k: int, n: int, indexed: bool = False
) -> Any:
    """The kernel's PTX for the current GPU. Raises, saying why, when it cannot be built for a plugin launch."""
    capability = triton.runtime.driver.active.get_current_target().arch
    try:
        return _compile_for(pointer, nvfp4, groups, k, n, capability, indexed)
    except Exception as exc:
        raise RuntimeError(
            f"the {'NVFP4' if nvfp4 else 'MXFP8'} grouped GEMM kernel does not build "
            f"for {pointer[1:]} with {groups} groups, K={k} and N={n} on "
            f"sm_{capability} ({exc})"
        ) from exc


# Caches only kernels that built. The converter remembers failures for one compile.
@functools.lru_cache(maxsize=None)
def _compile_for(
    pointer: str,
    nvfp4: bool,
    groups: int,
    k: int,
    n: int,
    capability: int,
    indexed: bool,
) -> Any:
    artifact = _triton.compile_triton_to_ptx(
        _grouped_mm_nvfp4_kernel if nvfp4 else _grouped_mm_mxfp8_kernel,
        _signature(pointer, nvfp4, indexed),
        {
            "N": n,
            "K": k,
            "GROUPS": groups,
            "GROUPS_POW2": triton.next_power_of_2(groups),
            "BLOCK_N": _BLOCK_N,
            "BLOCK_K": _block_k(k),
            "INDEXED": indexed,
            # FP8 conversion needs sm_89; GPUs from sm_100 on build sm_80 code here.
            "NATIVE_FP8": 89 <= capability < 100,
        },
        num_warps=_NUM_WARPS,
        num_stages=3,
        # Other GPUs from sm_100 on run sm_80's instructions.
        arch=80 if capability >= 100 else None,
    )
    if artifact.shared_mem > _common.AOT_MAX_SHARED_MEM:
        raise RuntimeError(f"it needs {artifact.shared_mem} bytes of shared memory")
    return artifact


def _describe(
    mat1: trtp.TensorDesc, weight: trtp.TensorDesc, *_: trtp.TensorDesc
) -> trtp.TensorDesc:
    return trtp.from_shape_expr(
        (mat1.shape_expr[0], weight.shape_expr[1]), dtype=mat1.dtype
    )


def _aot(
    nvfp4: bool,
    indexed: bool,
    inputs: Tuple[trtp.TensorDesc, ...],
    outputs: Tuple[trtp.TensorDesc],
    tactic: int,
) -> Tuple[
    Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs
]:
    mat1, weight = inputs[0], inputs[1]
    groups, n = (_common.constant_int(dim) for dim in weight.shape_expr[:2])
    k = _common.constant_int(mat1.shape_expr[1])
    if groups is None or k is None or n is None:
        raise ValueError(
            "the quantized grouped GEMM kernel needs a static group count, K and N"
        )
    pointer = "*" + _TRITON_DTYPES[mat1.dtype]
    artifact = compile_kernel(pointer, nvfp4, groups, k, n, indexed)
    signature = _signature(pointer, nvfp4, indexed)
    # The launch checks each binding's dtype against the signature, so a packed
    # tensor that reaches the engine in the wrong type fails the build.
    launch = _common.make_pointer_aot_fn(
        PLUGIN_NAMES[(nvfp4, indexed)],
        _triton.analyze_signature(signature, (len(inputs), 1)),
        lambda inputs, _: inputs[0].shape_expr[0] * triton.cdiv(n, _BLOCK_N),
        (artifact.num_warps * 32, 1, 1),
        artifact.shared_mem,
        lambda inputs, _: [trtp.SymInt32(inputs[0].shape_expr[0])],
        lambda: None,
        frontend=PLUGIN_NAMES[(nvfp4, indexed)],
    )
    params, extra_args = launch(inputs, outputs, tactic)
    return artifact.kernel_name, artifact.ptx, params, extra_args


_AotResult = Tuple[
    Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs
]


def _aot_grouped_nvfp4(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    scale_2: trtp.TensorDesc,
    offs: trtp.TensorDesc,
    outputs: Tuple[trtp.TensorDesc],
    tactic: int,
) -> _AotResult:
    return _aot(True, False, (mat1, weight, scale, scale_2, offs), outputs, tactic)


def _aot_grouped_mxfp8(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    offs: trtp.TensorDesc,
    outputs: Tuple[trtp.TensorDesc],
    tactic: int,
) -> _AotResult:
    return _aot(False, False, (mat1, weight, scale, offs), outputs, tactic)


def _aot_gather_nvfp4(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    scale_2: trtp.TensorDesc,
    index: trtp.TensorDesc,
    outputs: Tuple[trtp.TensorDesc],
    tactic: int,
) -> _AotResult:
    return _aot(True, True, (mat1, weight, scale, scale_2, index), outputs, tactic)


def _aot_gather_mxfp8(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    index: trtp.TensorDesc,
    outputs: Tuple[trtp.TensorDesc],
    tactic: int,
) -> _AotResult:
    return _aot(False, True, (mat1, weight, scale, index), outputs, tactic)


def _describe_grouped_nvfp4(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    scale_2: trtp.TensorDesc,
    offs: trtp.TensorDesc,
) -> trtp.TensorDesc:
    return _describe(mat1, weight)


def _describe_grouped_mxfp8(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    offs: trtp.TensorDesc,
) -> trtp.TensorDesc:
    return _describe(mat1, weight)


def _describe_gather_nvfp4(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    scale_2: trtp.TensorDesc,
    index: trtp.TensorDesc,
) -> trtp.TensorDesc:
    return _describe(mat1, weight)


def _describe_gather_mxfp8(
    mat1: trtp.TensorDesc,
    weight: trtp.TensorDesc,
    scale: trtp.TensorDesc,
    index: trtp.TensorDesc,
) -> trtp.TensorDesc:
    return _describe(mat1, weight)


_CALLBACKS = {
    (True, False): (_describe_grouped_nvfp4, _aot_grouped_nvfp4),
    (False, False): (_describe_grouped_mxfp8, _aot_grouped_mxfp8),
    (True, True): (_describe_gather_nvfp4, _aot_gather_nvfp4),
    (False, True): (_describe_gather_mxfp8, _aot_gather_mxfp8),
}


def plugin(nvfp4: bool, indexed: bool) -> Any:
    """The plugin for one weight format and row-to-group form, registered with TensorRT on first use."""
    global _registered
    with _lock:
        if not _registered:
            # A half-done registration would make every later attempt fail as a duplicate.
            states = {
                name: _qdp._snapshot_qdp_registration(name)
                for name in PLUGIN_NAMES.values()
            }
            try:
                for key, (describe, aot) in _CALLBACKS.items():
                    trtp.register(PLUGIN_NAMES[key])(describe)
                    trtp.aot_impl(PLUGIN_NAMES[key])(aot)
            except Exception:
                for name, state in states.items():
                    _qdp._rollback_qdp_registration(name, state)
                raise
            _registered = True
    return getattr(
        trtp.op.torch_tensorrt, PLUGIN_NAMES[(nvfp4, indexed)].split("::")[1]
    )
