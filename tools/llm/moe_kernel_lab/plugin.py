"""Bind a sealed CUDA candidate to the branch's AOT QDP registration API."""

from __future__ import annotations

import torch
from typing import List, Tuple

from .candidate import load
from .packed import Activation

_REGISTERED = set()
_CUTILE_OPS = {}

_PRELUDE = {
    "float32": """
using scalar_t = float;
__device__ float as_float(float x) { return x; }
__device__ float as_scalar(float x) { return x; }
""",
    "float16": """
#include <cuda_fp16.h>
using scalar_t = __half;
__device__ float as_float(__half x) { return __half2float(x); }
__device__ __half as_scalar(float x) { return __float2half_rn(x); }
""",
    "bfloat16": """
#include <cuda_bf16.h>
using scalar_t = __nv_bfloat16;
__device__ float as_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __nv_bfloat16 as_scalar(float x) { return __float2bfloat16_rn(x); }
""",
}


def register_candidate(path):
    import tensorrt.plugin as trtp
    import torch_tensorrt.kernels as ttk

    candidate = load(path)
    dtype = getattr(torch, candidate.dtype)
    op_name = f"qwen_moe_lab::silu_mul_{candidate.identity}"
    if op_name not in _REGISTERED:
        if candidate.backend == "cutile":
            from .cutile_plugin import register_cutile

            _CUTILE_OPS[op_name] = register_cutile(candidate, op_name)
        else:
            _register_cuda(candidate, op_name, dtype, ttk)

        _register_supported_types(op_name, candidate.dtype, trtp)
        _REGISTERED.add(op_name)
    op = getattr(torch.ops.qwen_moe_lab, op_name.split("::")[1]).default
    return Activation(op, dtype)


def _register_cuda(candidate, op_name, dtype, ttk):
    ttk.cuda_kernel_op(
        op_name,
        ttk.KernelSpec(
            kernel_source=_PRELUDE[candidate.dtype] + "\n" + candidate.source,
            kernel_name="qwen_silu_mul",
            inputs=[ttk.InputDecl("x", dtype=dtype)],
            outputs=[ttk.OutputDecl("y", shape=ttk.ReduceDims("x", (2,)))],
            extras=[ttk.Numel("x"), ttk.DimSize("x", -1)],
            geometry=ttk.Elementwise(block=(candidate.block_size,), layout="flat"),
        ),
        supports_dynamic_shapes=False,
    )


def _register_supported_types(op_name, dtype_name, trtp):
    # InputDecl.dtype alone does not constrain QDP I/O formats.
    def supported_types(x, outputs):
        name = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16"}[dtype_name]
        combination = trtp.AutoTuneCombination()
        combination.pos([0, 1], name, "LINEAR")
        return [combination]

    # Use concrete runtime annotations; QDP inspects them at registration.
    supported_types.__annotations__ = {
        "x": trtp.TensorDesc,
        "outputs": Tuple[trtp.TensorDesc],
        "return": List[trtp.AutoTuneCombination],
    }
    trtp.autotune(op_name)(supported_types)
