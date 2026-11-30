# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Validate and benchmark constant-boundary packed attention without model downloads.

Run from a source build containing the packed-attention lowering::

    python examples/dynamo/packed_varlen_attention.py --dtype fp16
    python examples/dynamo/packed_varlen_attention.py --dtype bf16 --output /tmp/varlen.json

Both PyTorch's varlen kernel and the compiled engine are compared with an
independent, per-window FP32 SDPA reference. Full compilation is required.
Compilation time and warmed GPU execution latency are reported separately.
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torch_tensorrt
from torch.nn.attention.varlen import varlen_attn
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule


class PackedWindows(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("cu", torch.tensor([0, 64, 96, 256], dtype=torch.int32))
        self.qkv = torch.nn.Linear(512, 3 * 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).view(256, 3, 8, 64).unbind(1)
        return varlen_attn(q, k, v, self.cu, self.cu, 160, 160).reshape(256, 512)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).view(256, 3, 8, 64).unbind(1)
        windows = []
        for start, end in ((0, 64), (64, 96), (96, 256)):
            out = F.scaled_dot_product_attention(
                q[start:end].float().transpose(0, 1).unsqueeze(0),
                k[start:end].float().transpose(0, 1).unsqueeze(0),
                v[start:end].float().transpose(0, 1).unsqueeze(0),
            )
            windows.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(windows).reshape(256, 512)


def measure(
    run: Callable[[], torch.Tensor], warmup: int, iterations: int
) -> dict[str, float]:
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iterations)
    ]
    for start, end in events:
        start.record()
        run()
        end.record()
    torch.cuda.synchronize()
    timings = sorted(start.elapsed_time(end) for start, end in events)
    return {
        "median_gpu_ms": statistics.median(timings),
        "p95_gpu_ms": timings[
            min(len(timings) - 1, (95 * len(timings) + 99) // 100 - 1)
        ],
        "mean_gpu_ms": statistics.mean(timings),
    }


def main() -> None:
    # Import after torch_tensorrt has selected the standard or RTX backend.
    import tensorrt as trt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations must be positive")
    if not torch.cuda.is_available():
        parser.error(
            "a CUDA GPU and a compatible Torch-TensorRT installation are required"
        )
    if torch.cuda.get_device_capability()[0] < 8:
        parser.error("the PyTorch varlen reference requires SM80 or newer")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    torch.manual_seed(0)
    module = PackedWindows().eval().to(device="cuda", dtype=dtype)
    inputs = torch.randn(256, 512, device="cuda", dtype=dtype)
    with torch.no_grad():
        eager = module(inputs)
        reference = module.reference(inputs)
        torch.testing.assert_close(eager.float(), reference, atol=2e-2, rtol=2e-2)
        exported = torch.export.export(module, (inputs,))
        torch.cuda.synchronize()
        start = time.perf_counter()
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            arg_inputs=(inputs,),
            min_block_size=1,
            require_full_compilation=True,
        )
        torch.cuda.synchronize()
        compile_seconds = time.perf_counter() - start
        actual = compiled(inputs)
        torch.testing.assert_close(actual, eager, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)
        engines = {
            name or "<root>": part
            for name, part in compiled.named_modules()
            if isinstance(part, TorchTensorRTModule)
        }
        if not engines:
            raise AssertionError("compiled model contains no TensorRT partition")
        if any("_run_on_gpu" in name for name, _ in compiled.named_modules()):
            raise AssertionError("unexpected PyTorch partition in compiled model")
        eager_timings = measure(lambda: module(inputs), args.warmup, args.iterations)
        compiled_timings = measure(
            lambda: compiled(inputs), args.warmup, args.iterations
        )

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    result: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_tensorrt": torch_tensorrt.__version__,
            "torch_tensorrt_source": torch_tensorrt.__file__,
            "tensorrt": trt.__version__,
            "tensorrt_backend": trt._package_name,
            "cuda": torch.version.cuda,
            "gpu": properties.name,
            "compute_capability": list(torch.cuda.get_device_capability()),
            "gpu_total_memory_mib": properties.total_memory / 2**20,
        },
        "dtype": args.dtype,
        "sequence_lengths": [64, 32, 160],
        "input_shape": list(inputs.shape),
        "iterations": args.iterations,
        "warmup": args.warmup,
        "seed": 0,
        "timing_method": "CUDA events around each call, including host dispatch gaps",
        "compile_seconds": compile_seconds,
        "correctness": {
            "atol": 2e-2,
            "rtol": 2e-2,
            "reference_dtype": str(reference.dtype),
            "max_abs_error_varlen_vs_fp32_reference": (eager.float() - reference)
            .abs()
            .max()
            .item(),
            "max_abs_error_vs_fp32_reference": (actual.float() - reference.float())
            .abs()
            .max()
            .item(),
            "max_abs_error_vs_varlen": (actual.float() - eager.float())
            .abs()
            .max()
            .item(),
        },
        "pytorch_varlen": eager_timings,
        "tensorrt": compiled_timings,
        "median_speedup": eager_timings["median_gpu_ms"]
        / compiled_timings["median_gpu_ms"],
        "partitions": list(engines),
        "engine_names": [part.name for part in engines.values()],
    }
    report = json.dumps(result, indent=2)
    print(report)
    if args.output is not None:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
