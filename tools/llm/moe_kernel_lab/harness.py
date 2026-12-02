"""GPU worker: independent numerics -> full TRT compilation -> paired timing."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .candidate import DTYPES, load
from .measure import benchmark, decide, environment
from .packed import Activation


def read_workload(path):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != 1 or data.get("dtype") not in DTYPES:
        raise ValueError("unsupported workload schema or dtype")
    for key in ("experts_per_rank", "rows", "hidden", "intermediate"):
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError(f"workload {key} must be a positive integer")
    if data["experts_per_rank"] * data["rows"] * 2 * data["intermediate"] >= 2**31:
        raise ValueError("workload exceeds the activation's int32 ABI")
    return data


def tolerance(dtype):
    return {
        torch.float32: (2e-5, 2e-6),
        torch.float16: (3e-3, 2e-3),
        torch.bfloat16: (2e-2, 2e-2),
    }[dtype]


def oracle(x):
    # Independent from the candidate and the F.silu baseline. Emulate eager's
    # intermediate rounding, using higher precision for the sigmoid itself.
    gate = x[:, :, 0, :].double()
    activated = (gate * torch.sigmoid(gate)).to(x.dtype)
    return (activated.double() * x[:, :, 1, :].double()).to(x.dtype)


@torch.no_grad()
def verify_function(fn, x, expected):
    before = x.clone()
    got = fn(x)
    if (
        got.shape != expected.shape
        or got.dtype != expected.dtype
        or got.device != x.device
    ):
        raise AssertionError("candidate changed output shape, dtype, or device")
    if not torch.isfinite(got).all():
        raise AssertionError("candidate returned non-finite output")
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    rtol, atol = tolerance(x.dtype)
    torch.testing.assert_close(got, expected, rtol=rtol, atol=atol)
    return float((got.float() - expected.float()).abs().max())


def compile_full(module, x):
    import torch_tensorrt

    with torch.no_grad():
        exported = torch.export.export(module.eval(), (x,))
    return torch_tensorrt.dynamo.compile(
        exported,
        inputs=[x],
        enabled_precisions={x.dtype},
        min_block_size=1,
        require_full_compilation=True,
    )


def disable_profiling(module):
    engines = set()
    for sub in module.modules():
        if hasattr(sub, "disable_profiling"):
            sub.disable_profiling()
        # Exported/serialized graphs can call execute_engine with a lifted
        # TorchBind Engine attribute instead of a TorchTensorRTModule wrapper.
        # Debug runtime builds enable profiling on these engines by default.
        for value in vars(sub).values():
            if isinstance(value, torch.ScriptObject) and "tensorrt.Engine" in str(
                value._type()
            ):
                if id(value) not in engines:
                    value.disable_profiling()
                    engines.add(id(value))
    return len(engines)


@torch.no_grad()
def evaluate(candidate_path, workload_path, iterations=50, warmup=10, min_speedup=1.03):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required; CPU timings cannot qualify a CUDA candidate"
        )
    from .plugin import register_candidate

    workload = read_workload(workload_path)
    candidate = load(candidate_path)
    if workload["dtype"] != candidate.dtype:
        raise ValueError("workload and candidate dtype differ")
    dtype = getattr(torch, candidate.dtype)
    activation = register_candidate(candidate_path).eval()
    baseline = Activation().eval()
    shape = (
        workload["experts_per_rank"],
        workload["rows"],
        2,
        workload["intermediate"],
    )
    # Boundary/tail cases are mandatory in addition to the profiled shape.
    shapes = list(dict.fromkeys([(1, 1, 2, 1), (2, 3, 2, 33), (3, 5, 2, 127), shape]))
    errors = []
    # A non-default stream catches kernels incorrectly using the legacy stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        for case_shape in shapes:
            for seed in (17, 53, 101):
                generator = torch.Generator(device="cuda").manual_seed(seed)
                x = torch.randn(
                    case_shape, device="cuda", dtype=dtype, generator=generator
                )
                errors.append(verify_function(activation, x, oracle(x)))
            for value in (0.0, -80.0, 80.0):
                x = torch.full(case_shape, value, device="cuda", dtype=dtype)
                errors.append(verify_function(activation, x, oracle(x)))
        torch.cuda.synchronize()

    # Benchmarks use exactly the profiled shape. Full compilation prevents a
    # missing plugin converter from silently turning into a PyTorch fallback.
    x = torch.randn(shape, device="cuda", dtype=dtype)
    trt_baseline = compile_full(baseline, x)
    trt_candidate = compile_full(activation, x)
    for module in (trt_baseline, trt_candidate):
        disable_profiling(module)
    for seed in (31, 67, 109):
        torch.manual_seed(seed)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        expected = oracle(x)
        verify_function(trt_baseline, x, expected)
        errors.append(verify_function(trt_candidate, x, expected))
    import torch_tensorrt.logging as trt_logging

    with trt_logging.errors():
        timings = benchmark(
            {
                "eager": lambda: baseline(x),
                "trt": lambda: trt_baseline(x),
                "candidate_trt": lambda: trt_candidate(x),
            },
            warmup,
            iterations,
        )
    return dict(
        status="verified",
        candidate_id=candidate.identity,
        backend=candidate.backend,
        plugin_mode="aot" if candidate.backend == "cuda" else "jit",
        workload=workload,
        environment=environment(),
        verified_cases=len(errors),
        max_abs_error=max(errors),
        timings=timings,
        decision=decide(timings, ["eager", "trt"], "candidate_trt", min_speedup),
        deployment_accepted=False,
        next_gate="distributed Qwen block correctness and slowest-rank TRT latency",
    )
