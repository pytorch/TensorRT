"""Shared benchmark and acceptance rules for local and distributed runs."""

from __future__ import annotations

import math
import statistics
import time

import torch
import torch.distributed as dist


def compare_output(actual, expected, rtol, atol, relative_l2_limit=0.02):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, float("inf"), float("inf")
    difference = actual.float() - expected.float()
    max_abs = difference.abs().max().item()
    relative_l2 = (
        torch.linalg.vector_norm(difference)
        / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
    ).item()
    # Tiny random MoE outputs may all be below atol. Reject a zero-output
    # candidate even when that would pass an elementwise absolute check.
    okay = (
        bool(torch.isfinite(actual).all())
        and torch.allclose(actual.float(), expected.float(), rtol=rtol, atol=atol)
        and relative_l2 <= relative_l2_limit
    )
    return okay, max_abs, relative_l2


def environment():
    import tensorrt
    import torch_tensorrt

    return dict(
        torch=torch.__version__,
        torch_tensorrt=torch_tensorrt.__version__,
        tensorrt=tensorrt.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        compute_capability=list(torch.cuda.get_device_capability()),
    )


def summarize(samples):
    if not samples or any(not math.isfinite(t) or t <= 0 for t in samples):
        raise ValueError("latency samples must be finite and positive")
    ordered = sorted(samples)
    return dict(
        median_ms=statistics.median(samples),
        p95_ms=ordered[math.ceil(len(samples) * 0.95) - 1],
        samples_ms=samples,
    )


@torch.no_grad()
def benchmark(functions, warmup=10, iterations=50, distributed=False):
    """Synchronized wall latency, rotating order; includes Python/launch cost.

    For MD acceptance, each sample is the MAX across ranks. Barriers and the
    statistics reduction are outside the timed region. All ranks must pass
    functions in the same order and use the same iteration counts.
    """
    if warmup < 0 or iterations < 1 or not functions:
        raise ValueError("invalid benchmark configuration")
    for fn in functions.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    names = list(functions)
    timings = {name: [] for name in names}
    for iteration in range(iterations):
        order = names[iteration % len(names) :] + names[: iteration % len(names)]
        for name in order:
            if distributed:
                dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            functions[name]()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            if distributed:
                value = torch.tensor(elapsed_ms, device="cuda", dtype=torch.float64)
                dist.all_reduce(value, op=dist.ReduceOp.MAX)
                elapsed_ms = value.item()
            timings[name].append(elapsed_ms)
    return {name: summarize(samples) for name, samples in timings.items()}


def decide(timings, baseline_names, candidate_name, min_speedup=1.03):
    if not math.isfinite(min_speedup) or min_speedup <= 1:
        raise ValueError("min_speedup must be finite and greater than one")
    best = min(baseline_names, key=lambda name: timings[name]["median_ms"])
    baseline = timings[best]
    candidate = timings[candidate_name]
    speedup = baseline["median_ms"] / candidate["median_ms"]
    # Do not promote median gains accompanied by a p95 regression.
    accepted = speedup >= min_speedup and candidate["p95_ms"] <= baseline["p95_ms"]
    return dict(
        best_baseline=best,
        speedup=speedup,
        min_speedup=min_speedup,
        performance_pass=accepted,
    )
