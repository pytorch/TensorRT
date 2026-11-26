# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate one Torch-TensorRT optimization candidate in a fresh process.

Each invocation builds the original model, loads the candidate modules
(decompositions, lowering passes, Triton ``triton_op`` registrations, or an
exported-program rewrite), compiles with ``compile_with_report``, validates
against the *original* model, benchmarks, and writes one JSON result. Every
stage failure is reported in the JSON instead of only raising.

Example::

    /absolute/path/to/env/bin/python evaluate_candidate.py \\
        --model factories.py:make_model --inputs factories.py:make_inputs \\
        --settings '{"optimization_level": 5}' \\
        --candidate accepted_lowering.py --candidate new_kernel.py \\
        --incumbent runs/best.json --output runs/candidate_3.json

Factories:
    model factory   ``f(**model_kwargs) -> nn.Module | ExportedProgram``
    inputs factory  ``f(**inputs_kwargs) -> tuple | InputSample | list[InputSample]``

Candidate modules are imported in order before export and compilation. A candidate may
define ``transform_model(model) -> nn.Module``, applied to a deep copy of the
model before export, and ``transform_exported_program(ep) -> ExportedProgram``
to rewrite the exported graph; the reference model is never transformed.

Each evaluation builds with a fresh TensorRT timing cache unless the settings
name a ``timing_cache_path``, so tactic selection never depends on earlier
evaluations. Every result records the interpreter, package versions and GPU
under ``environment``; ``--profile`` adds a CUDA kernel-time breakdown of the
compiled module under ``profile``.
``--save-artifact`` atomically saves the validated, benchmarked winner; when
an incumbent is supplied, the candidate must also exceed the noise threshold.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

RESULT_VERSION = 1
STAGES = (
    "load",
    "capture",
    "candidate",
    "compile",
    "validation",
    "benchmark",
    "artifact",
)


class StageError(Exception):
    """A failure attributed to one evaluation stage."""

    def __init__(self, stage: str, error: BaseException) -> None:
        super().__init__(str(error))
        self.stage = stage
        self.error = error


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def load_factory(spec: str, name: str) -> Callable[..., Any]:
    """Resolve ``file.py:function`` to a callable."""
    path, sep, function = spec.rpartition(":")
    if not sep or not path or not function:
        raise ValueError(f"factory must be 'file.py:function', got {spec!r}")
    module = _load_module(Path(path).resolve(), name)
    factory: Callable[..., Any] | None = getattr(module, function, None)
    if not callable(factory):
        raise ValueError(f"{spec!r} does not name a callable")
    return factory


def _json_arg(value: str | None) -> dict[str, Any]:
    """Parse a JSON object given inline or as ``@path``."""
    if not value:
        return {}
    text = Path(value[1:]).read_text() if value.startswith("@") else value
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def to_samples(value: Any) -> list[Any]:
    from torch_tensorrt.verification import InputSample

    if isinstance(value, InputSample):
        return [value]
    if (
        isinstance(value, list)
        and value
        and all(isinstance(v, InputSample) for v in value)
    ):
        return value
    if isinstance(value, (tuple, list)):
        return [InputSample(args=tuple(value), sample_id="0")]
    return [InputSample(args=(value,), sample_id="0")]


def summarize_analysis(analysis: Any) -> dict[str, Any]:
    """Graph and partition evidence an agent uses to confirm a rewrite."""
    if analysis is None:
        return {}
    trt_ops: Counter[str] = Counter()
    torch_ops: Counter[str] = Counter()
    unsupported: Counter[str] = Counter()
    for node in analysis.nodes:
        if node.kind.value != "computational":
            continue
        if node.assignment.value == "tensorrt":
            trt_ops[node.operator] += 1
        else:
            torch_ops[node.operator] += 1
            if not node.eligible:
                unsupported[node.operator] += 1
    return {
        "coverage": analysis.coverage.to_dict(),
        "partitions": [
            {"id": p.partition_id, "kind": p.kind, "nodes": len(p.node_ids)}
            for p in analysis.partitions
        ],
        "tensorrt_partitions": sum(p.kind == "tensorrt" for p in analysis.partitions),
        "tensorrt_operators": dict(sorted(trt_ops.items())),
        "pytorch_operators": dict(sorted(torch_ops.items())),
        "unsupported_operators": dict(sorted(unsupported.items())),
    }


def disable_engine_profiling(module: Any) -> int:
    """Turn off per-engine profiling, which debug builds enable by default.

    Debug builds of the C++ runtime attach a layer profiler and trace recorders
    to every engine, which can dominate measured latency.
    """
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    engines = [m for m in module.modules() if isinstance(m, TorchTensorRTModule)]
    for engine in engines:
        engine.disable_profiling()
    return len(engines)


def collect_environment() -> dict[str, Any]:
    """Interpreter, package versions, and GPU, so results from different
    environments are never compared by accident."""
    import torch
    import torch_tensorrt

    env: dict[str, Any] = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "sys_prefix": sys.prefix,
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
        "torch": torch.__version__,
        "torch_tensorrt": torch_tensorrt.__version__,
        "cuda": torch.version.cuda,
    }
    for package in ("tensorrt", "transformers", "triton"):
        try:
            env[package] = importlib.import_module(package).__version__
        except Exception:  # noqa: BLE001 - optional packages
            env[package] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name()
        env["compute_capability"] = list(torch.cuda.get_device_capability())
    return env


def kernel_breakdown(
    compiled: Any, sample: Any, iterations: int, top: int
) -> dict[str, Any]:
    """CUDA kernel time per call of the compiled module, grouped by kernel name."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    kwargs = dict(sample.kwargs or {})
    # Matches validate()/benchmark(): CUDA Graph buffers recorded there are
    # inference tensors and cannot be updated outside inference mode.
    with torch.inference_mode():
        for _ in range(10):
            compiled(*sample.args, **kwargs)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iterations):
                compiled(*sample.args, **kwargs)
            torch.cuda.synchronize()

    per_kernel: defaultdict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            per_kernel[event.name][0] += event.device_time_total
            per_kernel[event.name][1] += 1
    total_us = sum(t for t, _ in per_kernel.values())
    ranked = sorted(per_kernel.items(), key=lambda item: -item[1][0])
    return {
        "benchmark_sample": sample.sample_id,
        "iterations": iterations,
        "kernel_ms_per_call": total_us / iterations / 1000,
        "kernels_per_call": sum(n for _, n in per_kernel.values()) / iterations,
        "top_kernels": [
            {
                "name": name,
                "ms_per_call": t / iterations / 1000,
                "launches_per_call": n / iterations,
                "share": t / total_us if total_us else 0.0,
            }
            for name, (t, n) in ranked[:top]
        ],
    }


def latency_summary(medians: list[float]) -> dict[str, Any]:
    center = statistics.median(medians)
    return {
        "median": center,
        "repeat_medians": medians,
        "spread": (max(medians) - min(medians)) / center if center else 0.0,
    }


def compare(
    candidate: dict[str, Any], incumbent: dict[str, Any], min_improvement: float
) -> dict[str, Any]:
    """Speedup over an incumbent result and whether it exceeds measured noise.

    threshold = max(min_improvement, 2 * max(candidate spread, incumbent spread))
    """
    speedup = incumbent["median"] / candidate["median"]
    threshold = max(min_improvement, 2 * max(candidate["spread"], incumbent["spread"]))
    return {
        "incumbent_median_ms": incumbent["median"],
        "speedup": speedup,
        "noise_threshold": threshold,
        "exceeds_noise": speedup > 1 + threshold,
    }


def comparison_contract(result: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match before two benchmark results are comparable."""
    latency = result.get("latency_ms") or {}
    validation = result.get("validation") or {}
    return {
        "environment": result.get("environment"),
        "samples": result.get("samples"),
        "atol": validation.get("atol"),
        "rtol": validation.get("rtol"),
        "metric": latency.get("metric"),
        "benchmark_sample": latency.get("benchmark_sample"),
        "seed": latency.get("seed"),
        "warmup": latency.get("warmup"),
        "iterations": latency.get("iterations"),
        "repeats": latency.get("repeats"),
    }


def require_compatible_incumbent(
    candidate: dict[str, Any], incumbent: dict[str, Any]
) -> None:
    """Reject latency comparisons made under different benchmark contracts."""
    candidate_contract = comparison_contract(candidate)
    incumbent_contract = comparison_contract(incumbent)
    mismatches = [
        name
        for name, value in candidate_contract.items()
        if value is None
        or incumbent_contract.get(name) is None
        or value != incumbent_contract[name]
    ]
    if mismatches:
        raise ValueError(
            "incompatible incumbent comparison; mismatched or missing fields: "
            + ", ".join(mismatches)
        )


def save_artifact(module: Any, destination: str) -> dict[str, Any]:
    """Atomically save a validated compiled module as an ExportedProgram."""
    import torch_tensorrt

    path = Path(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=path.suffix, dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        torch_tensorrt.save(
            module,
            str(temporary),
            output_format="exported_program",
            retrace=False,
            pickle_protocol=4,
        )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("torch_tensorrt.save did not write an artifact")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(path),
        "format": "exported_program",
        "size_bytes": path.stat().st_size,
        "validated_before_save": True,
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = {
        "version": RESULT_VERSION,
        "status": "failed",
        "failed_stage": None,
        "error": None,
        "settings": {},
        "candidates": [str(Path(c).resolve()) for c in args.candidate],
        "cudagraphs": args.cudagraphs,
    }
    stage = "load"
    try:
        result["settings"] = _json_arg(args.settings)
        import torch
        import torch_tensorrt
        from torch_tensorrt.reporting import CompilationFailed
        from torch_tensorrt.verification import benchmark, validate

        result["environment"] = collect_environment()
        model_factory = load_factory(args.model, "_agent_model_factory")
        inputs_factory = load_factory(args.inputs, "_agent_inputs_factory")

        stage = "capture"
        torch.manual_seed(args.seed)
        captured = model_factory(**_json_arg(args.model_kwargs))
        samples = to_samples(inputs_factory(**_json_arg(args.inputs_kwargs)))
        first = samples[0]
        if isinstance(captured, torch.export.ExportedProgram):
            exported = captured
            reference = captured.module()
        else:
            exported = None
            reference = captured.eval()
        result["samples"] = [
            {"sample_id": s.sample_id, "profile": s.profile} for s in samples
        ]

        stage = "candidate"
        modules = [
            _load_module(Path(path).resolve(), f"_agent_candidate_{index}")
            for index, path in enumerate(args.candidate)
        ]
        model_transforms = [
            m.transform_model for m in modules if hasattr(m, "transform_model")
        ]
        if model_transforms:
            if exported is not None:
                raise TypeError("transform_model requires an nn.Module model factory")
            export_source = copy.deepcopy(reference)
            for transform_model in model_transforms:
                export_source = transform_model(export_source)
        else:
            export_source = reference
        if exported is None:
            if not model_transforms:
                stage = "capture"
            exported = torch.export.export(export_source, first.args, first.kwargs)
            del export_source
        stage = "candidate"
        for path, module in zip(args.candidate, modules):
            transform = getattr(module, "transform_exported_program", None)
            if transform is not None:
                exported = transform(exported)
                if not isinstance(exported, torch.export.ExportedProgram):
                    raise TypeError(
                        f"{path}: transform_exported_program must return an ExportedProgram"
                    )

        stage = "compile"
        settings = dict(result["settings"])
        result["timing_cache"] = settings.get("timing_cache_path", "fresh")
        try:
            with tempfile.TemporaryDirectory(prefix="agent_timing_cache_") as cache:
                settings.setdefault(
                    "timing_cache_path", str(Path(cache) / "timing_cache.bin")
                )
                compiled_result = torch_tensorrt.dynamo.compile_with_report(
                    exported,
                    arg_inputs=list(first.args),
                    kwarg_inputs=dict(first.kwargs) or None,
                    diagnostics_dir=args.diagnostics_dir,
                    **settings,
                )
        except CompilationFailed as failure:
            result["graph"] = summarize_analysis(failure.report.analysis)
            report_failure = failure.report.failure
            raise StageError(
                "compile",
                RuntimeError(
                    report_failure.message if report_failure else str(failure)
                ),
            ) from failure
        report = compiled_result.report
        result["effective_settings"] = report.settings
        result["graph"] = summarize_analysis(report.analysis)
        result["engines"] = [
            {
                "engine_id": e.engine_id,
                "status": e.status.value,
                "build_seconds": e.elapsed_seconds,
            }
            for e in report.engines
        ]
        compiled = compiled_result.module
        result["profiling_disabled_engines"] = disable_engine_profiling(compiled)

        cudagraphs = (
            torch_tensorrt.runtime.enable_cudagraphs(compiled)
            if args.cudagraphs
            else None
        )
        if cudagraphs is not None:
            compiled = cudagraphs.__enter__()
        try:
            stage = "validation"
            validation = validate(
                reference,
                compiled,
                samples,
                atol=args.atol,
                rtol=args.rtol,
                seed=args.seed,
            )
            worst = max(
                validation.outputs,
                key=lambda o: o.max_abs_error or 0.0,
                default=None,
            )
            result["validation"] = {
                "passed": validation.passed,
                "atol": validation.atol,
                "rtol": validation.rtol,
                "samples": validation.sample_count,
                "passed_samples": validation.passed_samples,
                "max_abs_error": worst.max_abs_error if worst else None,
                "max_relative_error": max(
                    (o.max_relative_error or 0.0 for o in validation.outputs),
                    default=None,
                ),
                "failed_outputs": [
                    {"sample_id": o.sample_id, "path": o.path, "reason": o.reason}
                    for o in validation.outputs
                    if not o.passed
                ],
            }
            if not validation.passed:
                raise StageError(
                    "validation",
                    AssertionError("compiled outputs differ from the original model"),
                )
            sample = samples[args.benchmark_sample]
            if args.skip_benchmark:
                if args.profile:
                    result["profile"] = _profile(compiled, sample, args)
                result["status"] = "succeeded"
                return result

            stage = "benchmark"
            compiled_medians, reference_medians = [], []
            metric = "device"
            for repeat in range(args.repeats):
                report = benchmark(
                    reference,
                    compiled,
                    sample,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    seed=args.seed,
                )
                if not report.compiled.device_statistics:
                    metric = "wall"
                key = f"{metric}_statistics"
                compiled_medians.append(getattr(report.compiled, key)["median"])
                reference_medians.append(getattr(report.reference, key)["median"])
            if args.profile:
                result["profile"] = _profile(compiled, sample, args)
        finally:
            if cudagraphs is not None:
                cudagraphs.__exit__(None, None, None)

        result["latency_ms"] = {
            "metric": metric,
            "benchmark_sample": sample.sample_id,
            "seed": args.seed,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            **latency_summary(compiled_medians),
        }
        result["reference_latency_ms"] = latency_summary(reference_medians)
        result["speedup_vs_reference"] = (
            result["reference_latency_ms"]["median"] / result["latency_ms"]["median"]
        )
        if args.incumbent:
            incumbent = json.loads(Path(args.incumbent).read_text())
            if incumbent.get("status") != "succeeded" or "latency_ms" not in incumbent:
                raise ValueError(
                    f"{args.incumbent} is not a successful benchmark result"
                )
            require_compatible_incumbent(result, incumbent)
            result["comparison"] = compare(
                result["latency_ms"], incumbent["latency_ms"], args.min_improvement
            )
        if args.save_artifact:
            if args.incumbent and not result["comparison"]["exceeds_noise"]:
                raise StageError(
                    "artifact",
                    ValueError(
                        "refusing to save a candidate that does not exceed "
                        "the incumbent's noise threshold"
                    ),
                )
            stage = "artifact"
            result["artifact"] = save_artifact(
                compiled_result.module, args.save_artifact
            )
            result["artifact"]["benchmarked_with_cudagraphs"] = args.cudagraphs
        result["status"] = "succeeded"
    except StageError as error:
        result["failed_stage"] = error.stage
        result["error"] = _error(error.error)
    except Exception as error:  # noqa: BLE001 - every failure becomes a result
        result["failed_stage"] = stage
        result["error"] = _error(error)
    return result


def _profile(compiled: Any, sample: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Profiling is diagnostic: its failure is recorded, not an evaluation failure."""
    try:
        return kernel_breakdown(
            compiled, sample, args.profile_iterations, args.profile_top
        )
    except Exception as error:  # noqa: BLE001
        return {"error": _error(error)}


def _error(error: BaseException) -> dict[str, str]:
    return {
        "type": type(error).__name__,
        "message": str(error)[:2048],
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )[-8192:],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="file.py:function")
    parser.add_argument("--model-kwargs", help="JSON object or @file")
    parser.add_argument("--inputs", required=True, help="file.py:function")
    parser.add_argument("--inputs-kwargs", help="JSON object or @file")
    parser.add_argument(
        "--settings", help="compile_with_report settings: JSON object or @file"
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="candidate module to import before export and compile (repeatable, in order)",
    )
    parser.add_argument(
        "--cudagraphs",
        action="store_true",
        help="run validation and benchmark under torch_tensorrt.runtime.enable_cudagraphs",
    )
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--benchmark-sample", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="benchmark repeats used to measure spread",
    )
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="record a CUDA kernel-time breakdown of the compiled module on the benchmark sample",
    )
    parser.add_argument("--profile-iterations", type=int, default=20)
    parser.add_argument("--profile-top", type=int, default=30)
    parser.add_argument("--incumbent", help="result JSON of the current best candidate")
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.02,
        help="minimum relative speedup over the incumbent",
    )
    parser.add_argument("--diagnostics-dir")
    parser.add_argument(
        "--save-artifact",
        help="atomically save the validated winner as an ExportedProgram",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.profile_iterations < 1:
        parser.error("--profile-iterations must be >= 1")
    if args.save_artifact and args.skip_benchmark:
        parser.error("--save-artifact requires benchmarking")
    if args.save_artifact:
        artifact = Path(args.save_artifact).resolve()
        if artifact == Path(args.output).resolve():
            parser.error("--save-artifact and --output must name different files")
        if args.incumbent and artifact == Path(args.incumbent).resolve():
            parser.error("--save-artifact must not overwrite --incumbent")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = evaluate(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    summary = {k: result.get(k) for k in ("status", "failed_stage")}
    if "latency_ms" in result:
        summary["median_ms"] = result["latency_ms"]["median"]
    if "comparison" in result:
        summary["comparison"] = result["comparison"]
    print(json.dumps(summary))
    return 0 if result["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
