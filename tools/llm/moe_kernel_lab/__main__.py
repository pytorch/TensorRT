"""Run from tools/llm: python -m moe_kernel_lab --help."""

import argparse
import json
from pathlib import Path

from .candidate import BACKENDS, DTYPES, seal, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser(
        "seal", help="snapshot CUDA source and create a hashed manifest"
    )
    pack.add_argument("--source", type=Path)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    pack.add_argument("--block-size", type=int, default=256)
    pack.add_argument("--backend", choices=BACKENDS, default="cuda")
    for name in ("evaluate", "worker"):
        evaluation = commands.add_parser(
            name, help="verify and measure on CUDA + TensorRT"
        )
        evaluation.add_argument("--candidate", type=Path, required=True)
        evaluation.add_argument("--workload", type=Path, required=True)
        evaluation.add_argument("--report", type=Path, required=True)
        evaluation.add_argument("--iterations", type=int, default=50)
        evaluation.add_argument("--warmup", type=int, default=10)
        evaluation.add_argument("--min-speedup", type=float, default=1.03)
        evaluation.add_argument("--timeout", type=int, default=600)
    tuning = commands.add_parser(
        "tune", help="agent generation -> isolated verify/benchmark -> feedback"
    )
    tuning.add_argument("--workload", type=Path, required=True)
    tuning.add_argument("--output", type=Path, required=True)
    tuning.add_argument(
        "--agent-command",
        required=True,
        help='JSON argv array, e.g. ["my-agent", "--task", "{task}"]',
    )
    tuning.add_argument("--attempts", type=int, default=3)
    tuning.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.command == "seal":
        source = args.source or Path(__file__).with_name(
            "silu_mul.cu" if args.backend == "cuda" else "silu_mul_cutile.py"
        )
        candidate = seal(source, args.output, args.dtype, args.block_size, args.backend)
        print(candidate.identity)
        return 0
    if args.command == "tune":
        from .tune import tune

        result = tune(
            args.workload,
            args.output,
            json.loads(args.agent_command),
            args.attempts,
            args.timeout,
        )
        print(
            f"{len(result['shortlist'])} candidates shortlisted; distributed acceptance still required"
        )
        return 0
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "evaluate":
        from .tune import worker

        result = worker(
            args.candidate,
            args.workload,
            args.report,
            args.report.with_suffix(".log"),
            args.timeout,
            args.iterations,
            args.warmup,
            args.min_speedup,
        )
    else:
        from .harness import evaluate

        try:
            result = evaluate(
                args.candidate,
                args.workload,
                args.iterations,
                args.warmup,
                args.min_speedup,
            )
        except Exception as exc:
            result = dict(
                status="rejected",
                error=f"{type(exc).__name__}: {exc}",
                deployment_accepted=False,
            )
    write_json(args.report, result)
    print(
        json.dumps(
            {k: result[k] for k in ("status", "decision", "error") if k in result}
        )
    )
    return 0 if result.get("status") == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
