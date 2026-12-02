"""External-agent adapter. Each generated CUDA candidate runs in a fresh worker."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .candidate import seal, write_json
from .harness import read_workload


def run_process(argv, cwd, log, timeout):
    """No shell expansion; terminate the process group on timeout (POSIX)."""
    with Path(log).open("w") as output:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError(f"process exceeded {timeout}s; see {log}")


def worker(
    candidate,
    workload,
    report,
    log,
    timeout=600,
    iterations=50,
    warmup=10,
    min_speedup=1.03,
):
    root = Path(__file__).resolve().parents[1]
    argv = [
        sys.executable,
        "-m",
        "moe_kernel_lab",
        "worker",
        "--candidate",
        str(Path(candidate).resolve()),
        "--workload",
        str(Path(workload).resolve()),
        "--report",
        str(Path(report).resolve()),
        "--iterations",
        str(iterations),
        "--warmup",
        str(warmup),
        "--min-speedup",
        str(min_speedup),
    ]
    report = Path(report)
    report.unlink(missing_ok=True)
    try:
        code = run_process(argv, root, log, timeout)
        result = json.loads(report.read_text()) if report.exists() else {}
        if code != 0 or result.get("status") != "verified":
            return dict(status="rejected", returncode=code, detail=result, log=str(log))
        return result
    except Exception as exc:
        return dict(status="rejected", error=str(exc), log=str(log))


def tune(workload_path, output_dir, agent_command, attempts=3, timeout=600):
    """Agent argv must include {task}; task.json specifies its output contract.

    This adapter deliberately does not choose an LLM provider, embed API keys,
    or treat generated code as trusted. Use an agent CLI with a workspace
    scoped to the attempt directory. Candidate execution needs a GPU worker.
    """
    if (
        not isinstance(agent_command, list)
        or not agent_command
        or not all(isinstance(arg, str) for arg in agent_command)
        or not any("{task}" in arg for arg in agent_command)
    ):
        raise ValueError("agent-command must be a JSON argv array containing {task}")
    if attempts < 1 or timeout <= 0:
        raise ValueError("attempts and timeout must be positive")
    workload_path = Path(workload_path).resolve()
    workload = read_workload(workload_path)
    output_dir = Path(output_dir).resolve()
    # Never reuse reports from a previous run.
    output_dir.mkdir(parents=True, exist_ok=False)
    feedback, shortlist = [], []
    for attempt in range(attempts):
        trial = output_dir / f"attempt-{attempt:03d}"
        trial.mkdir()
        source = trial / "candidate.cu"
        source.write_text(Path(__file__).with_name("silu_mul.cu").read_text())
        task = trial / "task.json"
        write_json(
            task,
            dict(
                objective="Optimize fused SiLU(gate) * up for the supplied Qwen MoE rank-local workload.",
                workload=workload,
                input_layout="contiguous [experts_per_rank, rows, 2, intermediate]",
                output_layout="contiguous [experts_per_rank, rows, intermediate]",
                abi="extern C __global__ void qwen_silu_mul(const scalar_t* x, int input_numel, int width, scalar_t* y)",
                supplied_helpers="scalar_t, as_float(scalar_t), as_scalar(float); selected dtype is fixed",
                launch="ceil(output_numel / block_size) blocks, one-dimensional; tails must be masked",
                required_outputs={
                    "cuda_source": str(source),
                    "launch_config": str(trial / "launch.json"),
                },
                launch_config_schema={"block_size": "one of 64, 128, 256, 512"},
                constraints=[
                    "Preserve the ABI and finite-input numerical behavior, including low-precision intermediate rounding.",
                    "Do not mutate inputs or use host calls, collectives, external files, weights, or persistent state.",
                    "Correct for all positive shapes, including odd widths and partial blocks.",
                    "Edit only candidate.cu and launch.json; the runner owns verification and measurement.",
                ],
                previous_attempts=feedback,
            ),
        )
        try:
            argv = [arg.replace("{task}", str(task)) for arg in agent_command]
            code = run_process(argv, trial, trial / "agent.log", timeout)
            if code:
                raise RuntimeError(f"agent exited {code}; see agent.log")
            config = json.loads((trial / "launch.json").read_text())
            candidate = seal(
                source,
                trial / "candidate.json",
                workload["dtype"],
                config["block_size"],
            )
            result = worker(
                trial / "candidate.json",
                workload_path,
                trial / "measurement.json",
                trial / "worker.log",
                timeout,
            )
            if (
                result.get("candidate_id") != candidate.identity
                and result.get("status") == "verified"
            ):
                raise RuntimeError("worker returned a different candidate identity")
            if (
                result.get("status") == "verified"
                and result["decision"]["performance_pass"]
            ):
                shortlist.append(
                    dict(candidate=str(trial / "candidate.json"), measurement=result)
                )
        except Exception as exc:
            result = dict(status="rejected", error=str(exc))
        # Raw failed-worker traces stay on disk for both user and next agent.
        feedback.append(dict(attempt=attempt, result=result, directory=str(trial)))
        write_json(trial / "result.json", result)
    shortlist.sort(
        key=lambda item: item["measurement"]["timings"]["candidate_trt"]["median_ms"]
    )
    summary = dict(
        attempts=feedback,
        shortlist=shortlist,
        deployment_accepted=False,
        next_gate="Run expert_parallel_qwen_export.py --kernel-candidate on target GPUs.",
    )
    write_json(output_dir / "summary.json", summary)
    return summary
