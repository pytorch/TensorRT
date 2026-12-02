#!/usr/bin/env python3
"""Slow validation tier: pretrained full Qwen, EP experts, real cached decoding.

Workers and weights remain resident across candidates/prompts. Attention/router
are replicated. Reference and candidates receive the same reference-generated
token at each decode step, with a fresh cache per candidate. Logit closeness and
greedy-token agreement are reported separately; failures are never promoted.
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from prompt_inputs import encode_prompt, load_prompts
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from moe_kernel_lab.decode_graph import DecodeGraphExperts
from moe_kernel_lab.hf_ep import EPExperts
from moe_kernel_lab.provenance import implementation_fingerprint
from moe_kernel_lab.replica_plan import ReplicaPlan

PROMPTS = {
    "explanation": "Explain to a student why the Moon has phases. Distinguish this from a lunar eclipse, using a simple example.",
    "python": "Write a Python function that merges two sorted lists without modifying the inputs. Include a test with duplicate values.",
    "arithmetic": "A shop sells notebooks for 3 dollars each. Maya buys 7 notebooks and pays with 25 dollars. Explain how much change she receives.",
}


def summarize(actual, expected, atol, rtol):
    error = actual.float() - expected.float()
    close = torch.isclose(actual.float(), expected.float(), atol=atol, rtol=rtol)
    return {
        "max_abs_error": float(error.abs().max()),
        "relative_l2": float(error.norm() / expected.float().norm().clamp_min(1e-12)),
        "close_fraction": float(close.float().mean()),
        "logits_passed": bool(close.all()),
        "expected_token": int(expected.argmax(-1).item()),
        "candidate_token": int(actual.argmax(-1).item()),
        "greedy_agreement": bool(actual.argmax(-1).eq(expected.argmax(-1)).all()),
    }


def aggregate_rank_metrics(rows, device):
    """Report worst-rank errors, while token IDs remain local to the writer.

    A collective pass/fail alone does not establish that rank zero's zero
    error also holds elsewhere. Keep the numerical maxima in the report too.
    Call outside benchmark timing, once after each accuracy sequence.
    """
    values = torch.tensor(
        [
            [
                row["max_abs_error"],
                row["relative_l2"],
                1.0 - row["close_fraction"],
                float(not row["logits_passed"]),
                float(not row["greedy_agreement"]),
            ]
            for row in rows
        ],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    for row, (absolute, relative, outside, failed, different) in zip(
        rows, values.cpu().tolist()
    ):
        row.update(
            max_abs_error=absolute,
            relative_l2=relative,
            close_fraction=1.0 - outside,
            logits_passed=not bool(failed),
            greedy_agreement=not bool(different),
            metric_scope="worst across all ranks; token IDs are from the reporting rank",
        )


def benchmark_model(
    model, original, adapters, ids, generated, modes, args, rank, reference_graphs=None
):
    """Time forwards on fixed token history, without logit-comparison overhead."""
    names = ["full_eager_one_gpu", *modes]
    samples = {name: [] for name in names}

    def run(name):
        reference = name in ("full_eager_one_gpu", "full_expert_graph")
        modules = (
            reference_graphs if name == "full_expert_graph"
            else original if reference else adapters
        )
        for layer, module in zip(model.model.layers, modules):
            layer.mlp.experts = module
        if not reference:
            for adapter in adapters:
                adapter.mode, adapter.chunk_tokens = name, args.chunk_tokens
        dist.barrier()
        torch.cuda.synchronize()
        durations = []
        if not reference or rank == 0:
            cache, current = None, ids
            for step in range(args.decode_steps):
                start = time.perf_counter()
                output = model(
                    current, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cache = output.past_key_values
                torch.cuda.synchronize()
                durations.append((time.perf_counter() - start) * 1000)
                current = generated[step].reshape(1, 1)
            del output, cache
        else:
            durations = [0.0] * args.decode_steps
        elapsed = torch.tensor(durations, device=ids.device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return elapsed.cpu().tolist()

    for name in names:
        for _ in range(args.benchmark_warmup):
            run(name)
    rounds = []
    for round_id in range(args.benchmark_rounds):
        order = names if round_id % 2 == 0 else list(reversed(names))
        row = {}
        for name in order:
            runs = [run(name) for _ in range(args.benchmark_iterations)]
            samples[name].extend(runs)
            row[name] = statistics.median(sum(run) for run in runs)
        rounds.append(row)
        if rank == 0:
            print("FULL_MODEL_BENCHMARK", round_id, json.dumps(row), flush=True)
    summaries = {}
    for name, runs in samples.items():
        prefill = [run[0] for run in runs]
        decode = [value for run in runs for value in run[1:]]
        summaries[name] = {
            "prefill_median_ms": statistics.median(prefill),
            "decode_step_median_ms": statistics.median(decode) if decode else None,
            "total_forward_median_ms": statistics.median(sum(run) for run in runs),
            "decode_tokens_per_second": (len(decode) * 1000 / sum(decode))
            if decode
            else None,
        }
    return {
        "scope": "pretrained eager forward latency; one-GPU full reference versus eight-way EP when world_size=8; replicated attention/router; no TRT engines",
        "baseline_gpus": 1,
        "candidate_gpus": dist.get_world_size(),
        "gpus_by_variant": {
            name: 1 if name in ("full_eager_one_gpu", "full_expert_graph")
            else dist.get_world_size()
            for name in names
        },
        "exclusions": "tokenization, sampling, logit comparisons, initial weight loading; retained reference weights make memory usage unrepresentative",
        "token_history": "same reference greedy tokens, fresh KV cache for each repetition",
        "timing": "per-step synchronized wall time, slowest rank; no overlap between independent requests",
        "round_total_medians_ms": rounds,
        "samples_by_step_ms": samples,
        "summaries": summaries,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "compact",
            "compact_batched",
            "chunked_serial",
            "chunked_overlap",
            "chunked_batched_serial",
            "chunked_batched_overlap",
            "replica_compact",
            "replica_hash",
            "replicated_all_reduce",
            "replicated_grouped",
            "replicated_ordered",
            "hybrid_ordered",
            "compact_return",
            "compact_return_flashinfer",
            "compact_return_cutile",
            "fixed_return",
            "hybrid_return",
            "replica_return",
            "hybrid_replica_return",
            "hybrid_return_graph",
            "hybrid_return_cutile_graph",
            "full_expert_graph",
        ],
        default=["compact", "chunked_overlap"],
    )
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--prompts", nargs="+")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--no-repeat", action="store_true")
    parser.add_argument("--benchmark-rounds", type=int, default=0)
    parser.add_argument("--benchmark-iterations", type=int, default=5)
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument(
        "--prefill-lengths",
        type=int,
        nargs="+",
        default=[0],
        help="0 uses natural prompts; positive lengths repeat/truncate the tokenized prompt",
    )
    parser.add_argument("--chunk-tokens", type=int, default=32)
    parser.add_argument("--hybrid-token-threshold", type=int, default=128)
    parser.add_argument(
        "--cutile-min-rows", type=int, default=0,
        help="Use cuTile only for this many owned expert rows; zero always tests it",
    )
    parser.add_argument(
        "--expert-backend", choices=["loop", "grouped_mm"], default="loop"
    )
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument(
        "--routing", type=Path, help="Calibration counts; required for replicas"
    )
    parser.add_argument("--calibration-prompt", default="science")
    parser.add_argument("--calibration-length", type=int, default=2048)
    parser.add_argument(
        "--calibration-lengths",
        type=int,
        nargs="+",
        help="Use a conservative replica plan across these held-out calibration lengths",
    )
    args = parser.parse_args()
    prompts, corpus = load_prompts(args.prompts_file, PROMPTS)
    args.prompts = args.prompts or list(prompts)
    if set(args.prompts) - prompts.keys():
        parser.error("requested prompt names must exist in the selected corpus")
    if args.decode_steps < 1 or any(length < 0 for length in args.prefill_lengths):
        parser.error("positive decode-steps and nonnegative prefill lengths required")
    if args.cutile_min_rows < 0:
        parser.error("cutile-min-rows must be nonnegative")
    if args.hybrid_token_threshold < 1:
        parser.error("positive hybrid token threshold required")
    if (
        args.benchmark_rounds < 0
        or args.benchmark_warmup < 0
        or args.benchmark_iterations < 1
    ):
        parser.error(
            "nonnegative rounds/warmup and positive benchmark iterations required"
        )
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=900))
    dispatch_group, return_group = dist.new_group(), dist.new_group()
    args.output.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.checkpoint.read_text())
    tokenizer = AutoTokenizer.from_pretrained(info["path"], local_files_only=True)
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        info["path"],
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
    ).eval()
    original = [layer.mlp.experts for layer in model.model.layers]
    reference_graphs = (
        [DecodeGraphExperts(expert) for expert in original]
        if "full_expert_graph" in args.modes else None
    )
    adapters = [
        EPExperts(expert, dispatch_group=dispatch_group, return_group=return_group)
        for expert in original
    ]
    for adapter in adapters:
        adapter.compact.expert_backend = args.expert_backend
        adapter.batched.expert_backend = args.expert_backend
        adapter.hybrid_token_threshold = args.hybrid_token_threshold
        if "replicated_all_reduce" in args.modes:
            adapter.install_replicated()
        if "compact_return_flashinfer" in args.modes:
            adapter.install_compact_flashinfer()
        if any(
            mode in ("compact_return_cutile", "hybrid_return_cutile_graph")
            for mode in args.modes
        ):
            adapter.install_compact_cutile(min_rows=args.cutile_min_rows)
        if "replicated_grouped" in args.modes:
            adapter.install_replicated_grouped()
        if any(
            mode
            in (
                "replicated_ordered",
                "hybrid_ordered",
                "hybrid_return",
                "hybrid_replica_return",
                "hybrid_return_graph",
                "hybrid_return_cutile_graph",
            )
            for mode in args.modes
        ):
            adapter.install_replicated_ordered()
        if any(
            mode in (
                "compact_return", "fixed_return", "hybrid_return", "hybrid_return_graph"
            )
            for mode in args.modes
        ):
            adapter.install_return_only()
        if any(
            mode in ("hybrid_return_graph", "hybrid_return_cutile_graph")
            for mode in args.modes
        ):
            adapter.install_decode_graph()
    calibration = None
    replica_plans = []
    if any(
        mode
        in (
            "replica_hash",
            "replica_compact",
            "replica_return",
            "hybrid_replica_return",
        )
        for mode in args.modes
    ):
        if args.routing is None:
            raise ValueError("replicas require held-out calibration routing counts")
        data = json.loads(args.routing.read_text())
        if data["checkpoint"]["revision"] != info["revision"]:
            raise ValueError(
                "replica calibration must match the loaded checkpoint revision"
            )
        calibration_lengths = args.calibration_lengths or [args.calibration_length]
        calibration = [
            next(
                item
                for item in data["results"]
                if item["prompt"] == args.calibration_prompt
                and item["length"] == length
            )
            for length in calibration_lengths
        ]
        if any(len(item["routing"]) != len(adapters) for item in calibration):
            raise ValueError("replica calibration must cover every model layer")
        for layer, adapter in enumerate(adapters):
            rows = [item["routing"][layer] for item in calibration]
            if any(row["layer"] != layer for row in rows):
                raise ValueError("calibration layers must be in model order")
            plan = (
                ReplicaPlan.from_profiles(
                    [row["counts"] for row in rows],
                    dist.get_world_size(),
                    extra_slots=1,
                )
                if len(rows) > 1
                else ReplicaPlan.from_counts(
                    rows[0]["counts"], dist.get_world_size(), extra_slots=1
                )
            )
            adapter.install_replica(
                plan,
                return_only=any(
                    mode in ("replica_return", "hybrid_replica_return")
                    for mode in args.modes
                ),
            )
            replica_plans.append(plan.as_dict())
            adapter.replica.expert_backend = args.expert_backend
    torch.cuda.synchronize()
    if rank == 0:
        print("LOADED", time.perf_counter() - started, flush=True)
    report = {
        "checkpoint": info,
        "world_size": dist.get_world_size(),
        "torch": torch.__version__,
        "dtype": "torch.bfloat16",
        "gpu": torch.cuda.get_device_name(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "scope": "full pretrained eager model; EP experts; replicated attention/router; fresh KV cache per run",
        "token_history": "reference greedy tokens supplied identically to every candidate",
        "input_corpus": corpus,
        "expert_backend": args.expert_backend,
        "implementation": implementation_fingerprint(),
        "chunk_tokens": args.chunk_tokens,
        "hybrid_token_threshold": args.hybrid_token_threshold,
        "cutile_min_rows": args.cutile_min_rows,
        "replica_plans": replica_plans,
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "calibration": None
        if calibration is None
        else {"prompt": args.calibration_prompt, "lengths": calibration_lengths},
        "results": [],
        "benchmarks": [],
    }

    def set_modules(modules):
        for layer, module in zip(model.model.layers, modules):
            layer.mlp.experts = module

    try:
        cases = [
            (name, text, length)
            for name, text in prompts.items()
            if name in args.prompts
            for length in args.prefill_lengths
        ]
        for prompt_name, text, length in cases:
            token_ids, preparation = encode_prompt(
                tokenizer, text, length, chat_template=True, no_repeat=args.no_repeat
            )
            ids = torch.tensor([token_ids], device=device)
            references = torch.empty(
                args.decode_steps,
                model.config.vocab_size,
                device=device,
                dtype=torch.float32,
            )
            generated = torch.empty(args.decode_steps, device=device, dtype=torch.long)
            set_modules(original)
            if rank == 0:
                cache = None
                current = ids
                for step in range(args.decode_steps):
                    output = model(
                        current, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                    cache = output.past_key_values
                    references[step] = output.logits[0, -1]
                    generated[step] = output.logits[0, -1].argmax()
                    current = generated[step].reshape(1, 1)
                del output, cache
            dist.broadcast(references, src=0)
            dist.broadcast(generated, src=0)
            for mode in args.modes:
                modules = reference_graphs if mode == "full_expert_graph" else adapters
                set_modules(modules)
                calls_before = [module.forward_calls for module in modules]
                case_graphs = (
                    reference_graphs if mode == "full_expert_graph"
                    else [adapter.decode_graph for adapter in adapters]
                    if mode in ("hybrid_return_graph", "hybrid_return_cutile_graph")
                    else []
                )
                replays_before = [graph.replays for graph in case_graphs]
                for adapter in adapters:
                    adapter.mode, adapter.chunk_tokens = mode, args.chunk_tokens
                cache = None
                current = ids
                steps = []
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for step in range(args.decode_steps):
                    output = model(
                        current, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                    cache = output.past_key_values
                    actual = output.logits[0, -1]
                    metrics = summarize(actual, references[step], args.atol, args.rtol)
                    metrics["step"] = step
                    steps.append(metrics)
                    current = generated[step].reshape(1, 1)
                torch.cuda.synchronize()
                elapsed = torch.tensor(time.perf_counter() - start, device=device)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                aggregate_rank_metrics(steps, device)
                passed = all(
                    row["logits_passed"] and row["greedy_agreement"] for row in steps
                )
                forward_calls = [
                    module.forward_calls - before
                    for module, before in zip(modules, calls_before)
                ]
                executed = all(count == args.decode_steps for count in forward_calls)
                graph_replays = [
                    graph.replays - before
                    for graph, before in zip(case_graphs, replays_before)
                ]
                if case_graphs:
                    expected_replays = args.decode_steps - int(ids.numel() != 1)
                    executed = executed and all(
                        count == expected_replays for count in graph_replays
                    )
                all_rank_pass = torch.tensor(int(passed and executed), device=device)
                dist.all_reduce(all_rank_pass, op=dist.ReduceOp.MIN)
                passed = bool(all_rank_pass.item())
                row = {
                    "prompt": prompt_name,
                    "text": text if args.prompts_file is None else None,
                    "text_excerpt": text[:240] if args.prompts_file else None,
                    "input_preparation": preparation,
                    "input_tokens": ids.numel(),
                    "prompt_kind": (
                        "controlled nonrepeated document excerpt"
                        if args.no_repeat
                        else "controlled repeated chat tokens"
                        if length
                        else "natural held-out prompt"
                    ),
                    "mode": mode,
                    "passed": passed,
                    "adapter_forward_calls": forward_calls,
                    "graph_replays_per_layer": graph_replays,
                    "all_ranks_checked": True,
                    "execution_scope": (
                        "independent full models on every rank for accuracy; only rank zero timed"
                        if mode == "full_expert_graph"
                        else "cooperating EP ranks with replicated attention/router"
                    ),
                    "steps": steps,
                    "wall_seconds": float(elapsed),
                    "reference_text": tokenizer.decode(generated.tolist()),
                    "candidate_tokens_on_reference_history": tokenizer.decode(
                        [item["candidate_token"] for item in steps]
                    ),
                }
                report["results"].append(row)
                if rank == 0:
                    (args.output / "report.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    print(
                        "FULL_MODEL",
                        prompt_name,
                        mode,
                        "passed",
                        passed,
                        "max_abs",
                        max(item["max_abs_error"] for item in steps),
                        "greedy_matches",
                        sum(item["greedy_agreement"] for item in steps),
                        flush=True,
                    )
                del output, cache
            if args.benchmark_rounds:
                eligible_modes = [
                    row["mode"]
                    for row in report["results"]
                    if row["prompt"] == prompt_name
                    and row["input_tokens"] == ids.numel()
                    and row["passed"]
                ]
                benchmark = benchmark_model(
                    model,
                    original,
                    adapters,
                    ids,
                    generated,
                    eligible_modes,
                    args,
                    rank,
                    reference_graphs,
                )
                benchmark.update(prompt=prompt_name, input_tokens=ids.numel())
                report["benchmarks"].append(benchmark)
                if rank == 0:
                    (args.output / "report.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
        graph_statistics = {
            "full_expert_graph": [x.statistics() for x in reference_graphs or []],
            "hybrid_return_graph": [
                x.decode_graph.statistics() for x in adapters if x.decode_graph is not None
            ],
        }
        if "hybrid_return_cutile_graph" in args.modes:
            # Both hybrid modes share the same graph object. Per-case replay
            # deltas above independently prove that each mode exercised it.
            graph_statistics["hybrid_return_cutile_graph"] = graph_statistics["hybrid_return_graph"]
        if any(graph_statistics.values()):
            all_statistics = [None] * dist.get_world_size()
            dist.all_gather_object(all_statistics, graph_statistics)
            report["graph_statistics_by_rank"] = all_statistics
            if args.decode_steps > 1:
                minimum_replays = len(cases) * (args.decode_steps - 1)
                expected_modes = {
                    mode for mode in args.modes
                    if mode in (
                        "full_expert_graph", "hybrid_return_graph", "hybrid_return_cutile_graph"
                    )
                }
                report["graph_execution_passed"] = all(
                    len(statistics_by_mode[mode]) == len(original)
                    and all(
                        item["captures"] == 1 and item["replays"] >= minimum_replays
                        for item in statistics_by_mode[mode]
                    )
                    for statistics_by_mode in all_statistics
                    for mode in expected_modes
                )
                report["minimum_expected_graph_replays_per_layer"] = minimum_replays
            report["graph_scope"] = (
                "single-token expert computation/communication only; input copies and "
                "output clones included in timings; first-call capture happens during "
                "accuracy validation and is excluded from steady-state timing; "
                "attention/router/cache remain eager"
            )
        report["passed"] = all(row["passed"] for row in report["results"]) and report.get(
            "graph_execution_passed", True
        )
        if rank == 0:
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
        if not report["passed"]:
            raise RuntimeError("full-model correctness failed; see report.json")
    finally:
        for module in reference_graphs or []:
            module.close()
        for adapter in adapters:
            if adapter.decode_graph is not None:
                adapter.decode_graph.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
