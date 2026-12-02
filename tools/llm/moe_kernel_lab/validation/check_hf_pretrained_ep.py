#!/usr/bin/env python3
"""Validate pretrained Qwen with Hugging Face's public EP loader.

Explicit replicate TP rules keep attention/router full while HF shards experts.
Both EP implementations receive identical reference-generated token histories.
This checks eager public-API execution, not TensorRT compilation or serving.
"""

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from check_full_model import PROMPTS, aggregate_rank_metrics, summarize
from hf_api_probe import resolve_ep_implementation
from moe_kernel_lab.decode_graph import DecodeGraphExperts
from moe_kernel_lab.hf_ep_backend import replicated_tp_plan_from_config
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.distributed import DistributedConfig


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--implementation",
        choices=[
            "all_to_all",
            "all_reduce",
            "ordered_slots",
            "hybrid_ordered",
            "return_only",
            "hybrid_return",
            "hybrid_return_graph",
        ],
        default="all_to_all",
    )
    parser.add_argument(
        "--prefill-lengths", nargs="+", type=int, default=[0, 512, 2048, 8192]
    )
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--benchmark-rounds", type=int, default=3)
    parser.add_argument("--benchmark-iterations", type=int, default=3)
    parser.add_argument("--graph-reference", action="store_true")
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    args = parser.parse_args()
    if args.decode_steps < 1 or min(args.prefill_lengths) < 0:
        parser.error("positive decode steps and nonnegative prefill lengths required")
    if args.benchmark_rounds < 0 or args.benchmark_iterations < 1:
        parser.error("nonnegative rounds and positive iterations required")
    if args.graph_reference and args.decode_steps < 2:
        parser.error("graph-reference requires cached decoding steps")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=900))
    rank, world = dist.get_rank(), dist.get_world_size()
    args.output.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.checkpoint.read_text())
    report = {
        "checkpoint": info,
        "world_size": world,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "implementation": args.implementation,
        "scope": (
            "public HF pretrained eager API with locally registered EP routing; HF expert computation; no TensorRT engine"
            if args.implementation not in ("all_to_all", "all_reduce")
            else "public HF pretrained eager EP API; no custom expert adapters or TensorRT engines"
        ),
        "token_history": "same full-model reference greedy history, fresh KV cache per run",
        "dtype": "torch.bfloat16",
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "results": [],
        "benchmarks": [],
        "deployment_accepted": False,
    }
    reference_graphs, reference_experts = [], []
    if args.graph_reference:
        report["reference_graph_checks"] = []

    def save():
        if rank == 0:
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )

    try:
        tokenizer = AutoTokenizer.from_pretrained(info["path"], local_files_only=True)
        reference = None
        if rank == 0:
            reference = AutoModelForCausalLM.from_pretrained(
                info["path"],
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": device},
                attn_implementation="sdpa",
                experts_implementation="grouped_mm",
            ).eval()
            if args.graph_reference:
                reference_experts = [
                    layer.mlp.experts for layer in reference.model.layers
                ]
                reference_graphs = [
                    DecodeGraphExperts(expert) for expert in reference_experts
                ]

        def select_reference(graph):
            if rank == 0 and args.graph_reference:
                experts = reference_graphs if graph else reference_experts
                for layer, expert in zip(reference.model.layers, experts):
                    layer.mlp.experts = expert

        dist.barrier()
        plan = [
            replicated_tp_plan_from_config(
                AutoConfig.from_pretrained(info["path"], local_files_only=True)
            )
            if rank == 0
            else None
        ]
        dist.broadcast_object_list(plan, src=0, device=device)
        config = DistributedConfig(
            tp_size=world,
            tp_plan=plan[0],
            ep_size=world,
            ep_implementation=resolve_ep_implementation(args.implementation),
        )
        model = AutoModelForCausalLM.from_pretrained(
            info["path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            experts_implementation="grouped_mm",
            distributed_config=config,
        ).eval()
        parameter = model.model.layers[0].mlp.experts.gate_up_proj
        report["distributed_config"] = config.to_dict()
        report["ep_plan"] = model.ep_plan
        report["configuration_note"] = (
            "Explicit replicate TP rules avoid the installed HF loader's empty-plan guard; "
            "rules come from a meta-only model skeleton and do not require reference weights. "
            "The public EP plan still shards only experts. No Transformers source patch."
        )
        attention = model.model.layers[0].self_attn.q_proj.weight
        if hasattr(attention, "to_local"):
            attention = attention.to_local()
        expected_attention_shape = (
            model.config.num_attention_heads * model.config.head_dim,
            model.config.hidden_size,
        )
        if tuple(attention.shape) != expected_attention_shape:
            raise RuntimeError("attention query projection was unexpectedly sharded")
        report["local_attention_weight_shape"] = list(attention.shape)
        report["local_expert_weight_shape"] = list(parameter.to_local().shape)
        if parameter.to_local().shape[0] * world != model.config.num_experts:
            raise RuntimeError(
                "public HF loader did not shard the expert dimension as expected"
            )
        report["expert_sharding_verified"] = True
        local_parameter_bytes = sum(
            (
                parameter.to_local() if hasattr(parameter, "to_local") else parameter
            ).numel()
            * parameter.element_size()
            for parameter in model.parameters()
        )
        full_parameter_bytes = [
            sum(
                parameter.numel() * parameter.element_size()
                for parameter in reference.parameters()
            )
            if rank == 0
            else None
        ]
        dist.broadcast_object_list(full_parameter_bytes, src=0, device=device)
        local_sizes = [None] * world
        dist.all_gather_object(local_sizes, local_parameter_bytes)
        report["parameter_storage"] = {
            "full_reference_bytes": full_parameter_bytes[0],
            "local_model_parameter_bytes_by_rank": local_sizes,
            "scope": (
                "Logical local parameter tensor bytes, including replicated attention/router; "
                "excludes buffers, activations, KV cache, communication and graph workspaces. "
                "Rank zero retains a separate full reference; this is not peak process memory."
            ),
        }
        calls = [0] * len(model.model.layers)

        def count(index):
            def callback(module, inputs, output):
                calls[index] += 1

            return callback

        handles = [
            layer.mlp.experts.register_forward_hook(count(index))
            for index, layer in enumerate(model.model.layers)
        ]
        for name, text in PROMPTS.items():
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            natural = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            for length in args.prefill_lengths:
                ids = (
                    natural
                    if not length
                    else natural.repeat(
                        1, (length + natural.numel() - 1) // natural.numel()
                    )[:, :length]
                )
                expected = torch.empty(
                    args.decode_steps,
                    model.config.vocab_size,
                    dtype=torch.float32,
                    device=device,
                )
                generated = torch.empty(
                    args.decode_steps, dtype=torch.long, device=device
                )
                if rank == 0:
                    select_reference(False)
                    cache, current = None, ids
                    for step in range(args.decode_steps):
                        output = reference(
                            current,
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        cache = output.past_key_values
                        expected[step] = output.logits[0, -1]
                        generated[step] = output.logits[0, -1].argmax()
                        current = generated[step].reshape(1, 1)
                    del output, cache
                dist.broadcast(expected, 0)
                dist.broadcast(generated, 0)
                if args.graph_reference:
                    graph_check = [None]
                    if rank == 0:
                        select_reference(True)
                        cache, current, errors = None, ids, []
                        for step in range(args.decode_steps):
                            output = reference(
                                current,
                                past_key_values=cache,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            cache = output.past_key_values
                            error = (
                                (output.logits[0, -1].float() - expected[step])
                                .abs()
                                .max()
                                .item()
                            )
                            errors.append(error)
                            current = generated[step].reshape(1, 1)
                        del output, cache
                        select_reference(False)
                        graph_check[0] = {
                            "prompt": name,
                            "input_tokens": ids.numel(),
                            "steps": len(errors),
                            "maximum_absolute_error": max(errors),
                            "passed": all(error == 0 for error in errors),
                        }
                    dist.broadcast_object_list(graph_check, src=0, device=device)
                    report["reference_graph_checks"].append(graph_check[0])
                    if not graph_check[0]["passed"]:
                        raise RuntimeError(
                            "graphed full reference differs from plain eager"
                        )
                before = calls.copy()
                rows, cache, current = [], None, ids
                for step in range(args.decode_steps):
                    output = model(
                        current, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                    cache = output.past_key_values
                    metrics = summarize(
                        output.logits[0, -1], expected[step], args.atol, args.rtol
                    )
                    metrics["step"] = step
                    rows.append(metrics)
                    current = generated[step].reshape(1, 1)
                del output, cache
                aggregate_rank_metrics(rows, device)
                executed = [after - old for after, old in zip(calls, before)]
                passed = all(
                    row["logits_passed"] and row["greedy_agreement"] for row in rows
                ) and all(value == args.decode_steps for value in executed)
                all_rank_pass = torch.tensor(int(passed), device=device)
                dist.all_reduce(all_rank_pass, op=dist.ReduceOp.MIN)
                case = {
                    "prompt": name,
                    "text": text,
                    "input_tokens": ids.numel(),
                    "steps": rows,
                    "passed": bool(all_rank_pass),
                    "all_ranks_checked": True,
                    "expert_forward_calls": executed,
                    "reference_text": tokenizer.decode(generated.tolist()),
                    "candidate_tokens_on_reference_history": tokenizer.decode(
                        [row["candidate_token"] for row in rows]
                    ),
                }
                report["results"].append(case)
                save()
                if rank == 0:
                    print(
                        "HF_PRETRAINED",
                        name,
                        ids.numel(),
                        case["passed"],
                        max(row["max_abs_error"] for row in rows),
                        flush=True,
                    )
                if not case["passed"] or not args.benchmark_rounds:
                    continue

                def forward_times(variant, ids=ids, generated=generated):
                    is_reference = variant != "hf_ep"
                    select_reference(variant == "full_expert_graph")
                    dist.barrier()
                    torch.cuda.synchronize()
                    values = [0.0] * args.decode_steps
                    if not is_reference or rank == 0:
                        module = reference if is_reference else model
                        cache, current = None, ids
                        for step in range(args.decode_steps):
                            started = time.perf_counter()
                            output = module(
                                current,
                                past_key_values=cache,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            cache = output.past_key_values
                            torch.cuda.synchronize()
                            values[step] = (time.perf_counter() - started) * 1000
                            current = generated[step].reshape(1, 1)
                        del output, cache
                    durations = torch.tensor(values, device=device, dtype=torch.float64)
                    dist.all_reduce(durations, op=dist.ReduceOp.MAX)
                    return durations.cpu().tolist()

                samples = {"full_eager_one_gpu": [], "hf_ep": []}
                if args.graph_reference:
                    samples["full_expert_graph"] = []
                for variant in samples:
                    forward_times(variant)
                for round_id in range(args.benchmark_rounds):
                    order = (
                        list(samples) if round_id % 2 == 0 else list(reversed(samples))
                    )
                    for variant in order:
                        for _ in range(args.benchmark_iterations):
                            samples[variant].append(forward_times(variant))
                report["benchmarks"].append(
                    {
                        "prompt": name,
                        "input_tokens": ids.numel(),
                        "samples_by_step_ms": samples,
                        "timing": "per-forward synchronized wall time, slowest rank; fresh caches and identical history; excludes initial loading and sampling",
                        "summaries": {
                            variant: {
                                "prefill_median_ms": statistics.median(
                                    row[0] for row in values
                                ),
                                "decode_step_median_ms": statistics.median(
                                    value for row in values for value in row[1:]
                                )
                                if args.decode_steps > 1
                                else None,
                                "total_forward_median_ms": statistics.median(
                                    sum(row) for row in values
                                ),
                            }
                            for variant, values in samples.items()
                        },
                        "baseline_gpus": 1,
                        "candidate_gpus": world,
                    }
                )
                save()
        for handle in handles:
            handle.remove()
        if args.implementation in (
            "hybrid_ordered",
            "hybrid_return",
            "hybrid_return_graph",
        ):
            from moe_kernel_lab.hf_ep_backend import hybrid_execution_counts

            counts = [None] * world
            dist.all_gather_object(counts, hybrid_execution_counts())
            report["hybrid_execution_counts_by_rank"] = counts
            expected_instances = len(model.model.layers)
            prefill_path = (
                "return_only"
                if args.implementation in ("hybrid_return", "hybrid_return_graph")
                else "all_to_all"
            )
            if any(row["instances"] != expected_instances for row in counts):
                raise RuntimeError("hybrid backend did not cover every expert layer")
            # Runs with both large prefills and cached decoding must exercise
            # both branches on every rank. Natural-only probes need not.
            if (
                max(args.prefill_lengths) > 128
                and args.decode_steps > 1
                and any(
                    not row["ordered_slots"] or not row[prefill_path] for row in counts
                )
            ):
                raise RuntimeError("hybrid validation did not exercise both paths")
            if args.implementation == "hybrid_return_graph" and args.decode_steps > 1:
                minimum_replays = (
                    len(PROMPTS) * len(args.prefill_lengths) * (args.decode_steps - 1)
                )
                if any(
                    len(row["graph_statistics"]) != expected_instances
                    or any(
                        graph["captures"] != 1 or graph["replays"] < minimum_replays
                        for graph in row["graph_statistics"]
                    )
                    for row in counts
                ):
                    raise RuntimeError(
                        "HF graph validation did not replay every expert layer"
                    )
                report["graph_execution_passed"] = True
                report["graph_scope"] = (
                    "single-token expert replay only; input copies and output clones timed; "
                    "HF retains expert weights, with stable local storage checked every call; "
                    + (
                        "both plain and expert-graphed full references are checked and timed"
                        if args.graph_reference
                        else "reference remains ungraphed eager"
                    )
                )
        if args.graph_reference:
            statistics_by_layer = [
                [graph.statistics() for graph in reference_graphs]
                if rank == 0
                else None
            ]
            dist.broadcast_object_list(statistics_by_layer, src=0, device=device)
            report["reference_graph_statistics"] = statistics_by_layer[0]
            minimum = len(PROMPTS) * len(args.prefill_lengths) * (args.decode_steps - 1)
            if len(statistics_by_layer[0]) != len(model.model.layers) or any(
                row["captures"] != 1 or row["replays"] < minimum
                for row in statistics_by_layer[0]
            ):
                raise RuntimeError("reference graph did not replay every expert layer")
            report["reference_graph_execution_passed"] = True
        report["passed"] = all(row["passed"] for row in report["results"])
        save()
        if not report["passed"]:
            raise RuntimeError(
                "public HF pretrained EP failed strict full-model checks; see report"
            )
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    finally:
        for graph in reference_graphs:
            graph.close()
        if args.implementation == "hybrid_return_graph":
            from moe_kernel_lab.hf_ep_backend import close_hf_graphs

            close_hf_graphs()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
