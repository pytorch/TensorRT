#!/usr/bin/env python3
"""Load, shard, validate, and optionally export Qwen3 MoE from one entry point.

Launch with torchrun. Every rank receives the same token IDs; attention stays
replicated. Select all-to-all (default) or all-reduce with --communication.
--export-dir saves one TRT engine per GPU; --load-dir checks those engines
without loading HF weights again. Export uses fixed-buffer all-to-all or
ordered-slot all-reduce; these are registered adapters, not HF's default backend.
The manual path initially loads the full model on every GPU. Validation retains
an additional unsharded model on rank zero, so this is not a peak-memory test.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from transformers import AutoConfig, AutoModelForCausalLM


def load_with_hf(config, model_args, *, exporting=False, communication="all_to_all"):
    """HF shards weights; select built-in or exportable EP communication."""
    from transformers.distributed import DistributedConfig

    from moe_kernel_lab.hf_ep_backend import (
        register_fixed_all_to_all_ep,
        register_ordered_ep,
        replicated_tp_plan_from_config,
    )

    if communication == "all_reduce":
        implementation = register_ordered_ep()
    elif communication == "all_to_all":
        implementation = register_fixed_all_to_all_ep() if exporting else "all_to_all"
    else:
        raise ValueError(f"unsupported expert communication: {communication}")
    distributed_config = DistributedConfig(
        tp_size=dist.get_world_size(),
        tp_plan=replicated_tp_plan_from_config(config),
        ep_size=dist.get_world_size(),
        ep_implementation=implementation,
    )
    return AutoModelForCausalLM.from_pretrained(
        **model_args, distributed_config=distributed_config
    ).eval()


def load_with_manual(
    model_args, device, *, exporting=False, communication="all_to_all"
):
    """Load normally, then replace each expert module with our weight slices."""
    from moe_kernel_lab.hf_ep import EPExperts
    from moe_kernel_lab.sharding_export import ManualExportExperts

    if communication not in ("all_to_all", "all_reduce"):
        raise ValueError(f"unsupported expert communication: {communication}")

    model = AutoModelForCausalLM.from_pretrained(**model_args, device_map={"": device})
    for layer in model.model.layers:
        if hasattr(layer.mlp, "experts"):
            if exporting or communication == "all_reduce":
                layer.mlp.experts = ManualExportExperts(
                    layer.mlp.experts, communication=communication
                )
                continue
            adapter = EPExperts(layer.mlp.experts, group=dist.group.WORLD)
            adapter.compact.expert_backend = (
                "grouped_mm" if model_args["dtype"] == torch.bfloat16 else "loop"
            )
            layer.mlp.experts = adapter
    return model.eval()


def describe_shard(model, sharding):
    """Verify every expert shard and that attention projections remain full."""
    config = model.config
    local_count = config.num_experts // dist.get_world_size()
    expert_layers = 0
    for layer in model.model.layers:
        weight = layer.self_attn.q_proj.weight
        weight = weight.to_local() if hasattr(weight, "to_local") else weight
        expected = (config.num_attention_heads * config.head_dim, config.hidden_size)
        if tuple(weight.shape) != expected:
            raise RuntimeError("attention query weights were unexpectedly sharded")
        if hasattr(layer.mlp, "experts"):
            experts = layer.mlp.experts
            weight = (
                experts.gate_up_proj.to_local() if sharding == "hf" else experts.gate_up
            )
            if weight.shape[0] != local_count:
                raise RuntimeError("expert weight count does not match the EP shard")
            expert_layers += 1
    if not expert_layers:
        raise RuntimeError("no expert layers found")
    start = dist.get_rank() * local_count
    return {
        "rank": dist.get_rank(),
        "expert_layers": expert_layers,
        "experts_per_layer": local_count,
        "expert_id_range_inclusive": [start, start + local_count - 1],
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--revision", help="Checkpoint revision; shared by both paths")
    parser.add_argument("--sharding", choices=("hf", "manual"), default="hf")
    parser.add_argument(
        "--communication",
        choices=("all_to_all", "all_reduce"),
        default="all_to_all",
        help="Expert communication for either sharding choice; export retains the selected collective",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        help="Defaults to BF16 for eager validation and FP32 for native export",
    )
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, help="Write a JSON validation report")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--export-dir",
        type=Path,
        help="Compile and save fixed-shape TRT engines with the selected communication; must be a new directory",
    )
    stages.add_argument(
        "--load-dir",
        type=Path,
        help="Reload saved engines and validate their fixtures; model and sharding settings come from the manifest",
    )
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("tokens must be positive")
    args.dtype = args.dtype or ("float32" if args.export_dir else "bfloat16")
    # Native BF16 exceeded the unchanged accuracy tolerance on the tiny model.
    # Keep the working FP32 export path explicit instead of loosening the check.
    if args.export_dir and args.dtype != "float32":
        parser.error(
            "native export currently requires --dtype float32; BF16 native logits "
            "failed accuracy validation. BF16 eager sharding remains available."
        )
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=600))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        from moe_kernel_lab.sharding_export import (
            compare_logits,
            export_native,
            reload_native,
        )

        if args.load_dir:
            report = reload_native(args.load_dir, device)
            write_report(report, args.output)
            return
        if world < 2:
            raise ValueError("launch with torchrun --nproc-per-node=2 or more for EP")
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        if config.model_type != "qwen3_moe" or config.num_experts % world:
            raise ValueError(
                "use a Qwen3 MoE checkpoint with experts divisible by world size"
            )
        dtype = getattr(torch, args.dtype)
        torch.backends.cuda.matmul.allow_tf32 = False
        model_args = {
            "pretrained_model_name_or_path": args.model,
            "revision": args.revision,
            "dtype": dtype,
            "attn_implementation": "eager" if args.export_dir else "sdpa",
            "experts_implementation": "grouped_mm"
            if dtype == torch.bfloat16 and not args.export_dir
            else "batched_mm",
        }

        # Shared reference, loaded once on rank zero for either sharding choice.
        reference = (
            AutoModelForCausalLM.from_pretrained(
                **model_args, device_map={"": device}
            ).eval()
            if rank == 0
            else None
        )
        dist.barrier()

        backend = (
            "ordered_slots"
            if args.communication == "all_reduce"
            else (
                "fixed_all_to_all"
                if args.export_dir
                else ("hf_all_to_all" if args.sharding == "hf" else "manual_compact")
            )
        )
        # Sharding and communication choices rejoin at the same validation below.
        if rank == 0 and args.export_dir:
            print(
                f"Export mode: {backend}; WORLD parent, fixed shape, FP32, use_cache=False.",
                flush=True,
            )
        if args.sharding == "hf":
            model = load_with_hf(
                config,
                model_args,
                exporting=bool(args.export_dir),
                communication=args.communication,
            )
        else:
            model = load_with_manual(
                model_args,
                device,
                exporting=bool(args.export_dir),
                communication=args.communication,
            )

        shards = [None] * world
        dist.all_gather_object(shards, describe_shard(model, args.sharding))
        atol, rtol = (0.02, 0.02) if dtype == torch.bfloat16 else (1e-5, 1e-4)
        checks = []
        fixtures = []
        for offset in (0, 1):
            # Deterministic original/changed inputs, identical on every rank.
            ids = (
                torch.arange(args.tokens, device=device).reshape(1, -1) + offset
            ) % config.vocab_size
            expected = torch.empty(
                (1, 1, config.vocab_size), device=device, dtype=torch.float32
            )
            if rank == 0:
                expected.copy_(reference(ids, use_cache=False, logits_to_keep=1).logits)
            dist.broadcast(expected, src=0)
            actual = model(ids, use_cache=False, logits_to_keep=1).logits
            fixtures.append((ids, expected))
            checks.append(
                {
                    "input_offset": offset,
                    **compare_logits(actual, expected, atol=atol, rtol=rtol),
                }
            )
        report = {
            "model": args.model,
            "revision": args.revision,
            "sharding": args.sharding,
            "world_size": world,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": args.dtype,
            "tokens": args.tokens,
            "communication": args.communication,
            "backend": backend,
            "shards": shards,
            "atol": atol,
            "rtol": rtol,
            "checks": checks,
            "passed": all(
                row["logits_passed"] and row["greedy_matches"] for row in checks
            ),
            "scope": "Last-token logits on two shared synthetic inputs; all-rank checks, fixed shape, use_cache=False. No generation or performance measurement.",
        }
        if not report["passed"]:
            write_report(report, args.output)
            raise RuntimeError(
                "sharded outputs differ from the full reference; see report"
            )
        del reference
        torch.cuda.empty_cache()
        if args.export_dir:
            metadata = {
                "schema": 1,
                "parent": "WORLD",
                "world_size": world,
                "model": args.model,
                "revision": args.revision,
                "sharding": args.sharding,
                "communication": args.communication,
                "backend": backend,
                "dtype": args.dtype,
                "tokens": args.tokens,
                "expert_layers": shards[0]["expert_layers"],
                "atol": atol,
                "rtol": rtol,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "scope": report["scope"],
            }
            try:
                report["export"] = export_native(
                    model, fixtures, args.export_dir, metadata
                )
            except Exception as error:
                report["passed"] = False
                report["export"] = {"error": f"{type(error).__name__}: {error}"}
                write_report(report, args.output)
                raise
        write_report(report, args.output)
    finally:
        dist.destroy_process_group()


def write_report(report, path):
    if dist.get_rank() == 0:
        text = json.dumps(report, indent=2) + "\n"
        print(text, flush=True)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


if __name__ == "__main__":
    main()
