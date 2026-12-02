#!/usr/bin/env python3
"""Check fixed EP dispatch against a per-token reference, including empty ranks.

Run with torchrun on two or eight GPUs. These cases deliberately route every
token to the last rank as well as spread assignments across expert owners.
They also exercise fewer tokens than ranks and uneven token partitions.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from moe_kernel_lab.sharding_export import ManualExportExperts, on_all_ranks


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=180))
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        experts_count, hidden_size, intermediate = world * 2, 32, 24
        torch.manual_seed(719)
        gate_up = (
            torch.randn(experts_count, intermediate * 2, hidden_size, device=device)
            * 0.1
        )
        down = (
            torch.randn(experts_count, hidden_size, intermediate, device=device) * 0.1
        )
        dist.broadcast(gate_up, src=0)
        dist.broadcast(down, src=0)
        experts = torch.nn.Module()
        experts.gate_up_proj = torch.nn.Parameter(gate_up)
        experts.down_proj = torch.nn.Parameter(down)
        experts.act_fn = torch.nn.SiLU()
        adapter = ManualExportExperts(experts, communication="all_to_all").eval()
        checks = []
        for tokens in sorted({1, world - 1, 2 * world + 1}):
            for routing in ("spread", "last_rank_only"):
                hidden = torch.randn(tokens, hidden_size, device=device)
                dist.broadcast(hidden, src=0)
                if routing == "spread":
                    ids = (
                        torch.arange(tokens * 2, device=device).reshape(tokens, 2)
                        % experts_count
                    )
                else:
                    ids = torch.tensor(
                        [experts_count - 2, experts_count - 1], device=device
                    ).expand(tokens, 2)
                weights = torch.tensor([0.3, 0.7], device=device).expand(tokens, 2)
                # Independent dense reference: one token/expert MLP at a time.
                expected = torch.zeros_like(hidden)
                for token, selected in enumerate(ids.tolist()):
                    for slot, expert in enumerate(selected):
                        gate, up = F.linear(hidden[token], gate_up[expert]).chunk(2)
                        expected[token] += (
                            F.linear(F.silu(gate) * up, down[expert])
                            * weights[token, slot]
                        )
                eager = adapter(hidden, ids, weights)

                def capture(inputs=(hidden, ids, weights)):
                    exported = torch.export.export(adapter, inputs, strict=False)
                    counts = {
                        name: sum(
                            str(node.target) == f"_c10d_functional.{name}.default"
                            for node in exported.graph.nodes
                        )
                        for name in (
                            "all_to_all_single",
                            "all_gather_into_tensor",
                            "all_reduce",
                        )
                    }
                    if counts != {
                        "all_to_all_single": 2,
                        "all_gather_into_tensor": 1,
                        "all_reduce": 0,
                    }:
                        raise AssertionError(counts)
                    return exported.module()

                exported = on_all_ranks("capture routing edge case", capture)
                captured = exported(hidden, ids, weights)
                error = torch.stack(
                    [(value - expected).abs().max() for value in (eager, captured)]
                )
                passed = torch.stack(
                    [
                        torch.isclose(value, expected, atol=1e-5, rtol=1e-4).all()
                        for value in (eager, captured)
                    ]
                ).int()
                dist.all_reduce(error, op=dist.ReduceOp.MAX)
                dist.all_reduce(passed, op=dist.ReduceOp.MIN)
                checks.append(
                    {
                        "tokens": tokens,
                        "routing": routing,
                        "eager_max_abs": error[0].item(),
                        "captured_max_abs": error[1].item(),
                        "passed": bool(passed.all()),
                    }
                )
        report = {
            "world_size": world,
            "checks": checks,
            "passed": all(row["passed"] for row in checks),
        }
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            raise AssertionError(
                "fixed all-to-all does not match the per-token reference"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
