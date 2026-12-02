"""Fixed-shape, uncached Qwen EP export and native-engine reload helpers."""

import json

import torch
import torch.distributed as dist
import torch.nn.functional as F


def fixed_all_to_all_experts(
    hidden, ids, weights, gate_up, down, activation, *, world_size, rank, group_name
):
    """Dropless, equal-size dispatch/return for replicated Qwen token batches.

    Reuse the indexed dispatch/combine from the standalone MoE block. Each
    rank owns a token slice and contiguous expert weights. Capacity is one
    slot per local token per expert, so even fully skewed top-k routing fits.
    Padding keeps collective sizes fixed; it is removed after all-gather.
    This requires distinct, valid top-k expert IDs, as produced by Qwen's router.
    It performs packed GEMMs on padded rows; it is not compact sparse compute.
    """
    from .routing import combine_tokens, dispatch_tokens

    tokens, hidden_size = hidden.shape
    top_k = ids.shape[1]
    local_experts = gate_up.shape[0]
    num_experts = local_experts * world_size
    local_tokens = (tokens + world_size - 1) // world_size
    padding = local_tokens * world_size - tokens
    if padding:
        hidden = F.pad(hidden, (0, 0, 0, padding))
        # Padding must also have distinct top-k IDs. Repeating ID zero would
        # consume multiple capacity slots for one token and could overflow.
        pad_ids = torch.arange(top_k, device=ids.device, dtype=ids.dtype)
        ids = torch.cat((ids, pad_ids.expand(padding, -1)))
        weights = F.pad(weights, (0, 0, 0, padding))
    start, stop = rank * local_tokens, (rank + 1) * local_tokens
    packed, indices = dispatch_tokens(
        hidden[start:stop], ids[start:stop], num_experts, local_tokens
    )

    def exchange(value):
        # Dimension zero names destination ranks; every rank sends equal chunks.
        result = torch.ops._c10d_functional.all_to_all_single.default(
            value.contiguous(), [1] * world_size, [1] * world_size, group_name
        )
        return torch.ops._c10d_functional.wait_tensor.default(result)

    received = exchange(
        packed.reshape(world_size, local_experts * local_tokens, hidden_size)
    )
    received = (
        received.reshape(world_size, local_experts, local_tokens, hidden_size)
        .permute(1, 0, 2, 3)
        .reshape(local_experts, world_size * local_tokens, hidden_size)
    )
    gate, up = torch.bmm(received, gate_up.transpose(1, 2)).chunk(2, dim=-1)
    expert_output = torch.bmm(activation(gate) * up, down.transpose(1, 2))
    returned = exchange(
        expert_output.reshape(local_experts, world_size, local_tokens, hidden_size)
        .permute(1, 0, 2, 3)
        .reshape(world_size, local_experts * local_tokens, hidden_size)
    ).reshape(num_experts, local_tokens, hidden_size)
    output = combine_tokens(returned, indices, weights[start:stop])
    gathered = torch.ops._c10d_functional.all_gather_into_tensor.default(
        output.contiguous(), world_size, group_name
    )
    return torch.ops._c10d_functional.wait_tensor.default(gathered)[:tokens]


class ManualExportExperts(torch.nn.Module):
    """Slice HF expert weights and run the selected exportable EP communication."""

    def __init__(self, experts, *, communication="all_to_all"):
        super().__init__()
        if communication not in ("all_to_all", "all_reduce"):
            raise ValueError(f"unsupported expert communication: {communication}")
        self.communication = communication
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        count = experts.gate_up_proj.shape[0]
        if count % self.world_size:
            raise ValueError("expert count must be divisible by world size")
        self.local_count = count // self.world_size
        self.start = self.rank * self.local_count
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(experts, name)
            shard = weight[self.start : self.start + self.local_count].detach().clone()
            setattr(experts, name, torch.nn.Parameter(shard, requires_grad=False))
        experts.num_experts = self.local_count
        experts._is_expert_parallel = True
        self.experts = experts
        self.group_name = dist.group.WORLD.group_name

    @property
    def gate_up(self):
        return self.experts.gate_up_proj

    def forward(self, hidden, ids, weights):
        if self.communication == "all_reduce":
            tokens, top_k = ids.shape
            local_ids = ids - self.start
            owned = (local_ids >= 0) & (local_ids < self.local_count)
            local_ids = torch.where(owned, local_ids, self.local_count)
            slots = self.experts(
                hidden.repeat_interleave(top_k, dim=0),
                local_ids.reshape(-1, 1),
                weights.masked_fill(~owned, 0).reshape(-1, 1),
            ).reshape(tokens, top_k, hidden.shape[-1])
            slots = torch.ops._c10d_functional.all_reduce.default(
                slots.contiguous(), "sum", self.group_name
            )
            return torch.ops._c10d_functional.wait_tensor.default(slots).sum(1)
        return fixed_all_to_all_experts(
            hidden,
            ids,
            weights,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            self.experts.act_fn,
            world_size=self.world_size,
            rank=self.rank,
            group_name=self.group_name,
        )


class LastTokenLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids, use_cache=False, logits_to_keep=1).logits


def on_all_ranks(stage, operation):
    """Propagate local preparation failures before entering engine collectives."""
    result, error = None, None
    try:
        result = operation()
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"{stage} failed: " + "\n".join(e for e in errors if e))
    return result


def compare_logits(actual, expected, *, atol, rtol):
    error = (actual.float() - expected.float()).abs().max()
    passed = (
        torch.isclose(actual.float(), expected.float(), atol=atol, rtol=rtol)
        .all()
        .int()
    )
    greedy = (actual.argmax(-1) == expected.argmax(-1)).all().int()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    dist.all_reduce(greedy, op=dist.ReduceOp.MIN)
    return {
        "maximum_absolute_error": error.item(),
        "logits_passed": bool(passed),
        "greedy_matches": bool(greedy),
    }


def check_native(module, fixtures, *, atol, rtol):
    from torch_tensorrt.distributed import distributed_context

    checks = []
    with distributed_context(dist.group.WORLD, module):
        for ids, expected in fixtures:
            checks.append(compare_logits(module(ids), expected, atol=atol, rtol=rtol))
    if not all(row["logits_passed"] and row["greedy_matches"] for row in checks):
        raise RuntimeError(f"native engine differs from full eager reference: {checks}")
    return checks


def export_native(model, fixtures, directory, metadata):
    """Require one complete TRT engine per rank, then save and reload it."""
    import torch_tensorrt
    from torch_tensorrt.distributed import distributed_context

    from .harness import disable_profiling

    on_all_ranks(
        "create export directory",
        lambda: (
            directory.mkdir(parents=True, exist_ok=False)
            if dist.get_rank() == 0
            else None
        ),
    )
    wrapper = LastTokenLogits(model).eval()
    exported = on_all_ranks(
        "torch.export",
        lambda: torch.export.export(wrapper, (fixtures[0][0],), strict=False),
    )

    collective_counts = {
        name: sum(
            str(node.target) == f"_c10d_functional.{name}.default"
            for node in exported.graph.nodes
        )
        for name in ("all_to_all_single", "all_gather_into_tensor", "all_reduce")
    }

    def compile_engine():
        if metadata["communication"] == "all_to_all":
            expected = {
                "all_to_all_single": 2 * metadata["expert_layers"],
                "all_gather_into_tensor": metadata["expert_layers"],
                "all_reduce": 0,
            }
        elif metadata["communication"] == "all_reduce":
            expected = {
                "all_to_all_single": 0,
                "all_gather_into_tensor": 0,
                "all_reduce": metadata["expert_layers"],
            }
        else:
            raise ValueError(
                f"unsupported export communication: {metadata['communication']}"
            )
        if collective_counts != expected:
            raise RuntimeError(
                f"collectives do not match the selected communication: "
                f"{expected}, found {collective_counts}"
            )
        # Keep the pre-TRT graph beside the engine so its collectives are reviewable.
        (directory / f"rank{dist.get_rank()}-exported-code.py").write_text(
            exported.graph_module.code
        )
        (directory / f"rank{dist.get_rank()}-collectives.json").write_text(
            json.dumps(collective_counts, indent=2) + "\n"
        )
        with distributed_context(dist.group.WORLD):
            compiled = torch_tensorrt.dynamo.compile(
                exported,
                inputs=[fixtures[0][0]],
                min_block_size=1,
                require_full_compilation=True,
                use_python_runtime=False,
                use_distributed_mode_trace=True,
                enabled_precisions={getattr(torch, metadata["dtype"])},
                disable_tf32=True,
                timing_cache_path=str(directory / f"timing-rank{dist.get_rank()}.bin"),
            )
        engines = [
            child
            for child in compiled.modules()
            if type(child).__name__ == "TorchTensorRTModule"
        ]
        if len(engines) != 1:
            raise RuntimeError(f"expected one native engine, found {len(engines)}")
        disable_profiling(compiled)
        return compiled

    compiled = on_all_ranks("TensorRT compilation", compile_engine)
    checks = check_native(
        compiled, fixtures, atol=metadata["atol"], rtol=metadata["rtol"]
    )
    rank = dist.get_rank()
    artifact = directory / f"rank{rank}.pt2"

    def save():
        torch_tensorrt.save(
            compiled, str(artifact), output_format="exported_program", retrace=False
        )
        torch.save(
            [(ids.cpu(), expected.cpu()) for ids, expected in fixtures],
            directory / f"fixtures-rank{rank}.pt",
        )

    on_all_ranks("save native engine", save)
    # Publish the manifest only after every rank has saved successfully.
    on_all_ranks(
        "save manifest",
        lambda: (
            (directory / "manifest.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
            if rank == 0
            else None
        ),
    )
    loaded = reload_native(directory, fixtures[0][0].device)
    return {
        "live_checks": checks,
        "same_process_reload": loaded,
        "engines_per_rank": 1,
        "graph_collectives_per_rank": collective_counts,
        "directory": str(directory),
    }


def reload_native(directory, device):
    import torch_tensorrt  # noqa: F401 - register serialized engine types

    from .harness import disable_profiling

    def load():
        metadata = json.loads((directory / "manifest.json").read_text())
        if metadata["world_size"] != dist.get_world_size():
            raise ValueError(
                f"saved world_size={metadata['world_size']} differs from launch={dist.get_world_size()}"
            )
        if metadata.get("schema") != 1 or metadata.get("parent") != "WORLD":
            raise ValueError("unsupported saved-engine manifest")
        rank = dist.get_rank()
        exported = torch.export.load(directory / f"rank{rank}.pt2")
        calls = sum(
            "tensorrt.execute_engine" in str(node.target)
            for node in exported.graph.nodes
        )
        if calls != 1:
            raise RuntimeError(f"expected one saved engine call, found {calls}")
        module = exported.module()
        disable_profiling(module)
        fixtures = torch.load(
            directory / f"fixtures-rank{rank}.pt",
            map_location=device,
            weights_only=True,
        )
        return metadata, module, fixtures

    metadata, module, fixtures = on_all_ranks("load native engine", load)
    checks = check_native(
        module, fixtures, atol=metadata["atol"], rtol=metadata["rtol"]
    )
    return {"passed": True, "checks": checks, "metadata": metadata}
