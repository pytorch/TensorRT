"""Inference-only EP through HF's public backend registration interface.

HF owns loading, sharding, and expert weights. Ordered/return backends call HF's
expert arithmetic; the fixed all-to-all export backend uses packed GEMMs on
those same local weights. These adapters require shared token batches. Ordered
slots and padded dispatch can be communication-heavy on large prefills. None
of these backends implements a persistent scheduling megakernel.
"""

import weakref

import torch
import torch.distributed as dist
from transformers.distributed.expert_parallel import (
    AllToAllEP,
    EPImplementation,
    EPImplementationInterface,
)

_HYBRID_INSTANCES = weakref.WeakSet()


def replicated_tp_plan_from_config(config):
    """Derive explicit HF replicate rules without materializing model weights."""
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(
            config, attn_implementation="eager", experts_implementation="batched_mm"
        )
    if not all(parameter.is_meta for parameter in skeleton.parameters()):
        raise RuntimeError("plan discovery unexpectedly materialized model parameters")
    if not skeleton.tp_plan:
        raise ValueError("model has no default TP plan to turn into replicate rules")
    return dict.fromkeys(skeleton.tp_plan, "replicate")


class OrderedSlotsEP(EPImplementation):
    needs_shared_batch = True

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError("ordered EP requires no_grad or inference_mode")
        tokens, top_k = top_k_index.shape
        local_ids = top_k_index - self.ep_mesh.get_local_rank() * self.num_local_experts
        owned = (local_ids >= 0) & (local_ids < self.num_local_experts)
        local_ids = torch.where(owned, local_ids, self.num_local_experts)
        weights = top_k_weights.masked_fill(~owned, 0)
        # Top-1 rows expose each weighted contribution before HF reduces top-k.
        # HF's expert backend also handles the sentinel local ID for off-rank
        # experts, including ranks with no selected expert for this token batch.
        contributions = self.experts_forward(
            hidden_states.repeat_interleave(top_k, dim=0),
            local_ids.reshape(-1, 1),
            weights.reshape(-1, 1),
        ).reshape(tokens, top_k, hidden_states.shape[-1])
        contributions = contributions.contiguous()
        dist.all_reduce(contributions, group=self.ep_mesh.get_group())
        return contributions.sum(1)


def register_ordered_ep():
    name = "qwen_moe_lab_ordered_slots"
    EPImplementationInterface.register(name, OrderedSlotsEP)
    return name


class FixedAllToAllEP(EPImplementation):
    """HF-owned weight shards with exportable dispatch/return and packed GEMMs."""

    needs_shared_batch = True

    def __init__(self, experts, ep_mesh, tp_mesh):
        super().__init__(experts, ep_mesh, tp_mesh)
        self.experts = experts
        self.world_size = ep_mesh.size()
        self.rank = ep_mesh.get_local_rank()
        group = ep_mesh.get_group()
        if dist.get_process_group_ranks(group) != list(range(dist.get_world_size())):
            raise ValueError(
                "fixed all-to-all export currently requires WORLD membership"
            )
        self.group_name = group.group_name

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError("fixed all-to-all EP requires no_grad or inference_mode")
        from .sharding_export import fixed_all_to_all_experts

        # HF's forward context exposes this rank's local DTensor weight views.
        return fixed_all_to_all_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            self.experts.act_fn,
            world_size=self.world_size,
            rank=self.rank,
            group_name=self.group_name,
        )


def register_fixed_all_to_all_ep():
    name = "qwen_moe_lab_fixed_all_to_all"
    EPImplementationInterface.register(name, FixedAllToAllEP)
    return name


class HybridOrderedEP(EPImplementation):
    """HF all-to-all prefill and ordered slots for small shared token batches.

    The 128-token crossover is an explicit experimental policy, not an
    autotuned optimum. Both branches use HF's own expert computation.
    """

    needs_shared_batch = True
    ordered_token_threshold = 128

    def __init__(self, experts, ep_mesh, tp_mesh):
        super().__init__(experts, ep_mesh, tp_mesh)
        self.ordered = OrderedSlotsEP(experts, ep_mesh, tp_mesh)
        self.all_to_all = AllToAllEP(experts, ep_mesh, tp_mesh)
        self.calls = {"ordered_slots": 0, "all_to_all": 0}
        _HYBRID_INSTANCES.add(self)

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError("hybrid ordered EP requires no_grad or inference_mode")
        small = hidden_states.shape[0] <= self.ordered_token_threshold
        self.calls["ordered_slots" if small else "all_to_all"] += 1
        implementation = self.ordered if small else self.all_to_all
        return implementation(hidden_states, top_k_index, top_k_weights)


def register_hybrid_ordered_ep():
    name = "qwen_moe_lab_hybrid_ordered"
    EPImplementationInterface.register(name, HybridOrderedEP)
    return name


class ReturnOnlyEP(EPImplementation):
    """Compute from shared inputs and send only actual expert outputs.

    HF still owns expert weights and arithmetic. The replicated router IDs
    determine return split sizes with one host readback and no count exchange.
    This is eager variable-size NCCL, not an export-compatible TRT operation.
    """

    needs_shared_batch = True

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError("return-only EP requires no_grad or inference_mode")
        from .replicated_return_ep import pad_inputs

        group = self.ep_mesh.get_group()
        world, rank = dist.get_world_size(group), self.ep_mesh.get_local_rank()
        hidden, ids, weights, tokens, local_tokens = pad_inputs(
            hidden_states, top_k_index, top_k_weights, world
        )
        top_k = ids.shape[1]
        flattened = ids.flatten().long()
        owners = flattened // self.num_local_experts
        token_owners = (
            torch.arange(hidden.shape[0], device=hidden.device).repeat_interleave(top_k)
            // local_tokens
        )
        count_keys = owners * world + token_owners
        counts = torch.zeros(world * world, device=hidden.device, dtype=torch.int64)
        counts.scatter_add_(0, count_keys, torch.ones_like(count_keys))
        counts = counts.reshape(world, world).cpu().tolist()
        sizes = [sum(row) for row in counts]
        begin, size = sum(sizes[:rank]), sizes[rank]
        order = torch.argsort(flattened, stable=True)[begin : begin + size]
        selected = hidden[order // top_k]
        if size:
            local_ids = flattened[order] - rank * self.num_local_experts
            ones = hidden.new_ones((size, 1))
            expert_output = self.experts_forward(
                selected, local_ids.reshape(-1, 1), ones
            )
        else:
            expert_output = torch.empty_like(selected)
        destination_order = torch.argsort(token_owners[order], stable=True)
        send = expert_output[destination_order].contiguous()
        received = hidden.new_empty((local_tokens * top_k, hidden.shape[1]))
        dist.all_to_all_single(
            received,
            send,
            [row[rank] for row in counts],
            counts[rank],
            group=group,
        )
        start, stop = rank * local_tokens, (rank + 1) * local_tokens
        receiver_order = torch.argsort(ids[start:stop].flatten(), stable=True)
        restored = torch.empty_like(received)
        restored[receiver_order] = received
        local_output = (
            (
                restored.reshape(local_tokens, top_k, hidden.shape[1])
                * weights[start:stop, :, None]
            )
            .sum(1)
            .to(hidden.dtype)
        )
        output = torch.empty_like(hidden)
        dist.all_gather_single(output, local_output.contiguous(), group=group)
        return output[:tokens]


class HybridReturnEP(HybridOrderedEP):
    """Ordered small batches with return-only prefill, through HF expert math."""

    def __init__(self, experts, ep_mesh, tp_mesh):
        EPImplementation.__init__(self, experts, ep_mesh, tp_mesh)
        self.ordered = OrderedSlotsEP(experts, ep_mesh, tp_mesh)
        self.return_only = ReturnOnlyEP(experts, ep_mesh, tp_mesh)
        self.calls = {"ordered_slots": 0, "return_only": 0}
        _HYBRID_INSTANCES.add(self)

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError("hybrid return EP requires no_grad or inference_mode")
        small = hidden_states.shape[0] <= self.ordered_token_threshold
        self.calls["ordered_slots" if small else "return_only"] += 1
        implementation = self.ordered if small else self.return_only
        return implementation(hidden_states, top_k_index, top_k_weights)


class HybridReturnGraphEP(HybridReturnEP):
    """Single-token replay while HF retains expert weight ownership.

    HF temporarily exposes local weight views inside its forward context. The
    captured pointers must remain valid on later calls; reject a changed layout
    instead of silently replaying against stale storage. FSDP/offload patterns
    that replace storage are therefore outside this experimental backend.
    """

    def __init__(self, experts, ep_mesh, tp_mesh):
        super().__init__(experts, ep_mesh, tp_mesh)
        from .decode_graph import DecodeGraphExperts

        self.experts = weakref.ref(experts)
        self.decode_graph = DecodeGraphExperts(self.ordered)
        self.weight_signature = None
        self.calls["decode_graph"] = 0

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] != 1:
            return super().__call__(hidden_states, top_k_index, top_k_weights)
        if torch.is_grad_enabled():
            raise RuntimeError("HF decode graphs require no_grad or inference_mode")
        experts = self.experts()
        if experts is None:
            raise RuntimeError("HF expert module no longer exists")
        signature = tuple(
            (
                name,
                value.data_ptr(),
                tuple(value.shape),
                tuple(value.stride()),
                value.dtype,
                value.device,
            )
            for name, value in experts.named_parameters(recurse=False)
        )
        if not signature:
            raise RuntimeError("HF decode graphs require visible local expert weights")
        if self.weight_signature is None:
            self.weight_signature = signature
        elif signature != self.weight_signature:
            raise RuntimeError("HF expert weight storage changed after graph capture")
        self.calls["ordered_slots"] += 1
        self.calls["decode_graph"] += 1
        return self.decode_graph(hidden_states, top_k_index, top_k_weights)


def register_return_ep(*, hybrid=False, graph=False):
    if graph and not hybrid:
        raise ValueError("decode graph mode requires the hybrid backend")
    if graph:
        name, implementation = "qwen_moe_lab_hybrid_return_graph", HybridReturnGraphEP
    elif hybrid:
        name, implementation = "qwen_moe_lab_hybrid_return", HybridReturnEP
    else:
        name, implementation = "qwen_moe_lab_return_only", ReturnOnlyEP
    EPImplementationInterface.register(name, implementation)
    return name


def hybrid_execution_counts():
    return {
        "instances": len(_HYBRID_INSTANCES),
        "ordered_token_threshold": HybridOrderedEP.ordered_token_threshold,
        "ordered_slots": sum(x.calls["ordered_slots"] for x in _HYBRID_INSTANCES),
        "all_to_all": sum(x.calls.get("all_to_all", 0) for x in _HYBRID_INSTANCES),
        "return_only": sum(x.calls.get("return_only", 0) for x in _HYBRID_INSTANCES),
        "decode_graph": sum(x.calls.get("decode_graph", 0) for x in _HYBRID_INSTANCES),
        "graph_statistics": [
            x.decode_graph.statistics()
            for x in _HYBRID_INSTANCES
            if isinstance(x, HybridReturnGraphEP)
        ],
    }


def close_hf_graphs():
    for implementation in _HYBRID_INSTANCES:
        if isinstance(implementation, HybridReturnGraphEP):
            implementation.decode_graph.close()
