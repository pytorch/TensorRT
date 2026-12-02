"""Return-only EP when hidden states and routing are already replicated.

Expert owners need no input dispatch: they already hold their inputs. The eager
compact path sends only actual expert outputs to token owners. The fixed-shape
native path sends zero-filled top-k slots. Both preserve top-k ordering, then
gather the combined token outputs. Neither applies to sequence-sharded inputs
without first making the inputs available to all expert owners.
"""

from typing import List, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .packed import PackedExperts
from .replicated_ep import ReplicatedInputMoE
from .replicated_ordered_ep import register_ordered_experts

_RETURN_SUM = None


def pad_inputs(hidden, ids, weights, world):
    if (
        hidden.ndim != 2
        or ids.ndim != 2
        or ids.shape != weights.shape
        or ids.shape[0] != hidden.shape[0]
        or hidden.shape[0] < 1
    ):
        raise ValueError("expected positive tokens and aligned hidden/ids/weights")
    tokens = hidden.shape[0]
    local_tokens = (tokens + world - 1) // world
    padding = local_tokens * world - tokens
    if padding:
        hidden = F.pad(hidden, (0, 0, 0, padding))
        dummy = torch.arange(ids.shape[1], device=ids.device, dtype=ids.dtype).expand(
            padding, -1
        )
        ids = torch.cat((ids, dummy))
        weights = F.pad(weights, (0, 0, 0, padding))
    return hidden, ids, weights, tokens, local_tokens


def combine_slots(received):
    # Each (token, top-k) slot has exactly one expert owner; the first sum only
    # removes zeros. The second sum follows HF's original top-k ordering.
    return received.sum(0).sum(1)


def register_return_sum():
    global _RETURN_SUM
    if _RETURN_SUM is None:
        name = "qwen_moe_lab::returned_topk_sum"

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def operation(received: torch.Tensor) -> torch.Tensor:
            return combine_slots(received)

        @operation.register_fake
        def fake(received):
            return received.new_empty((received.shape[1], received.shape[3]))

        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(received, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 1], "BF16", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            "received": trtp.TensorDesc,
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _RETURN_SUM = operation
    return _RETURN_SUM


class ReplicatedReturnExperts(nn.Module):
    """Fixed-shape weighted slots: one native all-to-all and one all-gather."""

    def __init__(
        self, gate_up, down, *, group=None, register_qdp=False, use_cutile=False
    ):
        super().__init__()
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("replicated return EP currently requires CUDA BF16")
        self.register_buffer("gate_up", gate_up.detach().contiguous())
        self.register_buffer("down", down.detach().contiguous())
        self.world = dist.get_world_size(group)
        self.group_name = (group if group is not None else dist.group.WORLD).group_name
        self.operation = register_ordered_experts(
            dist.get_rank(group) * gate_up.shape[0],
            register_qdp=register_qdp,
            use_cutile=use_cutile,
        )
        self.combine = register_return_sum() if register_qdp else combine_slots

    def forward(self, hidden, ids, weights):
        hidden, ids, weights, tokens, local_tokens = pad_inputs(
            hidden, ids, weights, self.world
        )
        slots = self.operation(
            hidden, ids.int(), weights.to(hidden.dtype), self.gate_up, self.down
        )
        send = slots.reshape(self.world, local_tokens, ids.shape[1], hidden.shape[-1])
        splits = [1] * self.world
        received = torch.ops._c10d_functional.all_to_all_single.default(
            send, splits, splits, self.group_name
        )
        received = torch.ops._c10d_functional.wait_tensor.default(received)
        local_output = self.combine(received)
        output = torch.ops._c10d_functional.all_gather_into_tensor.default(
            local_output, self.world, self.group_name
        )
        return torch.ops._c10d_functional.wait_tensor.default(output)[:tokens]


class CompactReturnExperts(nn.Module):
    """Eager variable-size returns; one host readback, no count collective.

    All ranks independently derive the same [expert owner, token owner] counts
    from replicated routing. This avoids both input dispatch and a count exchange.
    It is not an export-compatible variable-size TensorRT collective.
    """

    def __init__(
        self,
        gate_up,
        down,
        *,
        group=None,
        replica_plan=None,
        expert_backend="grouped_mm",
        cutile_min_rows=0,
    ):
        super().__init__()
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("compact return EP currently requires CUDA BF16")
        self.register_buffer("gate_up", gate_up.detach().contiguous())
        self.register_buffer("down", down.detach().contiguous())
        self.group, self.world, self.rank = (
            group,
            dist.get_world_size(group),
            dist.get_rank(group),
        )
        if expert_backend not in ("grouped_mm", "flashinfer", "grouped_cutile"):
            raise ValueError(
                "expert_backend must be grouped_mm, grouped_cutile or flashinfer"
            )
        if cutile_min_rows < 0:
            raise ValueError("cutile_min_rows must be nonnegative")
        self.expert_backend = expert_backend
        self.cutile_min_rows = cutile_min_rows
        self.fused_experts = None
        if expert_backend == "flashinfer":
            from .flashinfer_rows import FlashInferRows

            self.fused_experts = FlashInferRows(gate_up, down)
        self.replica_tables = None
        if replica_plan is not None:
            if (
                replica_plan.world_size != self.world
                or replica_plan.slots_per_rank != gate_up.shape[0]
            ):
                raise ValueError(
                    "replica plan must match the supplied physical weights"
                )
            self.replica_tables = replica_plan.prepare_tables(gate_up.device)

    def forward(self, hidden, ids, weights):
        if self.replica_tables is not None:
            from .replica_hash import assign_replicas

            # The complete token sequence is replicated: position zero is the
            # same on every rank. Do not add the sharded-input rank offset.
            owners, slots = assign_replicas(
                ids.contiguous(), self.replica_tables, rank=0
            )
            ids = owners * self.gate_up.shape[0] + slots
        hidden, ids, weights, tokens, local_tokens = pad_inputs(
            hidden, ids, weights, self.world
        )
        weights = weights.to(hidden.dtype)
        local_experts = self.gate_up.shape[0]
        total_experts = local_experts * self.world
        flattened = ids.flatten().long()
        expert_owners = flattened // local_experts
        token_owners = (
            torch.arange(hidden.shape[0], device=hidden.device).repeat_interleave(
                ids.shape[1]
            )
            // local_tokens
        )
        count_keys = expert_owners * self.world + token_owners
        counts = torch.zeros(
            self.world * self.world, device=hidden.device, dtype=torch.int64
        )
        counts.scatter_add_(0, count_keys, torch.ones_like(count_keys))
        counts = counts.reshape(self.world, self.world).cpu().tolist()
        owner_sizes = [sum(row) for row in counts]
        begin = sum(owner_sizes[: self.rank])
        size = owner_sizes[self.rank]
        order = torch.argsort(flattened, stable=True)[begin : begin + size]
        selected = hidden[order // ids.shape[1]]
        if size and self.fused_experts is not None:
            # Compute actual owned assignments. Weighting and top-k summation
            # stay in the common receiver path, after the BF16 expert outputs.
            expert_output = self.fused_experts(
                selected, flattened[order] - self.rank * local_experts
            )
        elif size:
            # Only grouped GEMMs need per-expert offsets. FlashInfer accepts
            # the row IDs directly and performs its own internal routing.
            expert_counts = torch.zeros(
                total_experts, device=hidden.device, dtype=torch.int64
            )
            expert_counts.scatter_add_(0, flattened, torch.ones_like(flattened))
            offsets = expert_counts[
                self.rank * local_experts : (self.rank + 1) * local_experts
            ].cumsum(0, dtype=torch.int32)
            projected = F.grouped_mm(
                selected, self.gate_up.transpose(-2, -1), offs=offsets
            )
            # Python launch overhead outweighs fusion on small row batches.
            # The caller can set a measured threshold; zero tests every size.
            if self.expert_backend == "grouped_cutile" and size >= self.cutile_min_rows:
                from .silu_mul_cutile import silu_mul_eager

                activated = silu_mul_eager(projected)
            else:
                gate, up = projected.chunk(2, -1)
                activated = F.silu(gate) * up
            expert_output = F.grouped_mm(
                activated, self.down.transpose(-2, -1), offs=offsets
            )
        else:
            expert_output = torch.empty_like(selected)
        destination_order = torch.argsort(token_owners[order], stable=True)
        send = expert_output[destination_order].contiguous()
        send_sizes = counts[self.rank]
        recv_sizes = [row[self.rank] for row in counts]
        received = hidden.new_empty((local_tokens * ids.shape[1], hidden.shape[1]))
        dist.all_to_all_single(received, send, recv_sizes, send_sizes, group=self.group)
        start, stop = self.rank * local_tokens, (self.rank + 1) * local_tokens
        receiver_order = torch.argsort(ids[start:stop].flatten(), stable=True)
        restored = torch.empty_like(received)
        restored[receiver_order] = received
        local_output = (
            restored.reshape(local_tokens, ids.shape[1], hidden.shape[1])
            * weights[start:stop, :, None]
        ).sum(1)
        gathered = torch.empty_like(hidden)
        dist.all_gather_single(gathered, local_output.contiguous(), group=self.group)
        return gathered[:tokens]


class ReplicatedReturnMoE(ReplicatedInputMoE):
    def __init__(self, wrapper, *, use_cutile=False):
        nn.Module.__init__(self)
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = ReplicatedReturnExperts(
            packed.gate_up, packed.down, register_qdp=True, use_cutile=use_cutile
        )


class CompactReturnMoE(ReplicatedInputMoE):
    """Router-inclusive eager baseline; variable returns are not TRT-exportable."""

    def __init__(self, wrapper):
        nn.Module.__init__(self)
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = CompactReturnExperts(packed.gate_up, packed.down)
