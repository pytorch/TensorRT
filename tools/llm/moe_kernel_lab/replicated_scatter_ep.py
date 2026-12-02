"""Ordered EP slots with native reduce-scatter followed by all-gather.

Inputs and routing are replicated. Every (token, top-k) slot has exactly one
expert owner, so reduce-scatter combines that value with zeros and gives each
rank only its token shard. The subsequent local top-k sum preserves HF order.
This avoids materializing the separate owner dimension of fixed return-only
all-to-all. It still communicates padded top-k slots, not compact assignments.
"""

import torch
import torch.distributed as dist
from torch import nn

from .packed import PackedExperts
from .replicated_ep import ReplicatedInputMoE
from .replicated_ordered_ep import register_ordered_experts, register_ordered_sum
from .replicated_return_ep import pad_inputs


class ReplicatedScatterExperts(nn.Module):
    def __init__(
        self, gate_up, down, *, group=None, register_qdp=False, use_cutile=False
    ):
        super().__init__()
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("replicated scatter EP currently requires CUDA BF16")
        self.register_buffer("gate_up", gate_up.detach().contiguous())
        self.register_buffer("down", down.detach().contiguous())
        self.world = dist.get_world_size(group)
        self.group_name = (group if group is not None else dist.group.WORLD).group_name
        self.operation = register_ordered_experts(
            dist.get_rank(group) * gate_up.shape[0],
            register_qdp=register_qdp,
            use_cutile=use_cutile,
        )
        self.sum_operation = register_ordered_sum() if register_qdp else None

    def forward(self, hidden, ids, weights):
        hidden, ids, weights, tokens, _ = pad_inputs(hidden, ids, weights, self.world)
        slots = self.operation(
            hidden, ids.int(), weights.to(hidden.dtype), self.gate_up, self.down
        )
        local_slots = torch.ops._c10d_functional.reduce_scatter_tensor.default(
            slots, "sum", self.world, self.group_name
        )
        local_slots = torch.ops._c10d_functional.wait_tensor.default(local_slots)
        local_output = (
            self.sum_operation(local_slots)
            if self.sum_operation is not None
            else local_slots.sum(1)
        )
        gathered = torch.ops._c10d_functional.all_gather_into_tensor.default(
            local_output, self.world, self.group_name
        )
        return torch.ops._c10d_functional.wait_tensor.default(gathered)[:tokens]


class ReplicatedScatterMoE(ReplicatedInputMoE):
    def __init__(self, wrapper, *, use_cutile=False):
        nn.Module.__init__(self)
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = ReplicatedScatterExperts(
            packed.gate_up, packed.down, register_qdp=True, use_cutile=use_cutile
        )
