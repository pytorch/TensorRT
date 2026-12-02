"""Replicated-input EP with PyTorch grouped GEMMs and FP32 accumulation.

Global expert IDs outside this rank become sentinel rows. Grouped GEMMs skip
those rows. Expert outputs and routing products retain BF16 rounding, matching
HF's grouped expert implementation; the top-k and inter-rank sums use FP32.
"""

from typing import List, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .packed import PackedExperts
from .replicated_ep import ReplicatedInputMoE

_OPERATIONS = {}


def weighted_slots(hidden, ids, weights, gate_up, down, offset):
    local = gate_up.shape[0]
    local_ids = ids.long() - offset
    local_ids = torch.where((local_ids >= 0) & (local_ids < local), local_ids, local)
    sorted_ids, permutation = torch.sort(local_ids.flatten())
    selected = hidden[permutation // ids.shape[1]]
    counts = torch.histc(sorted_ids.int(), bins=local, min=-0.5, max=local - 0.5)
    offsets = counts.cumsum(0, dtype=torch.int32)
    gate, up = F.grouped_mm(selected, gate_up.transpose(-2, -1), offs=offsets).chunk(
        2, -1
    )
    outputs = F.grouped_mm(F.silu(gate) * up, down.transpose(-2, -1), offs=offsets)
    # GEMMs leave sentinel rows uninitialized. Mask before multiplying by zero
    # routing weights so invalid NaNs cannot enter the reduction.
    outputs = outputs.masked_fill((sorted_ids >= local)[:, None], 0)
    weighted = outputs * weights.flatten()[permutation, None]
    restored = torch.empty_like(weighted)
    restored[permutation] = weighted
    return restored.reshape(*ids.shape, hidden.shape[-1])


def grouped_partial(hidden, ids, weights, gate_up, down, offset):
    return weighted_slots(hidden, ids, weights, gate_up, down, offset).float().sum(1)


def register_grouped_experts(offset, *, register_qdp):
    if offset not in _OPERATIONS:
        name = f"qwen_moe_lab::replicated_grouped_o{offset}"

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def operation(
            x: torch.Tensor,
            ids: torch.Tensor,
            scales: torch.Tensor,
            gate_up: torch.Tensor,
            down: torch.Tensor,
        ) -> torch.Tensor:
            return grouped_partial(x, ids, scales, gate_up, down, offset)

        @operation.register_fake
        def fake(x, ids, scales, gate_up, down):
            return torch.empty_like(x, dtype=torch.float32)

        _OPERATIONS[offset] = [operation, False, name]
    operation, has_qdp, name = _OPERATIONS[offset]
    if register_qdp and not has_qdp:
        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(x, ids, scales, gate_up, down, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 2, 3, 4], "BF16", "LINEAR")
            combination.pos([1], "INT32", "LINEAR")
            combination.pos([5], "FP32", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            **dict.fromkeys(("x", "ids", "scales", "gate_up", "down"), trtp.TensorDesc),
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _OPERATIONS[offset][1] = True
    return operation


class ReplicatedGroupedExperts(nn.Module):
    def __init__(self, gate_up, down, *, group=None, register_qdp=False):
        super().__init__()
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("replicated grouped EP currently requires CUDA BF16")
        self.register_buffer("gate_up", gate_up.detach().contiguous())
        self.register_buffer("down", down.detach().contiguous())
        self.group_name = (group if group is not None else dist.group.WORLD).group_name
        self.operation = register_grouped_experts(
            dist.get_rank(group) * gate_up.shape[0], register_qdp=register_qdp
        )

    def forward(self, hidden, ids, weights):
        partial = self.operation(
            hidden, ids.int(), weights.to(hidden.dtype), self.gate_up, self.down
        )
        combined = torch.ops._c10d_functional.all_reduce.default(
            partial, "sum", self.group_name
        )
        return torch.ops._c10d_functional.wait_tensor.default(combined).to(hidden.dtype)


class ReplicatedGroupedMoE(ReplicatedInputMoE):
    def __init__(self, wrapper):
        nn.Module.__init__(self)
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = ReplicatedGroupedExperts(
            packed.gate_up, packed.down, register_qdp=True
        )
