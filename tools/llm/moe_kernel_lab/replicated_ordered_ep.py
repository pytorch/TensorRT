"""Replicated-input EP that preserves HF's top-k reduction order.

Each rank produces its owned [token, top-k, hidden] slots and zeros elsewhere.
One BF16 all-reduce fills the slots; their subsequent local sum uses the same
PyTorch operation as HF. This communicates top_k times the output's BF16 size
(four times the FP32 partial-sum variant for top-8), so large prefills usually
favor compact dispatch. Inputs/routing must already be replicated on all ranks.
"""

from typing import List, Tuple

import torch
import torch.distributed as dist
from torch import nn

from .packed import PackedExperts
from .replicated_ep import ReplicatedInputMoE
from .replicated_grouped_ep import weighted_slots

_OPERATIONS = {}


def register_ordered_experts(offset, *, register_qdp, use_cutile=False):
    key = (offset, "cutile") if use_cutile else offset
    if key not in _OPERATIONS:
        name = f"qwen_moe_lab::replicated_ordered_o{offset}"
        if use_cutile:
            name += "_cutile"

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def operation(
            x: torch.Tensor,
            ids: torch.Tensor,
            scales: torch.Tensor,
            gate_up: torch.Tensor,
            down: torch.Tensor,
        ) -> torch.Tensor:
            if use_cutile:
                from .ordered_slots_cutile import weighted_slots_cutile

                return weighted_slots_cutile(x, ids, scales, gate_up, down, offset)
            return weighted_slots(x, ids, scales, gate_up, down, offset)

        @operation.register_fake
        def fake(x, ids, scales, gate_up, down):
            return x.new_empty((x.shape[0], ids.shape[1], x.shape[1]))

        _OPERATIONS[key] = [operation, False, name]
    operation, has_qdp, name = _OPERATIONS[key]
    if register_qdp and not has_qdp:
        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(x, ids, scales, gate_up, down, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 2, 3, 4, 5], "BF16", "LINEAR")
            combination.pos([1], "INT32", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            **dict.fromkeys(("x", "ids", "scales", "gate_up", "down"), trtp.TensorDesc),
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _OPERATIONS[key][1] = True
    return operation


def register_ordered_sum():
    key = "sum"
    if key not in _OPERATIONS:
        name = "qwen_moe_lab::ordered_topk_sum"

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def operation(slots: torch.Tensor) -> torch.Tensor:
            return slots.sum(1)

        @operation.register_fake
        def fake(slots):
            return slots.new_empty((slots.shape[0], slots.shape[2]))

        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(slots, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 1], "BF16", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            "slots": trtp.TensorDesc,
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _OPERATIONS[key] = operation
    return _OPERATIONS[key]


class ReplicatedOrderedExperts(nn.Module):
    def __init__(self, gate_up, down, *, group=None, register_qdp=False):
        super().__init__()
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("replicated ordered EP currently requires CUDA BF16")
        self.register_buffer("gate_up", gate_up.detach().contiguous())
        self.register_buffer("down", down.detach().contiguous())
        self.group_name = (group if group is not None else dist.group.WORLD).group_name
        self.operation = register_ordered_experts(
            dist.get_rank(group) * gate_up.shape[0], register_qdp=register_qdp
        )
        self.sum_operation = register_ordered_sum() if register_qdp else None

    def forward(self, hidden, ids, weights):
        slots = self.operation(
            hidden, ids.int(), weights.to(hidden.dtype), self.gate_up, self.down
        )
        combined = torch.ops._c10d_functional.all_reduce.default(
            slots, "sum", self.group_name
        )
        combined = torch.ops._c10d_functional.wait_tensor.default(combined)
        return (
            self.sum_operation(combined)
            if self.sum_operation is not None
            else combined.sum(1)
        )


class ReplicatedOrderedMoE(ReplicatedInputMoE):
    def __init__(self, wrapper):
        nn.Module.__init__(self)
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = ReplicatedOrderedExperts(
            packed.gate_up, packed.down, register_qdp=True
        )
