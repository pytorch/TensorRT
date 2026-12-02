"""FlashInfer EP for inputs already replicated across the parent process group.

Each rank evaluates only its local experts for the full token batch. One
all-reduce combines the partial answers. This avoids dispatch/return traffic
only when every rank already has identical hidden states and routing; it is
not a replacement for all-to-all when the input tokens are sequence-sharded.
"""

from typing import List, Tuple

import torch
import torch.distributed as dist
from torch import nn

from .packed import PackedExperts

_OPERATIONS = {}


def register_replicated_experts(total_experts, offset, *, register_qdp):
    key = (total_experts, offset)
    if key not in _OPERATIONS:
        name = f"qwen_moe_lab::replicated_experts_e{total_experts}_o{offset}"

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def operation(
            x: torch.Tensor,
            ids: torch.Tensor,
            scales: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
        ) -> torch.Tensor:
            from flashinfer.fused_moe import trtllm_bf16_routed_moe

            local, hidden = w2.shape[0], x.shape[-1]
            intermediate = w2.numel() // (local * hidden)
            with torch.cuda.device(x.device):
                result = trtllm_bf16_routed_moe(
                    (ids, scales),
                    x,
                    w1,
                    w2,
                    num_experts=total_experts,
                    top_k=ids.shape[1],
                    n_group=None,
                    topk_group=None,
                    intermediate_size=intermediate,
                    local_expert_offset=offset,
                    local_num_experts=local,
                    routed_scaling_factor=1.0,
                    enable_pdl=False,
                    tune_max_num_tokens=x.shape[0],
                )
            return result[0] if isinstance(result, list) else result

        @operation.register_fake
        def fake(x, ids, scales, w1, w2):
            return torch.empty_like(x)

        _OPERATIONS[key] = [operation, False, name]

    operation, has_qdp, name = _OPERATIONS[key]
    if register_qdp and not has_qdp:
        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(x, ids, scales, w1, w2, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 2, 3, 4, 5], "BF16", "LINEAR")
            combination.pos([1], "INT32", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            **dict.fromkeys(("x", "ids", "scales", "w1", "w2"), trtp.TensorDesc),
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _OPERATIONS[key][1] = True
    return operation


class ReplicatedInputExperts(nn.Module):
    """Local contiguous expert shard plus one native functional all-reduce."""

    def __init__(self, gate_up, down, *, group=None, register_qdp=False):
        super().__init__()
        from flashinfer.fused_moe.prepare import prepare_trtllm_bf16_weights

        self.group_name = (group or dist.group.WORLD).group_name
        local, twice_intermediate, hidden = gate_up.shape
        if gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
            raise ValueError("replicated FlashInfer EP requires CUDA BF16 weights")
        if hidden % 128 or (twice_intermediate // 2) % 128:
            raise ValueError("FlashInfer expert dimensions must be multiples of 128")
        gate, up = gate_up.detach().chunk(2, dim=1)
        prepared = prepare_trtllm_bf16_weights(
            torch.cat((up, gate), dim=1),
            down.detach(),
            num_local_experts=local,
            hidden_size=hidden,
            intermediate_size=twice_intermediate // 2,
        )
        self.register_buffer("w1", prepared["gemm1_weights"].contiguous())
        self.register_buffer("w2", prepared["gemm2_weights"].contiguous())
        self.operation = register_replicated_experts(
            local * dist.get_world_size(group),
            local * dist.get_rank(group),
            register_qdp=register_qdp,
        )

    def forward(self, hidden, ids, weights):
        partial = self.operation(
            hidden.contiguous(),
            ids.int().contiguous(),
            weights.to(hidden.dtype).contiguous(),
            self.w1,
            self.w2,
        )
        result = torch.ops._c10d_functional.all_reduce.default(
            partial, "sum", self.group_name
        )
        return torch.ops._c10d_functional.wait_tensor.default(result)


class ReplicatedInputMoE(nn.Module):
    def __init__(self, wrapper):
        super().__init__()
        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        self.gate = wrapper.gate
        self.top_k, self.norm_topk_prob = wrapper.top_k, wrapper.norm_topk_prob
        self.experts = ReplicatedInputExperts(
            packed.gate_up, packed.down, register_qdp=True
        )

    def forward(self, hidden):
        x = hidden.reshape(-1, hidden.shape[-1])
        gate_output = self.gate(x)
        if isinstance(gate_output, tuple):
            logits, weights, ids = gate_output
        else:
            logits = gate_output
            probabilities = logits.float().softmax(-1)
            weights, ids = probabilities.topk(self.top_k, dim=-1)
            if self.norm_topk_prob:
                weights = weights / weights.sum(-1, keepdim=True)
        return self.experts(x, ids, weights).reshape_as(hidden), logits
