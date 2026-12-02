"""Static, dropless destination packing for native TensorRT all-to-all.

One buffer per destination GPU replaces one buffer per expert. Every source
reserves tokens*top_k rows for each destination, so even complete routing skew
cannot overflow. A BF16-exact local expert tag travels with each row; zero is
padding. The collective payload stays fixed-shape and uses two all-to-alls.
This trades remaining destination padding for avoiding host count exchanges.
"""

from typing import List, Tuple

import torch
from moe_ep_a2a_wrapper import md
from torch import nn

from .packed import PackedExperts
from .scalable_routing import register_scalable_routing

_ROUTED_OP = None


def register_routed_experts():
    global _ROUTED_OP
    if _ROUTED_OP is not None:
        return _ROUTED_OP
    import tensorrt.plugin as trtp
    from torch_tensorrt.dynamo.conversion.plugins import custom_op

    @torch.library.custom_op(
        "qwen_moe_lab::destination_experts", mutates_args=(), device_types="cuda"
    )
    def operation(
        x: torch.Tensor, ids: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> torch.Tensor:
        from flashinfer.fused_moe import trtllm_bf16_routed_moe

        experts, hidden = w2.shape[0], x.shape[-1]
        intermediate = w2.numel() // (experts * hidden)
        scales = torch.ones_like(ids, dtype=x.dtype)
        with torch.cuda.device(x.device):
            result = trtllm_bf16_routed_moe(
                (ids, scales),
                x,
                w1,
                w2,
                num_experts=experts,
                top_k=1,
                n_group=None,
                topk_group=None,
                intermediate_size=intermediate,
                local_expert_offset=0,
                local_num_experts=experts,
                routed_scaling_factor=1.0,
                enable_pdl=False,
                tune_max_num_tokens=x.shape[0],
            )
        return result[0] if isinstance(result, list) else result

    @operation.register_fake
    def fake(x, ids, w1, w2):
        return torch.empty_like(x)

    custom_op(
        "qwen_moe_lab::destination_experts",
        supports_dynamic_shapes=False,
        use_aot_if_available=False,
    )

    def supported_types(x, ids, w1, w2, outputs):
        combination = trtp.AutoTuneCombination()
        combination.pos([0, 2, 3, 4], "BF16", "LINEAR")
        combination.pos([1], "INT32", "LINEAR")
        return [combination]

    supported_types.__annotations__ = {
        **dict.fromkeys(("x", "ids", "w1", "w2"), trtp.TensorDesc),
        "outputs": Tuple[trtp.TensorDesc],
        "return": List[trtp.AutoTuneCombination],
    }
    trtp.autotune("qwen_moe_lab::destination_experts")(supported_types)
    _ROUTED_OP = operation
    return operation


class DestinationMoE(nn.Module):
    def __init__(self, wrapper, *, aot_routing=False):
        super().__init__()
        from flashinfer.fused_moe.prepare import prepare_trtllm_bf16_weights

        packed = PackedExperts.from_experts(wrapper.local_experts).eval()
        local, twice_intermediate, hidden = packed.gate_up.shape
        if packed.gate_up.dtype != torch.bfloat16 or not packed.gate_up.is_cuda:
            raise ValueError("destination FlashInfer path requires CUDA BF16 weights")
        if local > 256:
            raise ValueError("local expert tags must be exactly representable in BF16")
        if hidden % 128 or (twice_intermediate // 2) % 128:
            raise ValueError("FlashInfer expert dimensions must be multiples of 128")
        self.gate = wrapper.gate
        self.world, self.rank, self.local = wrapper.world_size, wrapper.rank, local
        self.top_k = wrapper.top_k
        self.norm_topk_prob = wrapper.norm_topk_prob
        gate, up = packed.gate_up.detach().chunk(2, dim=1)
        weights = prepare_trtllm_bf16_weights(
            torch.cat((up, gate), dim=1),
            packed.down.detach(),
            num_local_experts=local,
            hidden_size=hidden,
            intermediate_size=twice_intermediate // 2,
        )
        self.register_buffer("w1", weights["gemm1_weights"].contiguous())
        self.register_buffer("w2", weights["gemm2_weights"].contiguous())
        # Treat each assignment as a token of top-k=1. Stable routing's capacity
        # is then assignments, so repeated destination IDs cannot overflow.
        if aot_routing:
            from .aot_scalable_routing import register_aot_scalable_routing

            self.index_op = register_aot_scalable_routing(self.world)
        else:
            self.index_op = register_scalable_routing(self.world, register_qdp=True)
        self.expert_op = register_routed_experts()

    def forward(self, hidden):
        batch, sequence, width = hidden.shape
        tokens = batch * sequence
        torch._assert(tokens % self.world == 0, "tokens must divide EP world size")
        local_tokens = tokens // self.world
        x = hidden.reshape(tokens, width)[
            self.rank * local_tokens : (self.rank + 1) * local_tokens
        ]
        gate_output = self.gate(x)
        if isinstance(gate_output, tuple):
            logits, weights, ids = gate_output
        else:
            logits = gate_output
            probabilities = logits.float().softmax(-1)
            weights, ids = probabilities.topk(self.top_k, dim=-1)
            if self.norm_topk_prob:
                weights = weights / weights.sum(-1, keepdim=True)
            weights = weights.to(x.dtype)
        capacity = local_tokens * self.top_k
        owners = (ids // self.local).reshape(-1, 1).int().contiguous()
        indices = self.index_op(owners).flatten().long()
        tags = ((ids % self.local) + 1).to(x.dtype).unsqueeze(-1)
        values = torch.cat(
            (x[:, None].expand(-1, self.top_k, -1), tags), dim=-1
        ).reshape(capacity, width + 1)
        send = x.new_zeros((self.world * capacity, width + 1)).scatter(
            0, indices[:, None].expand(-1, width + 1), values
        )
        received = md.all_to_all(
            send.reshape(self.world, capacity, width + 1), self.world, dim=0
        )
        received = received.reshape(self.world * capacity, width + 1)
        expert_ids = (received[:, width:].int() - 1).contiguous()
        result = self.expert_op(
            received[:, :width].contiguous(), expert_ids, self.w1, self.w2
        )
        returned = md.all_to_all(
            result.reshape(self.world, capacity, width), self.world, dim=0
        )
        selected = (
            returned.reshape(-1, width)
            .index_select(0, indices)
            .reshape(local_tokens, self.top_k, width)
        )
        local_output = (
            (selected.to(weights.dtype) * weights[..., None]).sum(1).to(x.dtype)
        )
        full = md.all_gather(local_output.unsqueeze(0), self.world, dim=1)
        return full.reshape(batch, sequence, width), logits
