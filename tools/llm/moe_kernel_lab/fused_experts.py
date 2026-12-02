"""TensorRT-LLM BF16 expert kernels through FlashInfer and a QDP JIT plugin.

Routing and NCCL remain outside this operation. The fixed EP buffer has one
known local expert per row, so the fused kernel consumes precomputed top-1
assignments with unit weights; Qwen's original top-k weights are applied after
returning results to the token owners.
"""

from typing import List, Tuple

import torch
from torch import nn

from .packed import PackedExperts

_REGISTERED = False


def register_fused_experts():
    global _REGISTERED
    if _REGISTERED:
        return torch.ops.qwen_moe_lab.trtllm_experts.default
    import tensorrt.plugin as trtp
    from torch_tensorrt.dynamo.conversion.plugins import custom_op

    @torch.library.custom_op(
        "qwen_moe_lab::trtllm_experts", mutates_args=(), device_types="cuda"
    )
    def operation(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        ids: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.fused_moe import trtllm_bf16_routed_moe

        experts, rows, hidden = x.shape
        intermediate = w2.numel() // (experts * hidden)
        with torch.cuda.device(x.device):
            # Fixed all-to-all buffers contain exact-zero padding. Expert MLPs
            # have no bias, so an all-zero row has an exactly zero result.
            # FlashInfer's pre-routed API uses -1 for inactive assignments;
            # exclude these rows from expert GEMMs without a host-side count.
            active = x.reshape(-1, hidden).ne(0).any(dim=1, keepdim=True)
            active_ids = torch.where(active, ids, -1)
            result = trtllm_bf16_routed_moe(
                (active_ids, scales),
                x.reshape(-1, hidden),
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
                tune_max_num_tokens=experts * rows,
            )
        if isinstance(result, list):
            result = result[0]
        return result.reshape_as(x)

    @operation.register_fake
    def fake(x, w1, w2, ids, scales):
        return torch.empty_like(x)

    custom_op(
        "qwen_moe_lab::trtllm_experts",
        supports_dynamic_shapes=False,
        use_aot_if_available=False,
    )

    def supported_types(x, w1, w2, ids, scales, outputs):
        combination = trtp.AutoTuneCombination()
        combination.pos([0, 1, 2, 4, 5], "BF16", "LINEAR")
        combination.pos([3], "INT32", "LINEAR")
        return [combination]

    supported_types.__annotations__ = {
        **dict.fromkeys(("x", "w1", "w2", "ids", "scales"), trtp.TensorDesc),
        "outputs": Tuple[trtp.TensorDesc],
        "return": List[trtp.AutoTuneCombination],
    }
    trtp.autotune("qwen_moe_lab::trtllm_experts")(supported_types)
    _REGISTERED = True
    return operation


class FlashInferExperts(nn.Module):
    """Fixed-shape local expert adapter; requires FlashInfer 0.7.4 and SM100/103."""

    def __init__(self, packed, rows):
        super().__init__()
        from flashinfer.fused_moe.prepare import prepare_trtllm_bf16_weights

        e, twice_i, h = packed.gate_up.shape
        intermediate = twice_i // 2
        if packed.gate_up.dtype != torch.bfloat16 or not packed.gate_up.is_cuda:
            raise ValueError("TRTLLM fused experts require CUDA BF16 weights")
        if h % 128 or intermediate % 128:
            raise ValueError("TRTLLM fused expert dimensions must be multiples of 128")
        if torch.cuda.get_device_capability(packed.gate_up.device) not in (
            (10, 0),
            (10, 3),
        ):
            raise ValueError("this TRTLLM BF16 adapter requires SM100/SM103")
        # HF/PackedExperts uses [gate, up]; FlashInfer's preparation API takes
        # [up, gate] before its internal gated-row permutation and K blocking.
        gate, up = packed.gate_up.detach().chunk(2, dim=1)
        weights = prepare_trtllm_bf16_weights(
            torch.cat([up, gate], dim=1),
            packed.down.detach(),
            num_local_experts=e,
            hidden_size=h,
            intermediate_size=intermediate,
        )
        self.register_buffer("w1", weights["gemm1_weights"].contiguous())
        self.register_buffer("w2", weights["gemm2_weights"].contiguous())
        ids = torch.arange(e, device=gate.device, dtype=torch.int32)
        self.register_buffer(
            "ids", ids[:, None].expand(e, rows).reshape(-1, 1).contiguous()
        )
        self.register_buffer(
            "scales",
            torch.ones((e * rows, 1), device=gate.device, dtype=torch.bfloat16),
        )
        self.rows = rows
        self.op = register_fused_experts()

    def forward(self, x):
        torch._assert(x.shape[1] == self.rows, "fused expert row profile changed")
        torch._assert(x.dtype == torch.bfloat16, "fused experts require BF16 inputs")
        return self.op(x.contiguous(), self.w1, self.w2, self.ids, self.scales)


def install_fused_experts(wrapper, rows):
    packed = PackedExperts.from_experts(wrapper.local_experts).eval()
    wrapper.packed_experts = FlashInferExperts(packed, rows).eval()
    wrapper.local_experts = nn.ModuleList()
    return wrapper
