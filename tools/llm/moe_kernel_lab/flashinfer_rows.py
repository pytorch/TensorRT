"""FlashInfer expert MLPs on actual routed rows, without a top-k reduction.

Each row has one local expert and unit routing weight. The caller restores
token/top-k order and applies Qwen's weights in PyTorch after the BF16 expert
output. This separates expert-kernel arithmetic from distributed sum ordering.
FlashInfer fuses GEMM1 and activation with different intermediate rounding
from HF's materialized BF16 projection and SiLU. Removing top-k summation does
not remove that numerical difference. The pretrained candidate currently
fails the unchanged HF logit gate; see diagnose_flashinfer_rows.py and
diagnose_flashinfer_model.py in validation/moe-workflow.
Variable row counts are an eager experiment, not a native TRT export path.
"""

import torch
from torch import nn

from .replicated_ep import register_replicated_experts


class FlashInferRows(nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        from flashinfer.fused_moe.prepare import prepare_trtllm_bf16_weights

        local, twice_intermediate, hidden = gate_up.shape
        intermediate = twice_intermediate // 2
        if (
            gate_up.dtype != torch.bfloat16
            or down.dtype != torch.bfloat16
            or not gate_up.is_cuda
            or down.device != gate_up.device
        ):
            raise ValueError("FlashInfer rows require colocated CUDA BF16 weights")
        if twice_intermediate % 2 or down.shape != (local, hidden, intermediate):
            raise ValueError("incompatible gate/up and down expert shapes")
        if hidden % 128 or intermediate % 128:
            raise ValueError("FlashInfer expert dimensions must be multiples of 128")
        gate, up = gate_up.detach().chunk(2, dim=1)
        # The preparation API expects semantic [up, gate] order and performs
        # both the fused-activation row permutation and BlockMajorK conversion.
        prepared = prepare_trtllm_bf16_weights(
            torch.cat((up, gate), dim=1),
            down.detach(),
            num_local_experts=local,
            hidden_size=hidden,
            intermediate_size=intermediate,
        )
        self.register_buffer("w1", prepared["gemm1_weights"].contiguous())
        self.register_buffer("w2", prepared["gemm2_weights"].contiguous())
        self.operation = register_replicated_experts(local, 0, register_qdp=False)

    def forward(self, hidden, local_ids):
        if hidden.ndim != 2 or local_ids.numel() != hidden.shape[0]:
            raise ValueError("expected one local expert ID per hidden-state row")
        # Empty owners still participate in the caller's collectives; only the
        # local GEMM is skipped. FlashInfer need not support a zero-row launch.
        if hidden.shape[0] == 0:
            return torch.empty_like(hidden)
        ids = local_ids.reshape(-1, 1).int().contiguous()
        return self.operation(
            hidden.contiguous(),
            ids,
            torch.ones_like(ids, dtype=hidden.dtype),
            self.w1,
            self.w2,
        )
