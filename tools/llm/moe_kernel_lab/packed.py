"""Rank-local expert compute. Collectives remain in ExpertParallelMoE."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _is_silu(activation):
    if isinstance(activation, nn.SiLU) or activation is F.silu:
        return True
    try:
        from transformers.activations import SiLUActivation
    except ImportError:
        return False
    return isinstance(activation, SiLUActivation)


def silu_mul_reference(x):
    """Contiguous [experts, rows, 2, intermediate] -> [experts, rows, intermediate]."""
    return F.silu(x[:, :, 0, :]) * x[:, :, 1, :]


class Activation(nn.Module):
    def __init__(self, op=None, dtype=None):
        super().__init__()
        self.op = op
        self.dtype = dtype

    def forward(self, x):
        # These guards also become export constraints. The pointer-based CUDA
        # ABI has no strides and is compiled for exactly one scalar type.
        torch._assert(x.ndim == 4, "activation input must be rank four")
        torch._assert(x.shape[2] == 2, "activation requires gate/up axis of size 2")
        torch._assert(x.is_contiguous(), "activation requires contiguous input")
        torch._assert(x.numel() > 0, "activation requires nonempty input")
        torch._assert(x.numel() < 2**31, "activation ABI uses int32 sizes")
        if self.op is None:
            return silu_mul_reference(x)
        torch._assert(x.dtype == self.dtype, "candidate dtype mismatch")
        torch._assert(x.is_cuda, "candidate requires CUDA")
        return self.op(x)


class PackedExperts(nn.Module):
    """Batched gate/up and down GEMMs with a replaceable activation kernel.

    GEMMs remain standard PyTorch/TRT operators. The candidate cannot change
    routing, communication, expert ownership, or model weights.
    """

    def __init__(self, gate_up, down, activation=None):
        super().__init__()
        if gate_up.ndim != 3 or down.ndim != 3:
            raise ValueError("expected 3D expert weight tensors")
        e, twice_i, h = gate_up.shape
        if twice_i % 2 or down.shape != (e, h, twice_i // 2):
            raise ValueError("incompatible gate/up and down weights")
        self.gate_up = nn.Parameter(gate_up.contiguous(), requires_grad=False)
        self.down = nn.Parameter(down.contiguous(), requires_grad=False)
        self.activation = activation if activation is not None else Activation()

    def forward(self, x):
        e, rows, _ = x.shape
        gate_up = torch.bmm(x, self.gate_up.transpose(1, 2))
        gate_up = gate_up.reshape(e, rows, 2, self.down.shape[2])
        activated = self.activation(gate_up)
        return torch.bmm(activated, self.down.transpose(1, 2))

    @classmethod
    def from_experts(cls, experts, activation=None):
        gates, downs = [], []
        for expert in experts:
            act = getattr(expert, "act_fn", getattr(expert, "act", None))
            if not _is_silu(act):
                raise ValueError("packed experts currently require SiLU activation")
            if hasattr(expert, "gate_up_proj"):
                gu = expert.gate_up_proj
                down = expert.down_proj
                if not isinstance(gu, torch.Tensor) or not isinstance(
                    down, torch.Tensor
                ):
                    raise ValueError("expected fused weight tensors")
            else:
                projections = [expert.gate_proj, expert.up_proj, expert.down_proj]
                if any(p.bias is not None for p in projections):
                    raise ValueError("packed experts do not support projection biases")
                gu = torch.cat([p.weight.detach() for p in projections[:2]], dim=0)
                down = expert.down_proj.weight
            gates.append(gu.detach())
            downs.append(down.detach())
        return cls(torch.stack(gates), torch.stack(downs), activation)


def install_packed_experts(wrapper, activation=None):
    wrapper.packed_experts = PackedExperts.from_experts(
        wrapper.local_experts, activation
    ).eval()
    # Packed weights replace the per-expert copies; do not retain both on GPU.
    wrapper.local_experts = nn.ModuleList()
    return wrapper
