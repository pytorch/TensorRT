"""Eager EP adapter for HF Qwen3 MoE expert modules.

Attention and router execution remain replicated. Only expert assignments and
weights are sharded. This provides a full-model correctness tier for the compact
communication prototypes; it is not HF's DTensor API or a TensorRT export path.
"""

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .compact_ep import CompactExperts
from .compact_batched import BatchedCountExperts


class EPExperts(nn.Module):
    def __init__(self, experts, *, group=None, dispatch_group=None, return_group=None):
        super().__init__()
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        count = experts.gate_up_proj.shape[0]
        if count % self.world:
            raise ValueError("expert count must be divisible by the EP group size")
        local = count // self.world
        start = self.rank * local
        self.register_buffer(
            "gate_up", experts.gate_up_proj[start : start + local].detach().clone()
        )
        self.register_buffer(
            "down", experts.down_proj[start : start + local].detach().clone()
        )
        self.compact = CompactExperts(
            self.gate_up,
            self.down,
            group=group,
            dispatch_group=dispatch_group,
            return_group=return_group,
        )
        self.batched = BatchedCountExperts(
            self.gate_up,
            self.down,
            group=group,
            dispatch_group=dispatch_group,
            return_group=return_group,
        )
        self.mode = "compact"
        self.chunk_tokens = 128
        self.replica = None
        self.replicated = None
        self.replicated_grouped = None
        self.replicated_ordered = None
        self.decode_graph = None
        self.fixed_return = None
        self.compact_return = None
        self.compact_return_flashinfer = None
        self.compact_return_cutile = None
        self.replica_return = None
        self.hybrid_token_threshold = 128
        self.forward_calls = 0

    def install_replicated(self):
        from .replicated_ep import ReplicatedInputExperts

        self.replicated = ReplicatedInputExperts(
            self.gate_up, self.down, group=self.group
        )

    def install_replicated_grouped(self):
        from .replicated_grouped_ep import ReplicatedGroupedExperts

        self.replicated_grouped = ReplicatedGroupedExperts(
            self.gate_up, self.down, group=self.group
        )

    def install_replica(self, plan, *, return_only=False):
        gate, down = plan.copy_weights(self.gate_up, self.down, self.group)
        self.replica = CompactExperts(
            gate,
            down,
            group=self.group,
            dispatch_group=self.compact.dispatch_group,
            return_group=self.compact.return_group,
            replica_plan=plan,
        )
        if return_only:
            from .replicated_return_ep import CompactReturnExperts

            self.replica_return = CompactReturnExperts(
                gate, down, group=self.group, replica_plan=plan
            )

    def install_replicated_ordered(self):
        from .replicated_ordered_ep import ReplicatedOrderedExperts

        self.replicated_ordered = ReplicatedOrderedExperts(
            self.gate_up, self.down, group=self.group
        )

    def install_return_only(self):
        from .replicated_return_ep import CompactReturnExperts, ReplicatedReturnExperts

        self.fixed_return = ReplicatedReturnExperts(
            self.gate_up, self.down, group=self.group
        )
        self.compact_return = CompactReturnExperts(
            self.gate_up, self.down, group=self.group
        )

    def install_compact_cutile(self, *, min_rows=0):
        from .replicated_return_ep import CompactReturnExperts

        self.compact_return_cutile = CompactReturnExperts(
            self.gate_up, self.down, group=self.group,
            expert_backend="grouped_cutile", cutile_min_rows=min_rows,
        )

    def install_compact_flashinfer(self):
        from .replicated_return_ep import CompactReturnExperts

        self.compact_return_flashinfer = CompactReturnExperts(
            self.gate_up, self.down, group=self.group, expert_backend="flashinfer"
        )

    def install_decode_graph(self):
        from .decode_graph import DecodeGraphExperts

        if self.replicated_ordered is None:
            self.install_replicated_ordered()
        self.decode_graph = DecodeGraphExperts(self.replicated_ordered)

    def forward(self, hidden, ids, weights):
        self.forward_calls += 1
        if self.mode == "compact_return_cutile" or (
            self.mode == "hybrid_return_cutile_graph"
            and hidden.shape[0] > self.hybrid_token_threshold
        ):
            if self.compact_return_cutile is None:
                raise RuntimeError("cuTile return mode requires an installed adapter")
            return self.compact_return_cutile(hidden, ids, weights)
        if self.mode == "compact_return_flashinfer":
            if self.compact_return_flashinfer is None:
                raise RuntimeError("FlashInfer return mode requires an installed adapter")
            return self.compact_return_flashinfer(hidden, ids, weights)
        if self.mode in (
            "hybrid_return_graph", "hybrid_return_cutile_graph"
        ) and hidden.shape[0] == 1:
            if self.decode_graph is None:
                raise RuntimeError("graph mode requires an installed decode graph")
            return self.decode_graph(hidden, ids, weights)
        if self.mode == "replica_return" or (
            self.mode == "hybrid_replica_return"
            and hidden.shape[0] > self.hybrid_token_threshold
        ):
            if self.replica_return is None:
                raise RuntimeError("replica return mode requires an installed plan")
            return self.replica_return(hidden, ids, weights)
        if self.mode in ("compact_return", "fixed_return") or (
            self.mode in ("hybrid_return", "hybrid_return_graph")
            and hidden.shape[0] > self.hybrid_token_threshold
        ):
            backend = (
                self.fixed_return
                if self.mode == "fixed_return"
                else self.compact_return
            )
            if backend is None:
                raise RuntimeError("return-only mode requires an installed adapter")
            return backend(hidden, ids, weights)
        if self.mode == "replicated_ordered" or (
            self.mode in (
                "hybrid_ordered", "hybrid_return", "hybrid_replica_return",
                "hybrid_return_graph", "hybrid_return_cutile_graph",
            )
            and hidden.shape[0] <= self.hybrid_token_threshold
        ):
            if self.replicated_ordered is None:
                raise RuntimeError("ordered mode requires an installed adapter")
            return self.replicated_ordered(hidden, ids, weights)
        if self.mode == "replicated_grouped":
            if self.replicated_grouped is None:
                raise RuntimeError(
                    "replicated grouped mode requires an installed adapter"
                )
            return self.replicated_grouped(hidden, ids, weights)
        if self.mode == "replicated_all_reduce":
            if self.replicated is None:
                raise RuntimeError(
                    "replicated mode requires prepared FlashInfer weights"
                )
            return self.replicated(hidden, ids, weights)
        tokens = hidden.shape[0]
        if not tokens:
            return torch.empty_like(hidden)
        local_tokens = math.ceil(tokens / self.world)
        padding = local_tokens * self.world - tokens
        if padding:
            hidden = F.pad(hidden, (0, 0, 0, padding))
            # Dummy rows have zero routing weights and are discarded after the
            # gather. Unique IDs preserve the stable routing kernel's contract.
            dummy_ids = torch.arange(ids.shape[1], device=ids.device).expand(
                padding, -1
            )
            ids = torch.cat((ids, dummy_ids))
            weights = F.pad(weights, (0, 0, 0, padding))
        start = self.rank * local_tokens
        end = start + local_tokens
        x, local_ids, local_weights = (
            hidden[start:end],
            ids[start:end].int(),
            weights[start:end],
        )
        backend = (
            self.replica
            if self.mode in ("replica_compact", "replica_hash")
            else self.compact
        )
        if "batched" in self.mode or self.mode == "hybrid_ordered":
            backend = self.batched
        if backend is None:
            raise RuntimeError("replica mode requires an installed plan")
        if self.mode in ("replica_compact", "replica_hash"):
            backend.replica_assignment = (
                "hash" if self.mode == "replica_hash" else "exact"
            )
        output = backend(
            x,
            local_ids.contiguous(),
            local_weights,
            chunk_tokens=self.chunk_tokens if self.mode.startswith("chunked") else None,
            overlap=self.mode in ("chunked_overlap", "chunked_batched_overlap"),
        )
        gathered = torch.empty_like(hidden)
        dist.all_gather_single(gathered, output.contiguous(), group=self.group)
        return gathered[:tokens]
