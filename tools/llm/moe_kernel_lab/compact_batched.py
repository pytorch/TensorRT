"""Compact EP with one count exchange for all chunks.

This experiment preserves the baseline's stable token order and expert math.
Fixed-size scatter counters avoid bincount's data-dependent output sizing.
Counts use [destination, chunk, expert] layout for one metadata all-to-all;
payload dispatch and return still use the inherited eager implementation.
"""

import torch
import torch.distributed as dist

from .compact_ep import CompactExperts, Dispatch


class BatchedCountExperts(CompactExperts):
    def prepare(self, x, ids, weights, chunk_tokens):
        if x.ndim != 2 or ids.shape != weights.shape or x.shape[0] != ids.shape[0]:
            raise ValueError(
                "expected x [tokens,hidden] and aligned ids/weights [tokens,top_k]"
            )
        if x.shape[0] == 0 or chunk_tokens < 1:
            raise ValueError("use a positive token count and chunk size")
        if self.replica_plan:
            owners, slots = self.replica_plan.assign(
                ids, self.replica_tables, self.group, method=self.replica_assignment
            )
        else:
            owners, slots = ids.long() // self.slots, ids.long() % self.slots
        keys = owners * self.slots + slots
        chunks = (x.shape[0] + chunk_tokens - 1) // chunk_tokens
        bins = self.world * self.slots
        chunk_ids = torch.arange(x.shape[0], device=x.device) // chunk_tokens
        counter_indices = (keys + chunk_ids[:, None] * bins).flatten()
        counts = torch.zeros(chunks * bins, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, counter_indices, torch.ones_like(counter_indices))
        counts = counts.reshape(chunks, self.world, self.slots)
        send_counts = counts.permute(1, 0, 2).contiguous()
        receive_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(receive_counts, send_counts, group=self.group)
        received_counts = receive_counts.permute(1, 0, 2)
        packed = []
        for start in range(0, x.shape[0], chunk_tokens):
            end = min(start + chunk_tokens, x.shape[0])
            order = torch.argsort(keys[start:end].flatten(), stable=True)
            send = x[start:end][order // ids.shape[1]].contiguous()
            packed.append((send, order, weights[start:end]))
        # Fixed-size device counters above need no max-index readback. This is
        # the single deliberate host synchronization for variable split sizes.
        cpu_counts = torch.stack((counts, received_counts)).cpu().tolist()
        plans = []
        for index, (send, order, scales) in enumerate(packed):
            sends = [sum(row) for row in cpu_counts[0][index]]
            receives = [sum(row) for row in cpu_counts[1][index]]
            expert_counts = [
                sum(row[expert] for row in cpu_counts[1][index])
                for expert in range(self.slots)
            ]
            received = send.new_empty((sum(receives), send.shape[1]))
            expert_ids = torch.arange(self.slots, device=x.device).repeat(self.world)
            expert_ids = torch.repeat_interleave(
                expert_ids,
                received_counts[index].reshape(-1),
                output_size=sum(receives),
            )
            expert_order = torch.argsort(expert_ids, stable=True)
            offsets = received_counts[index].sum(0).cumsum(0, dtype=torch.int32)
            plans.append(
                Dispatch(
                    send,
                    received,
                    order,
                    scales,
                    sends,
                    receives,
                    expert_order,
                    expert_counts,
                    offsets,
                )
            )
        return plans
