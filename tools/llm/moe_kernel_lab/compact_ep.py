"""Dropless compact EP and a chunk-overlap prototype, using eager NCCL.

Counts are exchanged and read on the host to allocate variable-sized receives.
This is not the fixed-size native-TRT all-to-all implementation and is not
torch.export compatible. Input tokens and expert assignments remain unchanged.
All ranks must supply the same local token count and chunk size, including on
decode steps; the HF adapter pads short inputs to uphold this requirement.
"""

from dataclasses import dataclass
import torch
import torch.distributed as dist
from torch.nn import functional as F


@dataclass
class Dispatch:
    send: torch.Tensor
    received: torch.Tensor
    order: torch.Tensor
    weights: torch.Tensor
    send_sizes: list[int]
    recv_sizes: list[int]
    expert_order: torch.Tensor
    expert_counts: list[int]
    expert_offsets: torch.Tensor


class CompactExperts:
    def __init__(
        self,
        gate_up,
        down,
        *,
        group=None,
        dispatch_group=None,
        return_group=None,
        replica_plan=None,
        expert_backend="loop",
        replica_assignment="exact",
    ):
        self.gate_up, self.down = gate_up, down
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.slots = gate_up.shape[0]
        self.dispatch_group = dispatch_group if dispatch_group is not None else group
        self.return_group = return_group if return_group is not None else group
        parent_ranks = dist.get_process_group_ranks(
            group if group is not None else dist.group.WORLD
        )
        for candidate in (self.dispatch_group, self.return_group):
            candidate_ranks = dist.get_process_group_ranks(
                candidate if candidate is not None else dist.group.WORLD
            )
            if candidate_ranks != parent_ranks:
                raise ValueError(
                    "dispatch and return groups must have the parent's rank order"
                )
        self.replica_plan = replica_plan
        if replica_assignment not in ("exact", "hash"):
            raise ValueError("replica assignment must be exact or hash")
        self.replica_assignment = replica_assignment
        if expert_backend not in ("loop", "grouped_mm"):
            raise ValueError("expert_backend must be loop or grouped_mm")
        self.expert_backend = expert_backend
        self.replica_tables = (
            replica_plan.prepare_tables(gate_up.device) if replica_plan else None
        )
        self.dispatch_stream = torch.cuda.Stream(device=gate_up.device)
        self.compute_stream = torch.cuda.Stream(device=gate_up.device)
        self.return_stream = torch.cuda.Stream(device=gate_up.device)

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
        chunks = []
        sent_counts = []
        received_counts = []
        for start in range(0, x.shape[0], chunk_tokens):
            end = min(start + chunk_tokens, x.shape[0])
            keys = (owners[start:end] * self.slots + slots[start:end]).flatten()
            order = torch.argsort(keys, stable=True)
            send = x[start:end][order // ids.shape[1]].contiguous()
            counts = torch.bincount(keys, minlength=self.world * self.slots).reshape(
                self.world, self.slots
            )
            recv_counts = torch.empty_like(counts)
            dist.all_to_all_single(recv_counts, counts, group=self.group)
            sent_counts.append(counts)
            received_counts.append(recv_counts)
            chunks.append((send, order, weights[start:end]))
        # One explicit host synchronization for all chunk sizes and expert offsets.
        cpu_counts = (
            torch.stack([torch.stack(sent_counts), torch.stack(received_counts)])
            .cpu()
            .tolist()
        )
        plans = []
        for i, (send, order, w) in enumerate(chunks):
            sends = [sum(v) for v in cpu_counts[0][i]]
            receives = [sum(v) for v in cpu_counts[1][i]]
            expert_counts = [
                sum(row[e] for row in cpu_counts[1][i]) for e in range(self.slots)
            ]
            received = send.new_empty((sum(receives), send.shape[1]))
            expert_ids = torch.arange(self.slots, device=x.device).repeat(self.world)
            expert_ids = torch.repeat_interleave(
                expert_ids, received_counts[i].flatten(), output_size=sum(receives)
            )
            expert_order = torch.argsort(expert_ids, stable=True)
            offsets = received_counts[i].sum(0).cumsum(0, dtype=torch.int32)
            plans.append(
                Dispatch(
                    send,
                    received,
                    order,
                    w,
                    sends,
                    receives,
                    expert_order,
                    expert_counts,
                    offsets,
                )
            )
        return plans

    def compute(self, plan):
        sorted_input = plan.received[plan.expert_order]
        if self.expert_backend == "grouped_mm" and sorted_input.shape[0]:
            gate, up = F.grouped_mm(
                sorted_input, self.gate_up.transpose(-2, -1), offs=plan.expert_offsets
            ).chunk(2, dim=-1)
            sorted_output = F.grouped_mm(
                F.silu(gate) * up, self.down.transpose(-2, -1), offs=plan.expert_offsets
            )
            output = torch.empty_like(sorted_output)
            output[plan.expert_order] = sorted_output
            return output
        sorted_output = torch.empty_like(sorted_input)
        begin = 0
        for expert, count in enumerate(plan.expert_counts):
            if count:
                gate, up = F.linear(
                    sorted_input[begin : begin + count], self.gate_up[expert]
                ).chunk(2, dim=-1)
                sorted_output[begin : begin + count] = F.linear(
                    F.silu(gate) * up, self.down[expert]
                )
            begin += count
        output = torch.empty_like(sorted_output)
        output[plan.expert_order] = sorted_output
        return output

    @staticmethod
    def combine(plan, returned):
        restored = torch.empty_like(returned)
        restored[plan.order] = returned
        values = restored.reshape(*plan.weights.shape, returned.shape[-1])
        return (
            (values.to(plan.weights.dtype) * plan.weights[..., None])
            .sum(1)
            .to(returned.dtype)
        )

    def __call__(self, x, ids, weights, *, chunk_tokens=None, overlap=False):
        with torch.profiler.record_function("compact.prepare"):
            plans = self.prepare(x, ids, weights, chunk_tokens or x.shape[0])
        if not overlap:
            outputs = []
            for plan in plans:
                with torch.profiler.record_function("compact.dispatch"):
                    dist.all_to_all_single(
                        plan.received,
                        plan.send,
                        plan.recv_sizes,
                        plan.send_sizes,
                        group=self.group,
                    )
                with torch.profiler.record_function("compact.experts"):
                    expert_output = self.compute(plan)
                returned = torch.empty_like(plan.send)
                with torch.profiler.record_function("compact.return"):
                    dist.all_to_all_single(
                        returned,
                        expert_output,
                        plan.send_sizes,
                        plan.recv_sizes,
                        group=self.group,
                    )
                outputs.append(self.combine(plan, returned))
            return torch.cat(outputs)

        default = torch.cuda.current_stream(x.device)
        self.dispatch_stream.wait_stream(default)
        self.compute_stream.wait_stream(default)
        self.return_stream.wait_stream(default)
        dispatches = []
        returns = []
        # Separate ordered process groups prevent return traffic from imposing a
        # queue dependency on the next dispatch. All ranks issue identical order.
        with torch.cuda.stream(self.dispatch_stream):
            plan = plans[0]
            dispatches.append(
                dist.all_to_all_single(
                    plan.received,
                    plan.send,
                    plan.recv_sizes,
                    plan.send_sizes,
                    group=self.dispatch_group,
                    async_op=True,
                )
            )
        for i, plan in enumerate(plans):
            with torch.cuda.stream(self.compute_stream):
                dispatches[i].wait()
                with torch.profiler.record_function("chunk.experts"):
                    expert_output = self.compute(plan)
                ready = torch.cuda.Event()
                ready.record()
            if i + 1 < len(plans):
                next_plan = plans[i + 1]
                with torch.cuda.stream(self.dispatch_stream):
                    with torch.profiler.record_function("chunk.dispatch"):
                        dispatches.append(
                            dist.all_to_all_single(
                                next_plan.received,
                                next_plan.send,
                                next_plan.recv_sizes,
                                next_plan.send_sizes,
                                group=self.dispatch_group,
                                async_op=True,
                            )
                        )
            with torch.cuda.stream(self.return_stream):
                self.return_stream.wait_event(ready)
                expert_output.record_stream(self.return_stream)
                returned = torch.empty_like(plan.send)
                with torch.profiler.record_function("chunk.return"):
                    work = dist.all_to_all_single(
                        returned,
                        expert_output,
                        plan.send_sizes,
                        plan.recv_sizes,
                        group=self.return_group,
                        async_op=True,
                    )
                # Retain expert_output until the collective completes.
                returns.append((work, returned, expert_output))
        outputs = []
        for plan, (work, returned, expert_output) in zip(plans, returns):
            work.wait()
            returned.record_stream(default)
            outputs.append(self.combine(plan, returned))
        default.wait_stream(self.compute_stream)
        default.wait_stream(self.dispatch_stream)
        default.wait_stream(self.return_stream)
        return torch.cat(outputs)
