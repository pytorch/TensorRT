"""Explicit logical-expert to physical GPU/slot mapping for inference prototypes.

Replication preserves expert weights and router probabilities. Planning and
weight copies are separate, measurable setup costs. This uses ordinary NCCL
broadcasts; it does not implement ISER switch multicast or dynamic weight updates.
"""

from dataclasses import dataclass
import torch
import torch.distributed as dist

from .scalable_routing import stable_indices


@dataclass
class ReplicaPlan:
    locations: list[list[tuple[int, int]]]
    world_size: int
    experts_per_rank: int
    slots_per_rank: int

    @classmethod
    def from_counts(cls, counts, world_size, extra_slots=1):
        counts = [int(x) for x in counts]
        if (
            world_size < 1
            or not counts
            or len(counts) % world_size
            or extra_slots < 0
            or any(x < 0 for x in counts)
        ):
            raise ValueError(
                "nonnegative expert counts must divide a positive rank count; extra_slots must be nonnegative"
            )
        local = len(counts) // world_size
        locations = [[(e // local, e % local)] for e in range(len(counts))]
        used = [0] * world_size
        loads = [sum(counts[r * local : (r + 1) * local]) for r in range(world_size)]
        for _ in range(world_size * extra_slots):
            best = None
            old_score = (max(loads), sum(x * x for x in loads))
            for e, count in enumerate(counts):
                if not count:
                    continue
                owners = [r for r, _ in locations[e]]
                for target in range(world_size):
                    if target in owners or used[target] >= extra_slots:
                        continue
                    trial = list(loads)
                    old = count / len(owners)
                    new = count / (len(owners) + 1)
                    for r in owners:
                        trial[r] += new - old
                    trial[target] += new
                    score = (max(trial), sum(x * x for x in trial))
                    if score < old_score and (best is None or score < best[0]):
                        best = (score, e, target, trial)
            if best is None:
                break
            _, e, target, loads = best
            locations[e].append((target, local + used[target]))
            used[target] += 1
        return cls(locations, world_size, local, local + extra_slots)

    def as_dict(self):
        return dict(
            locations=self.locations,
            world_size=self.world_size,
            experts_per_rank=self.experts_per_rank,
            slots_per_rank=self.slots_per_rank,
        )

    @classmethod
    def from_profiles(cls, profiles, world_size, extra_slots=1):
        """Choose copies without worsening any calibration profile's peak load.

        Profiles are normalized by their own mean load, so a long prefill does
        not overwhelm shorter examples. The model assumes equal use of copies;
        actual hash assignment and unseen inputs still require measurement.
        """
        profiles = [[int(value) for value in row] for row in profiles]
        if not profiles or not profiles[0]:
            raise ValueError("at least one nonempty calibration profile required")
        experts = len(profiles[0])
        if any(len(row) != experts or min(row) < 0 for row in profiles):
            raise ValueError("profiles must have equal length and nonnegative counts")
        plan = cls.from_counts([0] * experts, world_size, extra_slots)
        profiles = [row for row in profiles if sum(row)]
        if not profiles:
            return plan
        local = plan.experts_per_rank
        means = [sum(row) / world_size for row in profiles]
        loads = [
            [
                float(sum(row[rank * local : (rank + 1) * local]))
                for rank in range(world_size)
            ]
            for row in profiles
        ]
        used = [0] * world_size

        def score(values):
            return (
                max(max(row) / mean for row, mean in zip(values, means)),
                sum(
                    sum((value / mean) ** 2 for value in row)
                    for row, mean in zip(values, means)
                ),
            )

        for _ in range(world_size * extra_slots):
            old_score = score(loads)
            best = None
            for expert in range(experts):
                owners = [rank for rank, _ in plan.locations[expert]]
                for target in range(world_size):
                    if target in owners or used[target] >= extra_slots:
                        continue
                    trial = [list(row) for row in loads]
                    for index, profile in enumerate(profiles):
                        old, new = (
                            profile[expert] / len(owners),
                            profile[expert] / (len(owners) + 1),
                        )
                        for owner in owners:
                            trial[index][owner] += new - old
                        trial[index][target] += new
                    if any(
                        max(new) > max(old) + 1e-9 for new, old in zip(trial, loads)
                    ):
                        continue
                    candidate_score = score(trial)
                    if candidate_score < old_score and (
                        best is None or candidate_score < best[0]
                    ):
                        best = candidate_score, expert, target, trial
            if best is None:
                break
            _, expert, target, loads = best
            plan.locations[expert].append((target, local + used[target]))
            used[target] += 1
        return plan

    def prepare_tables(self, device):
        copies = max(map(len, self.locations))
        owners = torch.zeros(
            len(self.locations), copies, dtype=torch.long, device=device
        )
        slots = torch.zeros_like(owners)
        counts = torch.tensor([len(x) for x in self.locations], device=device)
        for e, locations in enumerate(self.locations):
            for j, (rank, slot) in enumerate(locations):
                owners[e, j] = rank
                slots[e, j] = slot
        return owners, slots, counts

    def assign(self, ids, tables, group=None, *, method="exact"):
        if method == "hash":
            from .replica_hash import assign_replicas

            return assign_replicas(ids, tables, dist.get_rank(group))
        if method != "exact":
            raise ValueError("replica assignment must be exact or hash")
        owners, slots, copies = tables
        expert_count = len(self.locations)
        local_counts = torch.bincount(ids.flatten().long(), minlength=expert_count)
        counts = [torch.empty_like(local_counts) for _ in range(self.world_size)]
        dist.all_gather(counts, local_counts, group=group)
        rank = dist.get_rank(group)
        before = torch.stack(counts).cumsum(0)[rank] - local_counts
        positions = (
            stable_indices(ids.contiguous().int(), expert_count).long()
            - ids.long() * ids.shape[0]
        )
        ordinal = positions + before[ids.long()]
        which = ordinal % copies[ids.long()]
        return owners[ids.long(), which], slots[ids.long(), which]

    def copy_weights(self, gate_up, down, group=None):
        rank = dist.get_rank(group)
        gate = gate_up.new_zeros((self.slots_per_rank, *gate_up.shape[1:]))
        output = down.new_zeros((self.slots_per_rank, *down.shape[1:]))
        gate[: self.experts_per_rank].copy_(gate_up)
        output[: self.experts_per_rank].copy_(down)
        for locations in self.locations:
            if len(locations) == 1:
                continue
            home, home_slot = locations[0]
            # Global source rank is explicit when a process group is supplied.
            src = dist.get_global_rank(group, home) if group is not None else home
            a = (
                gate_up[home_slot].clone()
                if rank == home
                else torch.empty_like(gate_up[0])
            )
            b = down[home_slot].clone() if rank == home else torch.empty_like(down[0])
            dist.broadcast(a, src=src, group=group)
            dist.broadcast(b, src=src, group=group)
            for owner, slot in locations[1:]:
                if owner == rank:
                    gate[slot].copy_(a)
                    output[slot].copy_(b)
        return gate, output
