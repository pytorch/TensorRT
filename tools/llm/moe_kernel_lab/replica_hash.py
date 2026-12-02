"""One-pass deterministic assignment to replica copies without count exchange.

Balance is approximate, unlike the exact global-ordinal round robin. The hash
mixes the global token position and logical expert ID, avoiding the obvious
correlation between a periodic router pattern and a power-of-two copy count.
This never changes the logical expert or its probability.
"""

import torch

_KERNEL = None


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def assign(
        ids,
        owner_table,
        slot_table,
        copies,
        owners,
        slots,
        N: tl.constexpr,
        TOPK: tl.constexpr,
        TOKEN_OFFSET: tl.constexpr,
        TABLE_WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        expert = tl.load(ids + i, i < N, other=0).to(tl.int32)
        token = (TOKEN_OFFSET + i // TOPK).to(tl.uint32)
        value = token ^ (expert.to(tl.uint32) * 0x9E3779B9)
        value = (value ^ (value >> 16)) * 0x85EBCA6B
        value = (value ^ (value >> 13)) * 0xC2B2AE35
        value = value ^ (value >> 16)
        count = tl.load(copies + expert).to(tl.uint32)
        choice = value % count
        offset = expert * TABLE_WIDTH + choice
        owner = tl.load(owner_table + offset)
        slot = tl.load(slot_table + offset)
        tl.store(owners + i, owner, i < N)
        tl.store(slots + i, slot, i < N)

    return triton, assign


def assign_replicas(ids, tables, rank):
    if not ids.is_cuda or not ids.is_contiguous() or ids.ndim != 2:
        raise ValueError("replica hash expects contiguous CUDA IDs [tokens,top_k]")
    if (rank + 1) * ids.shape[0] >= 2**32:
        raise ValueError("global token positions exceed the uint32 hash domain")
    owner_table, slot_table, copies = tables
    owners = torch.empty_like(ids, dtype=torch.long)
    slots = torch.empty_like(owners)
    if not ids.numel():
        return owners, slots
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _kernel()
    triton, kernel = _KERNEL
    with torch.cuda.device(ids.device):
        kernel[(triton.cdiv(ids.numel(), 256),)](
            ids,
            owner_table,
            slot_table,
            copies,
            owners,
            slots,
            ids.numel(),
            ids.shape[1],
            rank * ids.shape[0],
            owner_table.shape[1],
            256,
        )
    return owners, slots
