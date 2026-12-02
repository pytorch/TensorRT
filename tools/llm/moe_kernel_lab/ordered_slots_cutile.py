"""Fuse BF16 expert-output weighting, sentinel masking and slot restoration.

Uses the existing grouped GEMMs and the separately validated cuTile SiLU/mul.
Only the local expert implementation changes; native collective layout and
reference top-k summation stay identical. Invalid sentinel GEMM rows are never
loaded by the finalizer. Experimental inference path; not a new GEMM kernel.
"""

import cuda.tile as ct
import torch
from torch.nn import functional as F

from .silu_mul_cutile import silu_mul_eager


@ct.kernel
def finish_slots(
    outputs,
    ids,
    permutation,
    scales,
    restored,
    width: ct.Constant[int],
    local: ct.Constant[int],
    tile_size: ct.Constant[int],
):
    index = ct.bid(0) * tile_size + ct.arange(tile_size, dtype=ct.int32)
    row = index // width
    column = index % width
    original = ct.gather(permutation, row)
    owned = ct.gather(ids, row) < local
    value = ct.gather(outputs, index, mask=owned, padding_value=0).astype(ct.float32)
    scale = ct.gather(scales, original).astype(ct.float32)
    weighted = (value * scale).astype(restored.dtype)
    ct.scatter(
        restored,
        original * width + column,
        weighted,
        mask=index < permutation.shape[0] * width,
    )


def weighted_slots_cutile(hidden, ids, weights, gate_up, down, offset):
    local = gate_up.shape[0]
    local_ids = ids.long() - offset
    local_ids = torch.where((local_ids >= 0) & (local_ids < local), local_ids, local)
    sorted_ids, permutation = torch.sort(local_ids.flatten())
    selected = hidden[permutation // ids.shape[1]]
    counts = torch.histc(sorted_ids.int(), bins=local, min=-0.5, max=local - 0.5)
    offsets = counts.cumsum(0, dtype=torch.int32)
    projected = F.grouped_mm(selected, gate_up.transpose(-2, -1), offs=offsets)
    activated = silu_mul_eager(projected)
    outputs = F.grouped_mm(activated, down.transpose(-2, -1), offs=offsets)
    restored = torch.empty_like(outputs)
    with torch.cuda.device(hidden.device):
        ct.launch(
            torch.cuda.current_stream(hidden.device),
            ((restored.numel() + 255) // 256,),
            finish_slots,
            (
                outputs.flatten(),
                sorted_ids,
                permutation,
                weights.flatten(),
                restored.flatten(),
                hidden.shape[1],
                local,
                256,
            ),
        )
    return restored.reshape(*ids.shape, hidden.shape[-1])
