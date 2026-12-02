"""Stable expert-slot indices with linear workspace and three parallel GPU passes.

Unlike the matrix-prefix diagnostic, scratch storage is O(assignments + experts
* tiles). Each tile counts experts independently; a small scan of tile counts
then supplies the global offsets. Runtime work is O(assignments * experts).
The expert count is a compile-time constant, not a token-by-token TRT loop.
"""

import torch

_OPS = {}


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def local_prefix(
        ids,
        positions,
        counts,
        N: tl.constexpr,
        E: tl.constexpr,
        TILES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile, expert = tl.program_id(0), tl.program_id(1)
        i = tile * BLOCK + tl.arange(0, BLOCK)
        selected = (i < N) & (tl.load(ids + i, i < N, other=-1) == expert)
        prefix = tl.cumsum(selected.to(tl.int32), 0) - 1
        tl.store(positions + i, prefix, selected)
        count = tl.sum(selected.to(tl.int32), 0)
        tl.store(counts + expert * TILES + tile, count)

    @triton.jit
    def tile_prefix(counts, offsets, TILES: tl.constexpr, BLOCK: tl.constexpr):
        expert = tl.program_id(0)
        tile = tl.arange(0, BLOCK)
        count = tl.load(counts + expert * TILES + tile, tile < TILES, other=0)
        tl.store(
            offsets + expert * TILES + tile, tl.cumsum(count, 0) - count, tile < TILES
        )

    @triton.jit
    def finish(
        ids,
        positions,
        offsets,
        out,
        N: tl.constexpr,
        CAP: tl.constexpr,
        TILES: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        expert = tl.load(ids + i, i < N, other=0)
        local = tl.load(positions + i, i < N, other=0)
        offset = tl.load(offsets + expert * TILES + i // TILE_SIZE, i < N, other=0)
        tl.store(out + i, expert * CAP + local + offset, i < N)

    return triton, local_prefix, tile_prefix, finish


_KERNELS = None


def stable_indices(ids, num_experts, tile_size=512):
    """Return int32 expert-buffer indices for unique top-k experts per token.

    The caller must supply valid expert IDs in [0, num_experts). The router's
    top-k guarantees no repeated expert within one token, so capacity=tokens
    is dropless. Supported shapes use at most 8192 scan tiles.
    """
    if (
        not ids.is_cuda
        or ids.dtype != torch.int32
        or ids.ndim != 2
        or not ids.is_contiguous()
    ):
        raise ValueError("expected contiguous CUDA int32 [tokens, top_k] IDs")
    if num_experts <= 0 or ids.shape[1] > num_experts or ids.shape[1] < 1:
        raise ValueError("invalid expert count or top-k")
    if ids.shape[0] * num_experts >= 2**31:
        raise ValueError("routing indices exceed int32")
    if tile_size not in (256, 512, 1024):
        raise ValueError("tile_size must be 256, 512, or 1024")
    out = torch.empty_like(ids)
    if ids.numel() == 0:
        return out
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _kernels()
    triton, local, scan, finish = _KERNELS
    n, capacity = ids.numel(), ids.shape[0]
    tiles = triton.cdiv(n, tile_size)
    if tiles > 8192:
        raise ValueError(
            "shape exceeds the bounded tile-count scan; increase tile_size or chunk inputs"
        )
    positions = torch.empty_like(ids)
    counts = torch.empty((num_experts, tiles), dtype=torch.int32, device=ids.device)
    offsets = torch.empty_like(counts)
    with torch.cuda.device(ids.device):
        local[(tiles, num_experts)](
            ids, positions, counts, n, num_experts, tiles, tile_size
        )
        scan[(num_experts,)](counts, offsets, tiles, triton.next_power_of_2(tiles))
        finish[(triton.cdiv(n, 256),)](
            ids, positions, offsets, out, n, capacity, tiles, tile_size, 256
        )
    return out


def register_scalable_routing(num_experts, *, register_qdp=False):
    """Register a real GPU eager implementation; QDP registration is opt-in."""
    name = f"qwen_moe_lab::stable_route_e{num_experts}"
    if name not in _OPS:

        @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
        def op(ids: torch.Tensor) -> torch.Tensor:
            return stable_indices(ids, num_experts)

        @op.register_fake
        def fake(ids):
            return torch.empty_like(ids)

        _OPS[name] = [op, False]
    if register_qdp and not _OPS[name][1]:
        from typing import List, Tuple
        import tensorrt.plugin as trtp
        from torch_tensorrt.dynamo.conversion.plugins import custom_op

        custom_op(name, supports_dynamic_shapes=False, use_aot_if_available=False)

        def supported_types(ids, outputs):
            combination = trtp.AutoTuneCombination()
            combination.pos([0, 1], "INT32", "LINEAR")
            return [combination]

        supported_types.__annotations__ = {
            "ids": trtp.TensorDesc,
            "outputs": Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(supported_types)
        _OPS[name][1] = True
    return _OPS[name][0]


def install_scalable_routing(wrapper, *, register_qdp=True):
    wrapper.routing_backend = "indexed"
    wrapper.routing_index_op = register_scalable_routing(
        wrapper.num_experts, register_qdp=register_qdp
    )
    return wrapper
