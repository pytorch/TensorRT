"""cuTile candidate: flat arrays, compile-time width and tile size."""

import cuda.tile as ct


@ct.kernel
def qwen_silu_mul(x, y, width: ct.Constant[int], tile_size: ct.Constant[int]):
    index = ct.bid(0) * tile_size + ct.arange(tile_size, dtype=ct.int32)
    row = index // width
    column = index % width
    gate = ct.gather(x, row * (2 * width) + column).astype(ct.float32)
    up = ct.gather(x, row * (2 * width) + width + column).astype(ct.float32)
    # Match the materialized low-precision SiLU result before multiplying.
    activated = (gate / (1.0 + ct.exp(-gate))).astype(x.dtype).astype(ct.float32)
    ct.scatter(y, index, (activated * up).astype(y.dtype))


def silu_mul_eager(gate_up):
    """Reuse the rounding-preserving kernel for compact grouped-GEMM rows."""
    import torch

    if gate_up.ndim != 2 or gate_up.shape[1] % 2 or not gate_up.is_contiguous():
        raise ValueError("expected contiguous [rows, 2 * intermediate] gate/up")
    if not gate_up.is_cuda or gate_up.dtype != torch.bfloat16:
        raise ValueError("compact cuTile activation currently requires CUDA BF16")
    width = gate_up.shape[1] // 2
    output = gate_up.new_empty((gate_up.shape[0], width))
    if output.numel():
        with torch.cuda.device(gate_up.device):
            ct.launch(
                torch.cuda.current_stream(gate_up.device),
                ((output.numel() + 255) // 256,), qwen_silu_mul,
                (gate_up.flatten(), output.flatten(), width, 256),
            )
    return output
