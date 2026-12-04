"""Template: fuse ``relu(x) * 2 + 1`` into one Triton kernel inside the TRT engine.

Copy this file per candidate, rename ``OP_NAMESPACE``/``OP_NAME`` to something
unique, replace the kernel, ``meta_fn``/``eager_fn`` and the pattern matcher,
then evaluate it in a fresh process with ``SKILL_DIR`` set to the absolute
path of the directory containing ``SKILL.md``::

    /absolute/path/to/env/bin/python \\
        "$SKILL_DIR/scripts/evaluate_candidate.py" \\
        ... --candidate path/to/this_file.py

Importing this module registers the custom op, its TensorRT AOT QDP plugin and
converter (``triton_op``) and a targeted post-lowering pass. Both registrations
are process-global, which is why every candidate runs in its own process.

This template covers one fp32 input, one output of the same shape, and a 1-D
grid over ``numel``. When adapting it:

- one ``signature`` per registration: for fp16/bf16 register another op (new
  name, ``*fp16``/``*bf16`` pointers) and have the pass check the dtype;
- for more inputs, list their pointers before any scalar and output in
  ``signature`` and in the kernel parameters, and extend ``meta_fn``/``eager_fn``;
- for reductions or row-wise kernels (norms, softmax), make the grid and
  ``extra_args_fn`` follow rows and the reduced length, not ``numel``, and
  check every shape in the profile against the block size.
"""

from __future__ import annotations

import tensorrt.plugin as trtp
import torch
import torch_tensorrt.kernels as ttk
import triton
import triton.language as tl
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import (
    _aten_lowering_pass,
)

OP_NAMESPACE = "agent_candidate"
OP_NAME = "relu_scale_shift_v1"
BLOCK_SIZE = 256
NUM_WARPS = 4
SCALE = 2.0
SHIFT = 1.0


@triton.jit  # type: ignore[misc, unused-ignore]
def _relu_scale_shift_kernel(  # type: ignore[no-untyped-def]
    x_ptr, n_elements, y_ptr, BLOCK_SIZE: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.maximum(x, 0.0) * 2.0 + 1.0
    tl.store(y_ptr + offsets, y, mask=mask)


def _meta(x: torch.Tensor) -> torch.Tensor:
    # `_eager` materializes `x.contiguous()` and allocates a contiguous output.
    # Report that layout here too so fake/custom-op metadata matches execution.
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _eager(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)
    _relu_scale_shift_kernel[grid](
        x, x.numel(), y, BLOCK_SIZE=BLOCK_SIZE, num_warps=NUM_WARPS
    )
    return y


ttk.triton_op(
    f"{OP_NAMESPACE}::{OP_NAME}",
    kernel=_relu_scale_shift_kernel,
    signature={"x_ptr": "*fp32", "n_elements": "i32", "y_ptr": "*fp32"},
    constexprs={"BLOCK_SIZE": BLOCK_SIZE},
    grid=lambda inputs, outputs: (trtp.cdiv(inputs[0].shape_expr.numel(), BLOCK_SIZE),),
    meta_fn=_meta,
    extra_args_fn=lambda inputs, outputs: [trtp.SymInt32(inputs[0].shape_expr.numel())],
    eager_fn=_eager,
    num_warps=NUM_WARPS,
)

FUSED_OP = getattr(getattr(torch.ops, OP_NAMESPACE), OP_NAME).default


def _single_user(node: torch.fx.Node) -> torch.fx.Node | None:
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _is_scalar_op(
    node: torch.fx.Node | None, target: object, source: torch.fx.Node, value: float
) -> bool:
    return (
        node is not None
        and node.op == "call_function"
        and node.target == target
        and len(node.args) == 2
        and node.args[0] is source
        and isinstance(node.args[1], (int, float))
        and float(node.args[1]) == value
        and not node.kwargs
    )


def _is_fp32(node: torch.fx.Node) -> bool:
    val = node.meta.get("val")
    return isinstance(val, torch.Tensor) and val.dtype == torch.float32


@_aten_lowering_pass  # type: ignore[misc, arg-type, unused-ignore]
def fuse_relu_scale_shift(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Replace exactly ``add(mul(relu(x), 2), 1)`` on fp32 tensors."""
    changed = False
    for relu in list(gm.graph.nodes):
        if relu.op != "call_function" or relu.target != torch.ops.aten.relu.default:
            continue
        if not _is_fp32(relu.args[0]):
            continue
        mul = _single_user(relu)
        if mul is None or not _is_scalar_op(
            mul, torch.ops.aten.mul.Tensor, relu, SCALE
        ):
            continue
        add = _single_user(mul)
        if add is None or not _is_scalar_op(add, torch.ops.aten.add.Tensor, mul, SHIFT):
            continue
        with gm.graph.inserting_before(add):
            fused = gm.graph.call_function(FUSED_OP, (relu.args[0],))
        fused.meta.update(add.meta)
        add.replace_all_uses_with(fused)
        for node in (add, mul, relu):
            gm.graph.erase_node(node)
        changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm
