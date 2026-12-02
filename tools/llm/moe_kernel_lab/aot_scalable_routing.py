"""Three-pass stable CUDA routing, embedded as AOT QDP kernels in TensorRT.

The eager implementation uses the independently tested Triton passes. TensorRT
executes the CUDA source with no Python callback at runtime. Registration and
compilation still require Python. Static shapes and valid, unique top-k IDs
follow the same contract as scalable_routing.stable_indices.
"""

from pathlib import Path
from typing import List, Tuple

import torch

from . import scalable_routing

_REGISTERED = {}


def register_aot_scalable_routing(experts, *, histogram=False):
    key = (experts, histogram)
    if key in _REGISTERED:
        return _REGISTERED[key]
    if experts < 1:
        raise ValueError("positive expert count required")
    if histogram and experts > 1024:
        raise ValueError("histogram routing supports at most 1024 experts")
    import tensorrt.plugin as trtp
    import torch_tensorrt.kernels as ttk

    source = (
        f"#define ROUTE_EXPERTS {experts}\n"
        + Path(__file__).with_name("scalable_route.cu").read_text()
    )

    def kernels():
        if scalable_routing._KERNELS is None:
            scalable_routing._KERNELS = scalable_routing._kernels()
        return scalable_routing._KERNELS

    def tiles_meta(ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(ids), torch.empty(
            (experts, (ids.numel() + 255) // 256), device=ids.device, dtype=ids.dtype
        )

    def tiles_eager(ids):
        positions, counts = tiles_meta(ids)
        _, local, _, _ = kernels()
        with torch.cuda.device(ids.device):
            local[(counts.shape[1], experts)](
                ids, positions, counts, ids.numel(), experts, counts.shape[1], 256
            )
        return positions, counts

    def counts_eager(counts):
        triton, _, scan, _ = kernels()
        offsets = torch.empty_like(counts)
        with torch.cuda.device(counts.device):
            scan[(experts,)](
                counts,
                offsets,
                counts.shape[1],
                triton.next_power_of_2(counts.shape[1]),
            )
        return offsets

    def finish_eager(ids, positions, offsets):
        triton, _, _, finish = kernels()
        output = torch.empty_like(ids)
        with torch.cuda.device(ids.device):
            finish[(triton.cdiv(ids.numel(), 256),)](
                ids,
                positions,
                offsets,
                output,
                ids.numel(),
                ids.shape[0],
                offsets.shape[1],
                256,
                256,
            )
        return output

    def tile_launch(inputs, outputs, tactic):
        launch = trtp.KernelLaunchParams()
        launch.block_x = 256
        launch.grid_x = (inputs[0].shape_expr.numel() + 255) // 256
        launch.grid_y = 1 if histogram else experts
        extras = trtp.SymIntExprs(1)
        extras[0] = trtp.SymInt32(inputs[0].shape_expr.numel())
        return launch, extras

    def count_launch(inputs, outputs, tactic):
        launch = trtp.KernelLaunchParams()
        launch.block_x = 256
        launch.grid_x = experts
        extras = trtp.SymIntExprs(1)
        extras[0] = trtp.SymInt32(inputs[0].shape_expr[1])
        return launch, extras

    def all_int32(count):
        combination = trtp.AutoTuneCombination()
        combination.pos(list(range(count)), "INT32", "LINEAR")
        return [combination]

    def tile_types(ids, outputs):
        return all_int32(3)

    def count_types(counts, outputs):
        return all_int32(2)

    def finish_types(ids, positions, offsets, outputs):
        return all_int32(4)

    def register_types(name, function, inputs, outputs):
        function.__annotations__ = {
            **dict.fromkeys(inputs, trtp.TensorDesc),
            "outputs": Tuple[trtp.TensorDesc, trtp.TensorDesc]
            if outputs == 2
            else Tuple[trtp.TensorDesc],
            "return": List[trtp.AutoTuneCombination],
        }
        trtp.autotune(name)(function)

    suffix = "_histogram" if histogram else ""
    names = [
        f"qwen_moe_lab::{stage}_e{experts}{suffix}"
        for stage in ("route_tiles", "route_tile_offsets", "route_finish")
    ]
    ttk.cuda_kernel_op(
        names[0],
        ttk.KernelSpec(
            kernel_source=source,
            kernel_name="route_tiles_histogram" if histogram else "route_tiles",
            inputs=[ttk.InputDecl("ids", dtype=torch.int32)],
            extras=[ttk.Numel("ids")],
            geometry=ttk.Custom(tile_launch),
        ),
        meta_fn=tiles_meta,
        eager_fn=tiles_eager,
        schema="(Tensor ids) -> (Tensor, Tensor)",
        supports_dynamic_shapes=False,
    )
    register_types(names[0], tile_types, ["ids"], 2)
    ttk.cuda_kernel_op(
        names[1],
        ttk.KernelSpec(
            kernel_source=source,
            kernel_name="route_tile_offsets",
            inputs=[ttk.InputDecl("counts", dtype=torch.int32)],
            outputs=[ttk.OutputDecl("offsets", shape=ttk.SameAs("counts"))],
            extras=[ttk.DimSize("counts", 1)],
            geometry=ttk.Custom(count_launch),
        ),
        eager_fn=counts_eager,
        supports_dynamic_shapes=False,
    )
    register_types(names[1], count_types, ["counts"], 1)
    ttk.cuda_kernel_op(
        names[2],
        ttk.KernelSpec(
            kernel_source=source,
            kernel_name="route_finish",
            inputs=[
                ttk.InputDecl(key, dtype=torch.int32)
                for key in ("ids", "positions", "offsets")
            ],
            outputs=[ttk.OutputDecl("output", shape=ttk.SameAs("ids"))],
            extras=[ttk.Numel("ids"), ttk.DimSize("ids", 0)],
            geometry=ttk.Elementwise(block=(256,), layout="flat"),
        ),
        eager_fn=finish_eager,
        supports_dynamic_shapes=False,
    )
    register_types(names[2], finish_types, ["ids", "positions", "offsets"], 1)
    operations = [
        getattr(torch.ops.qwen_moe_lab, name.split("::")[1]).default for name in names
    ]

    def stable(ids):
        if (
            not ids.is_cuda
            or ids.dtype != torch.int32
            or ids.ndim != 2
            or not ids.is_contiguous()
        ):
            raise ValueError("expected contiguous int32 [tokens,top_k] IDs")
        if ids.shape[0] * experts >= 2**31 or not 1 <= ids.shape[1] <= experts:
            raise ValueError("invalid shape or int32 index overflow")
        if not ids.numel():
            return torch.empty_like(ids)
        if (ids.numel() + 255) // 256 > 8192:
            raise ValueError("shape exceeds 8192 scan tiles")
        positions, counts = operations[0](ids)
        offsets = operations[1](counts)
        return operations[2](ids, positions, offsets)

    _REGISTERED[key] = stable
    return stable


def install_aot_scalable_routing(wrapper, *, histogram=False):
    wrapper.routing_backend = "indexed"
    wrapper.routing_index_op = register_aot_scalable_routing(
        wrapper.num_experts, histogram=histogram
    )
    return wrapper
