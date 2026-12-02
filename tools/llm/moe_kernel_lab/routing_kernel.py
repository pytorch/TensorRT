"""Parallel stable expert-slot assignment as a CUDA AOT QDP plugin.

The eager path is a PyTorch reference. The serialized TRT engine launches the
CUDA prefix kernel; GPU tests compare that result against the reference.
"""

from pathlib import Path
from typing import List, Tuple

import torch
from torch.nn import functional as F

_REGISTERED = set()


def register_routing_kernel(num_experts):
    import tensorrt.plugin as trtp
    import torch_tensorrt.kernels as ttk

    name = f"qwen_moe_lab::route_indices_i32_e{num_experts}"
    if name not in _REGISTERED:

        def eager(ids):
            flat = ids.reshape(-1)
            counts = F.one_hot(flat.to(torch.int64), num_experts).cumsum(0) - 1
            positions = counts.gather(1, flat[:, None].to(torch.int64)).squeeze(1)
            return (flat * ids.shape[0] + positions).reshape_as(ids).to(torch.int32)

        def launch(inputs, outputs, tactic):
            params = trtp.KernelLaunchParams()
            params.grid_x = num_experts
            params.block_x = 256
            extras = trtp.SymIntExprs(2)
            extras[0] = trtp.SymInt32(inputs[0].shape_expr.numel())
            extras[1] = trtp.SymInt32(inputs[0].shape_expr[0])
            return params, extras

        ttk.cuda_kernel_op(
            name,
            ttk.KernelSpec(
                kernel_source=Path(__file__).with_name("route_indices.cu").read_text(),
                kernel_name="qwen_route_indices",
                inputs=[ttk.InputDecl("ids", dtype=torch.int32)],
                outputs=[ttk.OutputDecl("indices", shape=ttk.SameAs("ids"))],
                extras=[ttk.Numel("ids"), ttk.DimSize("ids", 0)],
                geometry=ttk.Custom(launch),
            ),
            eager_fn=eager,
            supports_dynamic_shapes=False,
        )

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
        _REGISTERED.add(name)
    return getattr(torch.ops.qwen_moe_lab, name.split("::")[1]).default


def install_cuda_routing(wrapper):
    wrapper.routing_backend = "indexed"
    wrapper.routing_index_op = register_routing_kernel(wrapper.num_experts)
    return wrapper
