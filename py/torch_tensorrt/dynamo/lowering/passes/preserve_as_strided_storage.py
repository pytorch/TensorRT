# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
from torch.fx import GraphModule, Node
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion.impl.slice.ops import as_strided_gather_indices


def _can_lower(node: Node) -> bool:
    source, size, stride = node.args[:3]
    if not isinstance(source, Node):
        return False
    storage_root = source
    while (
        isinstance(storage_root.target, torch._ops.OpOverload)
        and any(r.alias_info is not None for r in storage_root.target._schema.returns)
        and storage_root.args
        and isinstance(storage_root.args[0], Node)
    ):
        storage_root = storage_root.args[0]
    # The layout of the caller's backing storage can vary across invocations.
    # A contiguous clone allocates storage with the layout known to the graph.
    if (
        storage_root.target is not torch.ops.aten.clone.default
        or storage_root.kwargs.get("memory_format") is not torch.contiguous_format
    ):
        return False

    val = source.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return False
    offset = val.storage_offset()
    requested = (
        node.args[3] if len(node.args) > 3 else node.kwargs.get("storage_offset")
    )
    requested = offset if requested is None else requested
    if not all(
        isinstance(x, int)
        for x in (*val.shape, *val.stride(), *size, *stride, offset, requested)
    ):
        return False
    return (
        as_strided_gather_indices(
            tuple(val.shape),
            size,
            stride,
            requested,
            None if val.is_contiguous() and offset == 0 else val.stride(),
            offset,
        )
        is not None
    )


def preserve_as_strided_storage(
    gm: GraphModule, settings: CompilationSettings
) -> GraphModule:
    for node in gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.as_strided.default
    ):
        if _can_lower(node):
            continue
        # Fallback must also keep the tensor's producers in PyTorch: an engine
        # boundary would expose the view's elements in a new backing allocation.
        todo = [node]
        while todo:
            producer = todo.pop()
            if producer.op not in ("call_function", "call_method", "call_module"):
                continue
            if not producer.meta.get("_trt_preserve_as_strided_storage"):
                producer.meta["_trt_preserve_as_strided_storage"] = True
                todo.extend(producer.all_input_nodes)
    return gm
