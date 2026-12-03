# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import math
from typing import cast

import tensorrt as trt
import torch
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes.collapse_high_rank_permutes import (
    _chains,
    _reshaped_clones,
    _set_vals,
    _static_sizes,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)
from torch_tensorrt.dynamo.partitioning.common import node_in_torch_executed_module

logger = logging.getLogger(__name__)

aten = torch.ops.aten

# The types measured to build and match eager after the rewrite. The expand converter
# accepts more, but TensorRT fails to build an int8 or float8 expand, for example.
_EXPANDABLE = {
    torch.bool,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
}


def collapse_high_rank_expands(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Run unsqueeze, expand, reshape chains over more than 8 dims on 3.

    Part of ``collapse_high_rank_permutes``: a permute over more than 8 dims can feed
    such a chain, and both rewrites are needed to run it in TensorRT.

    Newer Qwen2-VL image patches add a dimension to an 8-D tensor and expand only that
    dimension. TensorRT tensors have at most 8 dimensions, so each such chain ran in
    PyTorch and split the graph. A chain whose repeated tensor has a static shape and a
    type TensorRT can expand, and whose unsqueeze only the expand reads, is rewritten on
    3 dims (see ``_rewrite_expand``). All chains are left as they are when
    ``torch_executed_ops`` lists the unsqueeze, the expand, a clone or a reshape. So is
    a chain whose unsqueeze, expand, clone or reader ``torch_executed_modules`` keeps in
    PyTorch.
    """
    if not settings.collapse_high_rank_permutes:
        return gm
    count = 0
    # The last one first: each rewrite can leave a reshape as the only reader of the
    # expand before it.
    for node in reversed(
        _chains(gm, settings, aten.unsqueeze.default, aten.expand.default)
    ):
        count += _rewrite_expand(gm, node, settings)
    if count:
        gm = clean_up_graph_after_modifications(gm)
        logger.debug(f"Rewrote {count} expand(s) of more than 8 dims")
    return gm


def _rewrite_expand(
    gm: torch.fx.GraphModule,
    unsqueeze: torch.fx.Node,
    settings: CompilationSettings,
) -> bool:
    """Run ``unsqueeze(d)`` and an expand of dim d alone on 3 dims.

    In row-major order the result repeats each block of the dims from d on, so
    reshaping the input to (A, 1, B) and expanding that to (A, k, B) gives the same
    values, where A is the size of the dims before d and B the size of the rest.
    The data must have a type TensorRT can expand. Each op that reads the result must
    have a static shape of at most 8 dims, and ``torch_executed_modules`` must not
    keep the expand, a clone or such an op in PyTorch. Otherwise the expanded tensor
    instead of the input would cross an engine boundary.
    """
    if len(unsqueeze.users) != 1:
        return False
    expand = next(iter(unsqueeze.users))
    if expand.target != aten.expand.default:
        return False
    # The unsqueeze's own value, since its input may get one only after all passes.
    shape, out = _static_sizes(unsqueeze), _static_sizes(expand)
    clones = _reshaped_clones(expand)
    # TensorRT reads a 0 in a reshape shape as "keep this input dim".
    if shape is None or out is None or 0 in out or clones is None:
        return False
    if unsqueeze.meta["val"].dtype not in _EXPANDABLE:
        return False
    readers = [u for n in [expand, *clones] for u in n.users if u not in clones]
    if any(
        _static_sizes(r) is None or r.meta["val"].ndim > trt.Dims.MAX_DIMS
        for r in readers
    ) or any(
        node_in_torch_executed_module(n, settings.torch_executed_modules)
        for n in [expand, *clones, *readers]
    ):
        return False
    dim = cast(int, unsqueeze.args[1]) % len(shape)
    sizes = shape[:dim] + shape[dim + 1 :]
    if out[:dim] + out[dim + 1 :] != sizes:
        return False

    outer, inner = math.prod(sizes[:dim]), math.prod(sizes[dim:])
    with gm.graph.inserting_before(expand):
        reshape = gm.graph.call_function(
            aten._reshape_copy.default, (unsqueeze.args[0], [outer, 1, inner])
        )
    reshape.meta.update(unsqueeze.meta)
    expand.args = (reshape, [outer, out[dim], inner])
    _set_vals([reshape, expand, *clones], unsqueeze.meta["val"])
    # Erase the unsqueeze now, so it no longer counts as a reader of an expand or
    # permute before it.
    gm.graph.erase_node(unsqueeze)
    return True
