# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Any, Optional, Sequence

import torch
from torch._dynamo.guards import GuardBuilder, install_guard
from torch._dynamo.source import (
    RandomValueSource,
    is_from_unspecialized_nn_module_source,
)

logger = logging.getLogger(__name__)

# Identity ops that produce an alias / copy of their single input.
# Removing them before folding means .item() nodes will see placeholder/get_attr directly.
#
# NOTE: ``"to"`` is intentionally excluded here. ``Tensor.to(dtype=...)`` (or
# ``device=...``) is not an identity — stripping it silently drops dtype casts
# such as the ``softmax(..., dtype=fp32).to(bf16)`` pattern used in HuggingFace
# attention, leaving fp32 softmax feeding a bf16 matmul and triggering a
# ``Float vs BFloat16`` mismatch at AOT meta-bmm dispatch.
_IDENTITY_METHODS = frozenset({"clone", "contiguous", "detach"})
# Marks the copies region capture makes of inputs that share storage.
_REGION_COPY_KEY = "torch_tensorrt_region_alias_copy"
_IDENTITY_FUNCTIONS = frozenset(
    {
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.contiguous.default,
    }
)


def _remove_identity_ops(gm: torch.fx.GraphModule) -> bool:
    """Replace identity op nodes with their single input, in-place.

    Returns True if any nodes were removed.
    """
    modified = False
    for node in list(gm.graph.nodes):
        is_identity = (
            node.op == "call_method" and node.target in _IDENTITY_METHODS
        ) or (node.op == "call_function" and node.target in _IDENTITY_FUNCTIONS)
        if not is_identity:
            continue
        if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node):
            continue
        if node.meta.get("custom", {}).get(_REGION_COPY_KEY):
            # A region may not read two tensors that share storage: keep the
            # copy that capture made for it.
            continue
        node.replace_all_uses_with(node.args[0])
        gm.graph.erase_node(node)
        modified = True
    return modified


def _get_actual_tensor(
    origin: torch.fx.Node,
    gm: torch.fx.GraphModule,
    sample_inputs: Optional[Sequence[Any]],
    placeholder_index: dict[int, int],
) -> Optional[torch.Tensor]:
    """Return the actual (non-fake) tensor for a placeholder or get_attr node."""
    from torch._subclasses.fake_tensor import FakeTensor

    if origin.op == "get_attr":
        try:
            obj = gm
            for part in origin.target.split("."):
                obj = getattr(obj, part)
            if isinstance(obj, FakeTensor):
                return None
            return obj if isinstance(obj, torch.Tensor) else None
        except AttributeError:
            return None

    if origin.op == "placeholder":
        # Try grapharg.example first (torch.compile path with FakeTensor inputs).
        ga = origin.meta.get("grapharg", None)
        if ga is not None:
            try:
                example = ga.example  # TensorWeakRef → actual tensor
                if isinstance(example, torch.Tensor) and not isinstance(
                    example, FakeTensor
                ):
                    return example
            except Exception:
                pass

        # Fall back to positional sample_inputs (dynamo.compile or real-tensor path).
        if sample_inputs is not None:
            idx = placeholder_index.get(id(origin))
            if idx is not None and idx < len(sample_inputs):
                val = sample_inputs[idx]
                if isinstance(val, torch.Tensor) and not isinstance(val, FakeTensor):
                    return val

    return None


def fold_get_attr_item_calls(
    gm: torch.fx.GraphModule,
    sample_inputs: Optional[Sequence[Any]] = None,
) -> torch.fx.GraphModule:
    """Fold ``<param>.item()`` patterns into Python scalars before AOT tracing.

    ``aot_export_joint_simple`` re-traces the graph with FakeTensors and raises
    ``DataDependentOutputException`` on any ``.item()`` call — even for scalar
    model parameters such as ``variance_epsilon``, ``scaling``, or ``norm_type``
    that are genuinely constant at inference time.

    In ``torch.compile`` graphs all parameters are lifted as **placeholder**
    inputs, so we look up their actual values via ``grapharg.example`` (a weakref
    to the real tensor kept by dynamo).  In ``torch_tensorrt.dynamo.compile``
    graphs they appear as ``get_attr`` nodes and are resolved directly from the
    module.

    A Python float that changes between calls also comes as a placeholder with
    ``.item()``. It is folded with a guard, so PyTorch compiles again for a new value.
    With ``fullgraph=True`` or ``capture_scalar_outputs=True``, random numbers and
    tensors come here too. Tracing does not raise then, but some converters still need
    the number to build the engine. A random number cannot have a guard, so it is not
    folded. A tensor is folded without a guard, because that would read it before each
    call: its value is a constant of the graph.

    Identity ops (clone, detach, contiguous, alias) that dynamo may insert between
    the parameter and the ``.item()`` call are removed first so the fold step sees
    placeholder/get_attr directly.
    """
    # Strip identity ops so .item() inputs point directly at placeholder/get_attr.
    _remove_identity_ops(gm)

    # Build placeholder → positional index map (for sample_inputs fallback).
    placeholder_index: dict[int, int] = {}
    ph_idx = 0
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            placeholder_index[id(node)] = ph_idx
            ph_idx += 1

    modified = False
    for node in list(gm.graph.nodes):
        if node.op != "call_method" or node.target != "item":
            continue
        if len(node.args) != 1:
            continue
        src = node.args[0]
        if src.op not in ("placeholder", "get_attr"):
            continue
        ga = src.meta.get("grapharg")
        if ga and isinstance(ga.source, RandomValueSource):
            continue

        val = _get_actual_tensor(src, gm, sample_inputs, placeholder_index)
        if val is None or val.numel() != 1:
            continue

        scalar = val.item()
        logger.debug(
            f"fold_get_attr_item_calls: folding {node.name} "
            f"({src.name}.item()) → {scalar}"
        )

        replaced = False
        for user in list(node.users):
            before = (user.args, user.kwargs)
            user.args = _replace_in_args(user.args, node, scalar)
            # Lists in kwargs keep the node: the build fails and PyTorch runs the graph
            user.kwargs = {
                k: scalar if v is node else v for k, v in user.kwargs.items()
            }
            replaced |= (user.args, user.kwargs) != before

        if ga and replaced:
            if not ga.is_tensor:
                install_guard(ga.source.make_guard(GuardBuilder.CONSTANT_MATCH))
            elif not is_from_unspecialized_nn_module_source(ga.source):
                logger.warning(
                    f"{src.name}.item() is now the constant {scalar}. If this tensor "
                    "changes, the output is wrong: use it without .item()."
                )

        gm.graph.erase_node(node)
        modified = True

    if modified:
        gm.graph.lint()
        gm.recompile()

    return gm


def _replace_in_args(args: Any, target_node: Any, replacement: Any) -> Any:
    """Recursively replace *target_node* with *replacement* inside args."""
    if isinstance(args, tuple):
        return tuple(_replace_in_args(a, target_node, replacement) for a in args)
    if isinstance(args, list):
        return [_replace_in_args(a, target_node, replacement) for a in args]
    if args is target_node:
        return replacement
    return args
