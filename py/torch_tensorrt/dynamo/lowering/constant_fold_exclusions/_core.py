# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import functools
from typing import Callable, Collection, Dict, Iterable, Set, Tuple

import torch

CONSTANT_FOLD_EXCLUSION_META_KEY = "_torch_tensorrt_constant_fold_exclusions"
# skip_folding_large_broadcasts is a setting rather than a rule, so its marks have
# their own key and never mix with rule IDs.
LARGE_BROADCAST_META_KEY = "_torch_tensorrt_large_broadcast"

ConstantFoldExclusionRule = Callable[[torch.fx.Node], Iterable[torch.fx.Node]]
_CONSTANT_FOLD_EXCLUSION_RULES: dict[str, ConstantFoldExclusionRule] = {}


def _mark_constant_fold_exclusion(nodes: Iterable[torch.fx.Node], rule_id: str) -> None:
    """Record which rule wants ``nodes`` kept out of constant folding.

    The marks carry their rule ID rather than a bare flag so the exclusion pass
    can revoke the ones belonging to disabled rules.
    """
    for node in nodes:
        node.meta.setdefault(CONSTANT_FOLD_EXCLUSION_META_KEY, set()).add(rule_id)


def register_constant_fold_exclusion_rule(
    rule_id: str,
) -> Callable[[ConstantFoldExclusionRule], ConstantFoldExclusionRule]:
    """Register a named rule that selects FX nodes to exclude from folding.

    This extension point is intended for Torch-TensorRT lowering
    implementations. Compilation users do not need to register rules: all
    predefined rules are enabled by default and can be disabled by rule ID in
    ``CompilationSettings``. Rules must be registered during module
    initialization, before compilation begins.
    """
    if not isinstance(rule_id, str) or not rule_id:
        raise ValueError("A constant-fold exclusion rule ID must be a non-empty string")

    def register(rule: ConstantFoldExclusionRule) -> ConstantFoldExclusionRule:
        if rule_id in _CONSTANT_FOLD_EXCLUSION_RULES:
            raise ValueError(
                f"Constant-fold exclusion rule {rule_id!r} is already registered"
            )

        _CONSTANT_FOLD_EXCLUSION_RULES[rule_id] = rule
        return rule

    return register


def unregister_constant_fold_exclusion_rule(rule_id: str) -> None:
    """Unregister a rule during teardown when no lowering pass is running."""
    if rule_id not in _CONSTANT_FOLD_EXCLUSION_RULES:
        raise ValueError(f"Constant-fold exclusion rule {rule_id!r} is not registered")

    del _CONSTANT_FOLD_EXCLUSION_RULES[rule_id]


def validate_disabled_constant_fold_exclusions(
    rule_ids: Collection[str],
) -> set[str]:
    """Validate disabled rule IDs and return them as a set."""
    if isinstance(rule_ids, str):
        raise TypeError(
            "disabled_constant_fold_exclusions must be a collection of rule IDs, "
            "not a single string"
        )

    disabled_rule_ids = set(rule_ids)
    unknown_rule_ids = disabled_rule_ids - _CONSTANT_FOLD_EXCLUSION_RULES.keys()
    if unknown_rule_ids:
        available_rule_ids = ", ".join(sorted(_CONSTANT_FOLD_EXCLUSION_RULES))
        raise ValueError(
            "Unknown constant-fold exclusion rule IDs: "
            f"{sorted(unknown_rule_ids)}. Available rule IDs: "
            f"[{available_rule_ids}]"
        )

    return disabled_rule_ids


def _quantization_ops() -> Set[torch._ops.OpOverload]:
    # Quantization ops excluded from constant folding so TRT sees QDQ
    # (ModelOpt tensorrt.quantize_op, TorchAO dequantize_affine, TorchAO
    # NVFP4 dequantize_nvfp4, and TorchAO MXFP4 dequantize_mxfp4 when
    # those custom ops are registered).
    quantization_ops: Set[torch._ops.OpOverload] = set()
    # Quantized models register these ops when ModelOpt is imported.
    for op_name in ("quantize_op", "dynamic_block_quantize_op"):
        packet = getattr(torch.ops.tensorrt, op_name, None)
        if packet is not None:
            quantization_ops.add(packet.default)

    try:
        import torchao  # noqa: F401

        assert torch.ops.torchao.dequantize_affine.default
        quantization_ops.add(torch.ops.torchao.dequantize_affine.default)
    except Exception:
        pass

    try:
        from torchao.quantization.quant_primitives import (  # noqa: F401
            _dequantize_affine_float8_non_decomposed,
            _quantize_affine_float8_non_decomposed,
        )

        quantization_ops.add(
            torch.ops.torchao.quantize_affine_float8_non_decomposed.default
        )
        quantization_ops.add(
            torch.ops.torchao.dequantize_affine_float8_non_decomposed.default
        )
    except Exception:
        pass

    try:
        from torch_tensorrt.dynamo.conversion import nvfp4_custom_op  # noqa: F401

        assert torch.ops.torchao_trt.dequantize_nvfp4.default
        quantization_ops.add(torch.ops.torchao_trt.dequantize_nvfp4.default)
    except Exception:
        pass

    try:
        from torch_tensorrt.dynamo.conversion import mxfp4_custom_op  # noqa: F401

        assert torch.ops.torchao_trt.dequantize_mxfp4.default
        quantization_ops.add(torch.ops.torchao_trt.dequantize_mxfp4.default)
    except Exception:
        pass
    return quantization_ops


NodeCheck = Callable[[torch.fx.Node], bool]


@functools.cache
def _view_checks() -> Tuple[NodeCheck, NodeCheck]:
    # The passes package imports constant folding, which imports this module, so
    # the import waits for the first call. The cache keeps it out of the per-node cost.
    from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
        _aliases_input,
        _storage_escapes,
    )

    return _aliases_input, _storage_escapes


def _kept_by_folder(
    node: torch.fx.Node, quantization_ops: Set[torch._ops.OpOverload]
) -> bool:
    """Whether constant folding keeps node in the graph."""
    _aliases_input, _storage_escapes = _view_checks()
    # Folding an observable view loses its relation to the original storage.
    # Keep the view so the reset pass can clone a fresh allocation once and
    # rebuild its views, while views of module state keep their aliases.
    if _aliases_input(node) and _storage_escapes(node):
        return True

    if quantization_ops and node.target in quantization_ops:
        return True
    # The meta value holds the IDs of the rules that marked this node; it is empty
    # once every rule that claimed it has been disabled.
    return (
        bool(node.meta.get(CONSTANT_FOLD_EXCLUSION_META_KEY))
        or LARGE_BROADCAST_META_KEY in node.meta
    )


def _varies_at_runtime(
    node: torch.fx.Node,
    quantization_ops: Set[torch._ops.OpOverload],
    memo: Dict[torch.fx.Node, bool],
) -> bool:
    """Whether this node reads a value that constant folding leaves in the graph.

    That is an input, a random op, or a node that constant folding keeps. The memo
    holds the answers so far. Marking a node makes the False answers for it and the
    nodes that read it stale.
    """
    pending = [node]
    while pending:
        current = pending[-1]
        if current in memo:
            pending.pop()
            continue
        if (
            current.op == "placeholder"
            or torch.Tag.nondeterministic_seeded in getattr(current.target, "tags", ())
            or _kept_by_folder(current, quantization_ops)
        ):
            memo[current] = True
            pending.pop()
            continue
        unknown = [inp for inp in current.all_input_nodes if inp not in memo]
        if unknown:
            pending.extend(unknown)
            continue
        memo[current] = any(memo[inp] for inp in current.all_input_nodes)
        pending.pop()
    return memo[node]
