# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, Optional

import torch
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions._core import (
    _CONSTANT_FOLD_EXCLUSION_RULES,
    CONSTANT_FOLD_EXCLUSION_META_KEY,
    LARGE_BROADCAST_META_KEY,
    _mark_constant_fold_exclusion,
    validate_disabled_constant_fold_exclusions,
)
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions.broadcast import (
    mark_large_broadcasts,
)


def mark_constant_fold_exclusions(
    gm: torch.fx.GraphModule, settings: Optional[Any] = None
) -> torch.fx.GraphModule:
    """Apply the registered rules that exclude FX nodes from constant folding.

    This pass is the single authority on which rules are in effect. It runs
    immediately before ``constant_fold`` and is the only code that marks nodes:
    decompositions run during ``run_decompositions``, long before a settings
    object is reachable, so they only tag nodes for a rule to select here. As a
    guard, it first revokes marks of disabled rules that a node already carries,
    so a caller only has to communicate the disabled rules once. It also drops
    the marks of skip_folding_large_broadcasts, which only this pass sets, and
    marks again from the current settings.
    """
    disabled_rule_ids = validate_disabled_constant_fold_exclusions(
        settings.disabled_constant_fold_exclusions if settings is not None else ()
    )

    # Copies of a graph share their nodes' meta values, so the marks are replaced
    # rather than changed in place.
    for node in gm.graph.nodes:
        node.meta.pop(LARGE_BROADCAST_META_KEY, None)
        if CONSTANT_FOLD_EXCLUSION_META_KEY in node.meta:
            node.meta[CONSTANT_FOLD_EXCLUSION_META_KEY] = (
                node.meta[CONSTANT_FOLD_EXCLUSION_META_KEY] - disabled_rule_ids
            )

    # One rule covers the whole graph before the next starts, so a rule can read
    # the marks of the rules registered before it.
    for rule_id, rule in _CONSTANT_FOLD_EXCLUSION_RULES.items():
        if rule_id in disabled_rule_ids:
            continue
        for node in gm.graph.nodes:
            _mark_constant_fold_exclusion(rule(node), rule_id)

    # Last, so it reads the marks of every rule, whatever the registration order.
    if settings is not None and settings.skip_folding_large_broadcasts:
        mark_large_broadcasts(gm)

    return gm
