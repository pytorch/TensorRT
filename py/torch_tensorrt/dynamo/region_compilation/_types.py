# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile-local records and invariants for explicit execution regions."""

import operator
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

import torch
from torch_tensorrt.region._errors import RegionError

REGION_META_KEY = "torch_tensorrt_region"
RECORDS_META_KEY = "torch_tensorrt_regions"
# A leaf's GraphModule.meta, unlike its attributes, survives copy.deepcopy.
REGION_ID_META_KEY = "torch_tensorrt_region_id"
HOP_SCHEMA_KEY = "torch_tensorrt.region_schema"


@dataclass
class RegionRecord:
    id: str
    name: str
    child_target: str
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    route: str = "torch"
    # The module that calls the region, set by audit_region_placement.
    owner: Optional[str] = None
    backend: str = "eager"
    # The kernel's key in this process and the custom operator's name; "" if unused.
    plugin_key: str = ""
    operator_key: str = ""
    plugin_op: Any = field(default=None, repr=False)

    @property
    def capture_signature(self) -> tuple[str, str, str, str, str]:
        """Identity and execution policy that lowering must preserve."""
        return self.id, self.backend, self.route, self.plugin_key, self.operator_key


def get_region_records(gm: torch.nn.Module) -> list[RegionRecord]:
    """Return region records, or none for an ordinary, unannotated module."""
    return list(getattr(gm, "meta", {}).get(RECORDS_META_KEY, ()))


def attach_region_records(
    gm: torch.fx.GraphModule, records: Sequence[RegionRecord]
) -> None:
    if records:
        gm.meta[RECORDS_META_KEY] = list(records)


def is_torch_region_node(
    gm_or_modules: Union[torch.fx.GraphModule, Mapping[str, torch.nn.Module]],
    node: torch.fx.Node,
) -> bool:
    annotation = node.meta.get(REGION_META_KEY)
    if (
        node.op != "call_module"
        or not isinstance(annotation, dict)
        or annotation.get("route") != "torch"
    ):
        return False
    try:
        child = (
            gm_or_modules.get_submodule(str(node.target))
            if isinstance(gm_or_modules, torch.fx.GraphModule)
            else gm_or_modules[str(node.target)]
        )
    except (AttributeError, KeyError):
        return False
    return isinstance(child, torch.fx.GraphModule) and child.meta.get(
        REGION_ID_META_KEY
    ) == annotation.get("id")


def validate_region_settings(settings: Any, records: Sequence[RegionRecord]) -> None:
    """Reject compilation settings that regions do not support."""
    if not records:
        return
    conflicts = []
    torch_region = next((r for r in records if r.route == "torch"), None)
    if getattr(settings, "require_full_compilation", False) and torch_region:
        conflicts.append(
            f"require_full_compilation=True (region {torch_region.id!r} must run "
            "outside TensorRT)"
        )
    plugin_region = next((r for r in records if r.route == "plugin"), None)
    if getattr(settings, "hardware_compatible", False) and plugin_region:
        conflicts.append(
            f"hardware_compatible=True (fused_kernel region {plugin_region.id!r} "
            "targets only this GPU's architecture)"
        )
    for name in (
        "offload_module_to_cpu",
        "enable_autocast",
        "enable_resource_partitioning",
        "dynamically_allocate_resources",
        "enable_weight_streaming",
        "strip_engine_weights",
        "enable_cross_compile_for_windows",
    ):
        if getattr(settings, name, False):
            conflicts.append(f"{name}=True")
    if not getattr(settings, "immutable_weights", True):
        conflicts.append("immutable_weights=False")
    if conflicts:
        raise RegionError(
            "Regions are incompatible with "
            + ", ".join(conflicts)
            + ". The experimental region path requires these features disabled "
            "and immutable_weights=True."
        )


def audit_region_placement(
    gm: torch.fx.GraphModule,
    records: Sequence[RegionRecord],
    *,
    require_plugins_in_trt: bool = False,
) -> None:
    """Check where each region runs, and record the module that calls it.

    An ``execute_in_torch`` or ``fused_op`` region must run outside every
    TensorRT partition, and every region must have exactly one call.
    ``require_plugins_in_trt`` also rejects a ``fused_kernel`` region that
    partitioning left outside every TensorRT engine.
    """
    if not records:
        return
    owners: dict[str, list[str]] = {record.id: [] for record in records}

    def visit(module: torch.fx.GraphModule, path: str, accelerated: bool) -> None:
        for node in module.graph.nodes:
            annotation = node.meta.get(REGION_META_KEY)
            # Partition inputs, output getitems and the partition that holds a
            # plugin inherit its metadata but are not its call.
            if (
                annotation is not None
                and node.op != "placeholder"
                and node.target is not operator.getitem
                and not (annotation["route"] == "plugin" and node.op == "call_module")
            ):
                region_id = annotation["id"]
                if annotation["route"] == "torch" and accelerated:
                    raise RegionError(
                        f"execute_in_torch region {region_id!r} entered a TensorRT partition"
                    )
                if (
                    annotation["route"] == "plugin"
                    and require_plugins_in_trt
                    and not accelerated
                ):
                    raise RegionError(
                        f"fused_kernel region {region_id!r} must run in a TensorRT "
                        "plugin; check converter support, excluded ops and min_block_size"
                    )
                owners.setdefault(region_id, []).append(path or "<root>")
            elif node.op == "call_module":
                child = module.get_submodule(str(node.target))
                child_path = f"{path}.{node.target}" if path else str(node.target)
                # A built engine names the plugin regions it holds.
                for region_id in getattr(child, "_torch_tensorrt_plugin_regions", ()):
                    owners.setdefault(region_id, []).append(child_path)
                if isinstance(child, torch.fx.GraphModule):
                    visit(
                        child,
                        child_path,
                        accelerated or str(node.target).startswith("_run_on_acc"),
                    )

    visit(gm, "", False)
    by_id = {record.id: record for record in records}
    for region_id, found in owners.items():
        if len(found) != 1 or region_id not in by_id:
            raise RegionError(
                f"Region {region_id!r} must have exactly one call; found {len(found)}"
            )
        by_id[region_id].owner = found[0]
