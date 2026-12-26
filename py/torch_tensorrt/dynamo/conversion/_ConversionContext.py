# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import weakref
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Hashable, NamedTuple, Optional

import torch
import torch.fx
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.types import TRTNetwork, TRTTensor


class AliasKind(str, Enum):
    """Origin of an aliased input/output binding pair.

    KV_CACHE_UPDATE: Aliasing is enforced by TensorRT itself via
        ``IKVCacheUpdateLayer``; the engine reports it through
        ``ICudaEngine.get_aliased_input_tensor``. Shape contract is enforced
        by the layer.

    USER: Aliasing is declared by the Torch-TensorRT compile flow. TRT does
        not enforce it; the runtime must validate shape compatibility and
        bind both input and output to the same device pointer.
    """

    KV_CACHE_UPDATE = "kv_cache_update"
    USER = "user"


class AliasedOutput(NamedTuple):
    """One aliased output recorded during conversion."""

    # The TRT ITensor that should be aliased to an input binding.
    output_tensor: object  # tensorrt.ITensor (avoid hard import here)
    # The TRT input binding name the output should share device memory with.
    input_binding_name: str
    kind: AliasKind


@dataclass
class ConversionContext:
    """Class representing the context for conversion of a particular network

    Args:
        net: TensorRT Network being built
        compilation_settings: Settings selected by the user for compilation
        requires_output_allocator: Boolean flag indicating if the converter creates operators which require an Output Allocator to run (e.g. data dependent operators)
        pytorch_plugin_ops: Operators converted with TensorRT plugins whose kernels run PyTorch, so the engine only runs in a process with PyTorch
        weight_refit_map: Dictionary mapping weight names to their corresponding np.array
        cpu_weights_reference_holder: Dictionary mapping weight names to their corresponding torch.Tensor
        current_node: The FX node currently being converted, used by converters that need access to graph-level metadata (e.g. annotations set by lowering passes)
    """

    net: TRTNetwork
    compilation_settings: CompilationSettings = field(
        default_factory=CompilationSettings
    )
    requires_output_allocator: bool = False
    pytorch_plugin_ops: set[str] = field(default_factory=set)
    requires_native_multidevice: bool = False
    requires_aliased_plugin_io: bool = False
    weight_refit_map: dict[str, torch.Tensor] = field(default_factory=dict)
    cpu_weights_reference_holder: list[torch.Tensor] = field(default_factory=list)
    # With the deduplicate_weights setting, the constants made from tensors and
    # arrays, keyed by the memory they view, so all the layers that read a weight
    # share one (see converter_utils.get_trt_tensor).
    # Each entry holds a weak reference to its source: once the source is freed,
    # another value can take its memory.
    constant_cache: dict[Hashable, tuple[weakref.ref[Any], TRTTensor]] = field(
        default_factory=dict
    )
    # One transposed view per constant and rank (see
    # converter_utils.get_transposed_trt_tensor).
    transposed_constants: dict[tuple[TRTTensor, int], TRTTensor] = field(
        default_factory=dict
    )
    current_node: Optional[torch.fx.Node] = field(default=None)
    graph: Optional[torch.fx.Graph] = None  # the main graph
    # For attention queries: the first node with an equal value, by node and by value key, and the
    # last number given there. Not exact: a view, a transpose or a cast counts as its input.
    first_equal: dict[Any, torch.fx.Node] = field(default_factory=dict)
    query_counts: dict[torch.fx.Node, int] = field(default_factory=dict)
    # The values of the nodes converted so far (see the in-place plugin converter).
    node_values: dict[torch.fx.Node, Any] = field(default_factory=dict)
    # Outputs of nodes whose value is a Python float, such as a quotient of sizes or a
    # value computed from one (see impl.elementwise.base).
    python_floats: set[TRTTensor] = field(default_factory=set)
    # Outputs of nodes whose value is a Python int, such as a size read from a dynamic
    # shape (see impl.elementwise.base).
    python_ints: set[TRTTensor] = field(default_factory=set)
    # Aliased outputs registered by converters during conversion.
    # ``TRTInterpreter`` is responsible for ensuring each output_tensor that
    # isn't already a user output is added to the network outputs, and for
    # carrying the alias mapping forward into ``TRTInterpreterResult``.
    aliased_outputs: list[AliasedOutput] = field(default_factory=list)

    def record_weight(self, name: str, weight: torch.Tensor) -> None:
        """
        Record the weight and name for refitting and CPU reference.
        For the refit map, the key is the weight name that appears in the TRT engine and the value is the weight tensor.
        For the CPU reference holder, we need to hold the reference to the weight tensor until the whole compilation process is complete.

        Args:
            name: Name of the weight
            weight: Weight to record
        """
        self.weight_refit_map[name] = weight
        self.cpu_weights_reference_holder.append(weight)

    def clear_cpu_weights_reference_holder(self) -> None:
        self.cpu_weights_reference_holder.clear()
