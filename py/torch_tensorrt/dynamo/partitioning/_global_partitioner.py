# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import tensorrt as trt
import torch
from torch.fx.graph_module import GraphModule
from torch.fx.node import Target
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner, Partition
from torch.fx.passes.operator_support import OperatorSupport, SupportDict
from torch.fx.passes.splitter_base import Subgraph
from torch.fx.passes.tools_common import CALLABLE_NODE_OPS
from torch.utils._pytree import tree_flatten
from torch_tensorrt._utils import trt_rtx_targets_turing
from torch_tensorrt.dynamo._defaults import (
    MIN_BLOCK_SIZE,
    REQUIRE_FULL_COMPILATION,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS as CONVERTERS,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    ConverterRegistry,
    with_new_validator_state,
)
from torch_tensorrt.dynamo.conversion.converter_utils import (
    makes_uint8_tensor,
    reads_int8_or_int16_sum,
)
from torch_tensorrt.dynamo.partitioning.common import (
    get_node_module_types,
    node_in_torch_executed_module,
    recompute_input_only_nodes,
    sorts_split_from_keys,
)
from torch_tensorrt.dynamo.utils import COMPLEX_DTYPES, to_torch_device

logger = logging.getLogger(__name__)


class TRTPartitioner(CapabilityBasedPartitioner):  # type: ignore[misc]
    """Partitioner to split an FX graph into subgraphs based on operator support

    Args:
        graph_module: FX GraphModule to partition
        operator_support: OperatorSupport class describing allowed operators
        non_compute_ops: Operators which are not considered computational (e.g. getattr)
        allowed_single_node_partition_ops: Nodes which can be included in single-node partitions.
            Generally useful for module-level exclusion ops which are intensive despite being single functions
        min_block_size: Minimum number of computational operators per block
        require_full_compilation: Require that all computational operators be run in TRT
    Returns:
        torch.fx.GraphModule
    """

    def __init__(
        self,
        graph_module: GraphModule,
        operator_support: OperatorSupport,
        *,
        non_compute_ops: Optional[Sequence[str]] = None,
        allowed_single_node_partition_ops: Optional[Collection[str]] = None,
        min_block_size: int = MIN_BLOCK_SIZE,
        require_full_compilation: bool = REQUIRE_FULL_COMPILATION,
    ) -> None:
        super().__init__(
            graph_module,
            operator_support,
            allows_single_node_partition=True,
            non_compute_ops=non_compute_ops,
            allowed_single_node_partition_ops=allowed_single_node_partition_ops,
        )

        self.min_block_size = min_block_size
        self.require_full_compilation = require_full_compilation

    def propose_partitions(self) -> List[Partition]:
        # Propose partitions using the default, then refine the results
        initial_proposed_partitions = super().propose_partitions()
        partitions = dict(enumerate(initial_proposed_partitions))

        # Keep a get_attr (parameter/buffer/constant) in a partition only if a node in that
        # partition uses it; otherwise leave it in the parent graph with its consumers.
        for partition in partitions.values():
            for node in list(partition.nodes):
                if node.op == "get_attr" and not any(
                    user in partition.nodes for user in node.users
                ):
                    partition.remove_node(node)

        # A graph is fully supported if there is a single partition and all operators are
        # supported/convertible. unsupported_operators does not include operators with side
        # effects, such as random or in-place ops, so also check fallback_operators, which
        # records every refusal including those. Otherwise a model that must run a random op
        # in PyTorch would pass require_full_compilation.
        full_support = (
            len(partitions) == 1
            and not getattr(self.operator_support, "unsupported_operators", True)
            and not getattr(self.operator_support, "fallback_operators", False)
        )

        if not full_support and self.require_full_compilation:
            raise AssertionError(
                "require_full_compilation=True was specified, but model is not fully supported"
            )

        if (
            full_support
            and self.require_full_compilation
            and self.min_block_size != MIN_BLOCK_SIZE
        ):
            logger.warning(
                "Detected both require_full_compilation and min_block_size compilation "
                "arguments were specified. Disregarding min_block_size argument for "
                "fully supported model."
            )

        # For each partition, determine whether or not the number of computational operators
        # exceeds the threshold, and if not, remove that partition
        partitions_to_remove = {}
        for id, partition in partitions.items():
            default_non_compute_ops = {"torch.ops.aten.view", "_operator.getitem"}
            non_compute_ops = default_non_compute_ops.union(set(self.non_compute_ops))
            exempted_partition = False

            compute_node_count = 0
            for node in partition.nodes:
                # Partitions are exempted from min_block_size if they contain an allowed single-node op
                if node.op == "call_function" and (
                    self.allowed_single_node_partition_ops is not None
                    and ConverterRegistry.qualified_name_or_str(node.target)
                    in self.allowed_single_node_partition_ops
                ):
                    exempted_partition = True
                    break
                elif (
                    node.op == "call_function"
                    and ConverterRegistry.qualified_name_or_str(node.target)
                    not in non_compute_ops
                ):
                    compute_node_count += 1

            if (
                compute_node_count < self.min_block_size
                and not exempted_partition
                and not (full_support and self.require_full_compilation)
            ):
                partitions_to_remove[id] = compute_node_count

        # Remove any nodes violating the criteria specified by the user
        for id, count in partitions_to_remove.items():
            logger.debug(
                f"Removing partition which has {count} < {self.min_block_size} computational operators"
            )
            for node in partitions[id].nodes:
                node.meta["_torchtrt_partition_fallback_reason"] = (
                    "below_min_block_size"
                )
            del partitions[id]

        return [partitions[k] for k in sorted(partitions.keys())]

    def fuse_partitions(
        self, partitions: List[Partition], prefix: str = "fused_"
    ) -> GraphModule:
        """Fuse the partitions once each has recomputed the input-only values it reads, as the adjacency
        partitioner's subgraphs do (`recompute_input_only_nodes`)."""
        subgraphs = recompute_input_only_nodes(
            self.graph_module,
            [Subgraph(is_acc=True, nodes=list(p.nodes)) for p in partitions],
        )
        return super().fuse_partitions(
            [Partition(id=i, nodes=s.nodes) for i, s in enumerate(subgraphs)], prefix
        )

    def partition_and_fuse(self) -> GraphModule:
        partitions = self.propose_partitions()
        fused_gm = self.fuse_partitions(partitions)
        return fused_gm


class TorchTensorRTOperatorSupport(OperatorSupport):  # type: ignore[misc]
    """Class to determine whether operators within a module are supported"""

    def __init__(
        self,
        support_dict: Optional[SupportDict] = None,
        torch_executed_ops: Collection[Target] = set(),
        torch_executed_modules: Collection[str] = set(),
        split_sorts: Collection[torch.fx.Node] = (),
    ):
        super().__init__(support_dict)

        # Initialize sets of supported/unsupported operators
        self.supported_operators: Dict[str, int] = {}
        self.unsupported_operators: Dict[str, int] = {}
        # Keep impure refusals out of the counters used to decide full support.
        self.fallback_operators: Dict[str, int] = {}
        self.fallback_reasons: Dict[str, Set[str]] = {}
        self.node_support: Dict[str, bool] = {}
        self.node_reasons: Dict[str, Set[str]] = {}
        self._int8_or_int16_sums: Dict[torch.fx.Node, bool] = {}
        self.torch_executed_ops: Collection[Target] = torch_executed_ops
        self._non_target_device_cache: Dict[torch.fx.Node, bool] = {}
        self.torch_executed_modules: Collection[str] = torch_executed_modules
        self.split_sorts = split_sorts

    @staticmethod
    def _has_complex_dtype(node: torch.fx.Node) -> bool:
        """Return True if the node output or any of its tensor inputs is complex-dtype.

        TensorRT has no native complex-type support.  Any node that produces or
        consumes a complex tensor must run in the PyTorch fallback so the graph
        breaks naturally around it.

        """

        def _dtype(n: torch.fx.Node) -> Optional[torch.dtype]:
            val = n.meta.get("val")
            return getattr(val, "dtype", None) if val is not None else None

        if _dtype(node) in COMPLEX_DTYPES:
            return True
        for arg in node.all_input_nodes:
            if _dtype(arg) in COMPLEX_DTYPES:
                return True
        return False

    @staticmethod
    def _tensor_devices(node: torch.fx.Node) -> List[torch.device]:
        leaves, _ = tree_flatten(node.meta.get("val"))
        return [leaf.device for leaf in leaves if isinstance(leaf, torch.Tensor)]

    @staticmethod
    def _same_device(left: torch.device, right: torch.device) -> bool:
        return left.type == right.type and (
            left.index is None or right.index is None or left.index == right.index
        )

    @classmethod
    def _is_explicit_non_target_region(
        cls,
        node: torch.fx.Node,
        target_device: torch.device,
        cache: Dict[torch.fx.Node, bool],
    ) -> bool:
        """Return True for non-target tensors produced by an explicit transfer.

        Torch-TensorRT historically accepts models traced with CPU example inputs
        and relocates their engines to the requested CUDA device. Preserve that
        behavior while preventing a device-changing op inside an otherwise CUDA
        graph from starting a CPU region that a later converter absorbs.
        """

        if node in cache:
            return cache[node]

        output_devices = cls._tensor_devices(node)
        if not output_devices or all(
            cls._same_device(device, target_device) for device in output_devices
        ):
            cache[node] = False
            return False

        runtime_inputs = [
            input_node
            for input_node in node.all_input_nodes
            if input_node.op != "get_attr"
        ]
        crosses_device = any(
            not cls._same_device(input_device, output_device)
            for input_node in runtime_inputs
            for input_device in cls._tensor_devices(input_node)
            for output_device in output_devices
        )
        inherited_transfer = any(
            cls._is_explicit_non_target_region(input_node, target_device, cache)
            for input_node in runtime_inputs
        )
        cache[node] = crosses_device or inherited_transfer
        return cache[node]

    @staticmethod
    def _exceeds_max_tensor_rank(node: torch.fx.Node) -> bool:
        """Return whether a node would move a rank unsupported by TensorRT."""

        def _value_exceeds_limit(value: object) -> bool:
            if isinstance(value, torch.Tensor):
                return bool(value.ndim > trt.Dims.MAX_DIMS)
            if isinstance(value, (tuple, list)):
                return any(_value_exceeds_limit(item) for item in value)
            if isinstance(value, dict):
                return any(_value_exceeds_limit(item) for item in value.values())
            return False

        def _node_exceeds_limit(candidate: torch.fx.Node) -> bool:
            value = candidate.meta.get("val", candidate.meta.get("example_value"))
            return _value_exceeds_limit(value)

        return _node_exceeds_limit(node) or any(
            _node_exceeds_limit(input_node) for input_node in node.all_input_nodes
        )

    @staticmethod
    def _has_bf16_on_turing(
        node: torch.fx.Node, settings: Optional[object] = None
    ) -> bool:
        """Return True if this node touches bfloat16 while targeting Turing (SM 7.5).

        Turing has no bfloat16 hardware, and compiling a bf16 node for SM 7.5 is an
        error, so these nodes must run in the PyTorch fallback. Checked at the
        partitioner rather than per-converter because it is not operator-specific.
        """
        if not trt_rtx_targets_turing(settings):
            return False

        def _dtype(n: torch.fx.Node) -> Optional[torch.dtype]:
            val = n.meta.get("val")
            return getattr(val, "dtype", None) if val is not None else None

        if _dtype(node) == torch.bfloat16:
            return True
        return any(_dtype(arg) == torch.bfloat16 for arg in node.all_input_nodes)

    @staticmethod
    def _requires_output_allocator(node: torch.fx.Node) -> bool:
        # True if the converter selected for this node needs a TRT output allocator,
        # i.e. the node has a data-dependent output shape (e.g. nonzero or boolean
        # index). The fallback_data_dependent_ops setting is honored by the caller.
        converter_packet = CONVERTERS.get(node)
        return converter_packet is not None and converter_packet[2].get(
            "requires_output_allocator", False
        )

    def _record_fallback(
        self, node: torch.fx.Node, node_name: str, reason: str
    ) -> None:
        self.node_reasons.setdefault(node.name, set()).add(reason)
        # Structural nodes must not make a fully supported graph report fallback.
        if node.op in CALLABLE_NODE_OPS:
            self.fallback_operators[node_name] = (
                self.fallback_operators.get(node_name, 0) + 1
            )
            self.fallback_reasons.setdefault(node_name, set()).add(reason)

    def is_node_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: torch.fx.Node
    ) -> bool:
        supported = self._is_node_supported(submodules, node)
        self.node_support[node.name] = supported
        return supported

    def _is_node_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: torch.fx.Node
    ) -> bool:
        from torch_tensorrt.dynamo.region_compilation import is_torch_region_node

        node_name = ConverterRegistry.qualified_name_or_str(node.target)

        if is_torch_region_node(submodules, node):
            self.unsupported_operators[node_name] = (
                self.unsupported_operators.get(node_name, 0) + 1
            )
            self._record_fallback(node, node_name, "explicit execute_in_torch region")
            return False

        settings = CONVERTERS.compilation_settings
        if settings is not None and self._is_explicit_non_target_region(
            node,
            to_torch_device(settings.device),
            self._non_target_device_cache,
        ):
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            logger.debug(
                "Operator %s is not supported because it belongs to an explicit "
                "non-target device region",
                node_name,
            )
            self._record_fallback(node, node_name, "explicit non-target device region")
            return False

        if self._exceeds_max_tensor_rank(node):
            # TensorRT network inputs and outputs are limited by trt.Dims.
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(node, node_name, "tensor rank exceeds TensorRT limit")
            return False

        if self._has_complex_dtype(node):
            # Complex-dtype tensors are not supported by TensorRT; force PyTorch fallback
            # so the graph breaks around the complex cluster inserted by complex_graph_detection.
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(node, node_name, "complex tensor dtype")
            return False

        if makes_uint8_tensor(node):
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(node, node_name, "uint8 tensor inside the engine")
            return False

        if reads_int8_or_int16_sum(node, self._int8_or_int16_sums):
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(
                node, node_name, "int8 or int16 sum, product or cond input"
            )
            return False

        if self._has_bf16_on_turing(node, settings):
            # bfloat16 has no Turing hardware; compiling it for SM 7.5 crashes the
            # process, so force the PyTorch fallback.
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(node, node_name, "bfloat16 not supported on Turing")
            return False

        if (
            settings is not None
            and settings.fallback_data_dependent_ops
            and self._requires_output_allocator(node)
        ):
            # data-dependent output shape needs a TRT output allocator, which some
            # runtimes cannot consume; honor the fallback and run the node in PyTorch
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(
                node,
                node_name,
                "data-dependent output shape (fallback_data_dependent_ops=True)",
            )
            return False

        if node in self.split_sorts:
            # Partitioning put it in an engine without the ops that make its keys, so its range
            # cannot be trusted there (see sorts_split_from_keys).
            self.unsupported_operators[node_name] = (
                self.unsupported_operators.get(node_name, 0) + 1
            )
            self._record_fallback(
                node, node_name, "stable sort split from the ops that make its keys"
            )
            return False

        if (
            (node in CONVERTERS or node.op == "get_attr")
            and node_name not in self.torch_executed_ops
            and node.target not in self.torch_executed_ops
            and not node_in_torch_executed_module(node, self.torch_executed_modules)
        ):
            # If node is a proper, supported computational node, store the operator
            if not node.is_impure() and node.op != "get_attr":
                if node_name not in self.supported_operators:
                    self.supported_operators[node_name] = 1
                else:
                    self.supported_operators[node_name] += 1

            return True
        else:
            if not node.is_impure():
                if node_name not in self.unsupported_operators:
                    self.unsupported_operators[node_name] = 1
                else:
                    self.unsupported_operators[node_name] += 1

            self._record_fallback(
                node,
                node_name,
                (
                    "excluded by torch_executed_ops"
                    if node_name in self.torch_executed_ops
                    or node.target in self.torch_executed_ops
                    else (
                        "excluded by torch_executed_modules"
                        if node_in_torch_executed_module(
                            node, self.torch_executed_modules
                        )
                        else "no validated TensorRT converter"
                    )
                ),
            )
            return False

    def print_support_overview(
        self, num_trt_blocks: Optional[int] = None, print_node_support: bool = False
    ) -> None:
        if num_trt_blocks is not None:
            logger.debug(
                f"\nNumber of TensorRT-Accelerated Engines Generated: {num_trt_blocks}"
            )

        if print_node_support:
            # Reformat support messages for debugger to print node overview as a single string
            supported_nodes_str = "\nSupported Nodes:\n"
            for node_name, count in self.supported_operators.items():
                supported_nodes_str += f"- {node_name} + Operator Count: {count}\n"

            logger.debug(supported_nodes_str)

            if self.unsupported_operators:
                unsupported_nodes_str = "\nUnsupported or Excluded Nodes:\n"
                for node_name, count in self.unsupported_operators.items():
                    unsupported_nodes_str += (
                        f"- {node_name} + Operator Count: {count}\n"
                    )

                logger.debug(unsupported_nodes_str)
            else:
                logger.debug("\nAll Nodes Supported\n")


@with_new_validator_state  # type: ignore[misc, unused-ignore]
def partition(
    gm: torch.fx.GraphModule,
    min_block_size: int = MIN_BLOCK_SIZE,
    torch_executed_ops: Collection[Target] = set(),
    torch_executed_modules: Collection[str] = set(),
    require_full_compilation: bool = REQUIRE_FULL_COMPILATION,
) -> Tuple[torch.fx.GraphModule, TorchTensorRTOperatorSupport]:
    """Partition an FX GraphModule with aten ops into TRT engines
    Partitioning is based on converter operator support

    Args:
        gm: FX GraphModule to partition
        min_block_size: Minimum number of operators per TRT-Engine Block
        torch_executed_ops: Collection of operations to run in Torch, regardless of converter coverage
        torch_executed_modules: Collection of modules to run in Torch
        require_full_compilation: Whether to require that all operators be run in TRT
    Returns:
        torch.fx.GraphModule, TorchTensorRTOperatorSupport
    """
    if torch_executed_modules:
        all_module_types = {
            module_type
            for node in gm.graph.nodes
            for module_type in get_node_module_types(node)
        }
        unmatched = set(torch_executed_modules) - all_module_types
        if unmatched:
            logger.warning(
                f"The following torch_executed_modules were not found in the graph: "
                f"{unmatched}. Ensure the module names are fully-qualified class names."
            )

    # Determine partitions based on user specifications and operator support
    # Then, fuse partitions and display overview of supported/unsupported operators
    split_sorts: Set[torch.fx.Node] = set()
    while True:
        supported_ops = TorchTensorRTOperatorSupport(
            torch_executed_ops=torch_executed_ops,
            torch_executed_modules=torch_executed_modules,
            split_sorts=split_sorts,
        )
        partitioner = TRTPartitioner(
            gm,
            supported_ops,
            min_block_size=min_block_size,
            require_full_compilation=require_full_compilation,
        )
        partitions = partitioner.propose_partitions()
        split = sorts_split_from_keys((p.nodes for p in partitions), split_sorts)
        if not split:
            break
        split_sorts |= split
        # It holds the dependents of every node, so free it before building the next one.
        del partitioner
    fused_graph = partitioner.fuse_partitions(partitions, prefix="_run_on_acc_")
    supported_ops.print_support_overview(len(partitions))

    return fused_graph, supported_ops
