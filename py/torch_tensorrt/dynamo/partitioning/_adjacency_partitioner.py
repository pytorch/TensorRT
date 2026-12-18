# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from collections import defaultdict, deque
from typing import Collection, Dict, List, Optional, Set, Tuple

import torch
import torch.fx.passes.operator_support as ops
from torch.fx.node import Target
from torch.fx.passes.splitter_base import (
    FxNetAccFusionsFinder,
    FxNetAccNodesFinder,
    FxNetSplitterInternalError,
    Subgraph,
    _SplitterBase,
    _SplitterSettingBase,
)
from torch.fx.passes.tools_common import CALLABLE_NODE_OPS, NodeSet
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
from torch_tensorrt.dynamo.partitioning._global_partitioner import (
    TorchTensorRTOperatorSupport,
)
from torch_tensorrt.dynamo.partitioning.common import (
    add_sort_key_fusions,
    get_node_module_types,
    node_in_torch_executed_module,
    recompute_input_only_nodes,
    sort_keys_supported,
)
from torch_tensorrt.dynamo.utils import to_torch_device

logger = logging.getLogger(__name__)


class OpSupportTester(ops.OperatorSupportBase):  # type: ignore
    """Class to determine whether operators within a module are supported"""

    def __init__(
        self,
        torch_executed_ops: Collection[Target] = set(),
        torch_executed_modules: Collection[str] = set(),
    ) -> None:
        super().__init__()

        # Initialize sets of supported/unsupported operators
        self.supported_operators: Dict[str, int] = {}
        self.unsupported_operators: Dict[str, int] = {}
        # Keep impure refusals out of the counters used to decide full support.
        self.fallback_operators: Dict[str, int] = {}
        self.fallback_reasons: Dict[str, Set[str]] = {}
        self.node_support: Dict[str, bool] = {}
        self.node_reasons: Dict[str, Set[str]] = {}
        self._int8_or_int16_sums: Dict[torch.fx.Node, bool] = {}
        self.torch_executed_ops = torch_executed_ops
        self._non_target_device_cache: Dict[torch.fx.Node, bool] = {}
        self.torch_executed_modules = torch_executed_modules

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

    def refuse(self, node: torch.fx.Node, reason: str) -> None:
        """Records a supported node that partitioning keeps out of TensorRT after all."""
        node_name = ConverterRegistry.qualified_name_or_str(node.target)
        self.supported_operators[node_name] -= 1
        if not self.supported_operators[node_name]:
            del self.supported_operators[node_name]
        self.unsupported_operators[node_name] = (
            self.unsupported_operators.get(node_name, 0) + 1
        )
        self.node_support[node.name] = False
        self._record_fallback(node, node_name, reason)

    def is_node_supported(
        self, submodules: Dict[str, torch.nn.Module], node: torch.fx.Node
    ) -> bool:
        supported = self._is_node_supported(submodules, node)
        self.node_support[node.name] = supported
        return supported

    def _is_node_supported(
        self, submodules: Dict[str, torch.nn.Module], node: torch.fx.Node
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
        if (
            settings is not None
            and TorchTensorRTOperatorSupport._is_explicit_non_target_region(
                node,
                to_torch_device(settings.device),
                self._non_target_device_cache,
            )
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

        if TorchTensorRTOperatorSupport._exceeds_max_tensor_rank(node):
            # Keep unrepresentable tensors entirely in the Torch partition.
            if not node.is_impure():
                self.unsupported_operators[node_name] = (
                    self.unsupported_operators.get(node_name, 0) + 1
                )
            self._record_fallback(node, node_name, "tensor rank exceeds TensorRT limit")
            return False

        if TorchTensorRTOperatorSupport._has_complex_dtype(node):
            # Complex-dtype tensors are not supported by TensorRT; force PyTorch fallback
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

        if TorchTensorRTOperatorSupport._has_bf16_on_turing(node, settings):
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
            and TorchTensorRTOperatorSupport._requires_output_allocator(node)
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

        if not sort_keys_supported(
            node, lambda n: self.node_support.get(n.name, False)
        ):
            self.unsupported_operators[node_name] = (
                self.unsupported_operators.get(node_name, 0) + 1
            )
            self._record_fallback(
                node, node_name, "a key op of the stable sort runs in PyTorch"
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

    def print_support_overview(self, num_trt_blocks: Optional[int] = None) -> None:
        if num_trt_blocks is not None:
            logger.debug(
                f"\nNumber of TensorRT-Accelerated Engines Generated: {num_trt_blocks}"
            )

        # Reformat support messages for debugger to print node overview as a single string
        supported_nodes_str = "\nSupported Nodes:\n"
        for node_name, count in self.supported_operators.items():
            supported_nodes_str += f"- {node_name} + Operator Count: {count}\n"

        logger.debug(supported_nodes_str)

        if self.unsupported_operators:
            unsupported_nodes_str = "\nUnsupported or Excluded Nodes:\n"
            for node_name, count in self.unsupported_operators.items():
                unsupported_nodes_str += f"- {node_name} + Operator Count: {count}\n"

            logger.debug(unsupported_nodes_str)
        else:
            logger.debug("\nAll Nodes Supported\n")


class TRTPartitioner(_SplitterBase):  # type: ignore
    """Partitioner to split an FX graph into subgraphs based on operator support

    Adapted from, and modified for the Torch-TensorRT Dynamo case:
    https://github.com/pytorch/pytorch/blob/93f538db355ea10c684a57f7a632ed03292ef98f/torch/fx/passes/splitter_base.py#L256C9-L871

    Args:
        module: FX GraphModule to partition
        operator_support: OperatorSupport class describing allowed operators
        allowed_single_node_partition_ops: Nodes which can be included in single-node partitions.
            Generally useful for module-level exclusion ops which are intensive despite being single functions
        min_block_size: Minimum number of computational operators per block
        require_full_compilation: Require that all computational operators be run in TRT
    Returns:
        torch.fx.GraphModule
    """

    def __init__(
        self,
        module: torch.fx.GraphModule,
        operator_support: ops.OperatorSupportBase,
        allowed_single_node_partition_ops: Optional[Collection[str]] = None,
        min_block_size: int = MIN_BLOCK_SIZE,
        require_full_compilation: bool = REQUIRE_FULL_COMPILATION,
        return_tuple: bool = False,
        skip_fusion: bool = False,
        assume_full_support: bool = False,
    ):
        """
        Preprocesses graph before splitting:
        - finds nodes supported by ACC,
        - finds fusion groups for ACC nodes having non-tensor IO,
        - builds a graph of direct dependencies,
        - builds a map of fused nodes to their fusions.
        As a result we get self.acc_nodes, self.deps and self.fusions.
        """
        assert isinstance(module, torch.fx.GraphModule)

        self.module = module

        self.settings = _SplitterSettingBase(
            min_acc_module_size=min_block_size,
            allow_non_tensor=True,
            skip_fusion=skip_fusion,
        )
        self.operator_support = operator_support
        self.assume_full_support = assume_full_support

        if self.assume_full_support:
            # The caller already walked the graph and verified converter support.
            # Avoid repeating support discovery and dependency construction.
            self.acc_nodes = {
                node for node in self.module.graph.nodes if node.op in CALLABLE_NODE_OPS
            }
            self.fusions: Dict[torch.fx.Node, NodeSet] = {}
            self.deps: Dict[torch.fx.Node, NodeSet] = {}
        else:
            # Get all accelerated nodes based on operator support conditions
            self.acc_nodes = FxNetAccNodesFinder(
                self.module, self.operator_support, self.settings.allow_non_tensor
            )()

            # A converted stable sort stays in the engine of the ops that make its keys. A sort
            # refused for that leaves TensorRT like any op that runs in PyTorch, so the fusion
            # groups are found again without it.
            while True:
                if self.settings.skip_fusion:
                    self.fusions = {}
                else:
                    self.fusions = FxNetAccFusionsFinder(module, set(self.acc_nodes))()
                refused = (
                    add_sort_key_fusions(self.fusions, self.acc_nodes) & self.acc_nodes
                )
                if not refused:
                    break
                for node in refused:
                    self.acc_nodes.remove(node)
                    # Any OperatorSupportBase may be passed; only this one keeps the counts.
                    if isinstance(self.operator_support, OpSupportTester):
                        self.operator_support.refuse(
                            node,
                            "stable sort whose engine would hold an op outside TensorRT",
                        )

            # Modify deps to add more deps for fused nodes
            self.deps = self.find_deps()
            self.update_deps_for_fusions()

        self.non_acc_submodule_name = "_run_on_gpu_"
        self._node_submodule_map: Dict[str, str] = {}

        self.num_trt_accelerated_subgraphs: Optional[int] = None
        self.allowed_single_node_partition_ops = allowed_single_node_partition_ops
        self.require_full_compilation = require_full_compilation
        self._return_tuple = return_tuple

    def remove_small_acc_subgraphs(self, subgraphs: List[Subgraph]) -> List[Subgraph]:
        """
        This pass finds ACC submodules with less than specified size and merges
        them with adjacent GPU submodules.
        """
        result: List[Subgraph] = []
        for subgraph in subgraphs:
            if subgraph.is_acc:
                if (
                    len(subgraph.nodes) >= self.settings.min_acc_module_size
                    or self.require_full_compilation
                    or (
                        self.allowed_single_node_partition_ops is not None
                        and any(
                            ConverterRegistry.qualified_name_or_str(node.target)
                            in self.allowed_single_node_partition_ops
                            for node in subgraph.nodes
                        )
                    )
                ):
                    result.append(subgraph)
                else:
                    logger.debug(
                        "Eliminating acc subgraph because it's smaller than the threshold: "
                        f"{len(subgraph.nodes)} < {self.settings.min_acc_module_size}"
                    )
                    for node in subgraph.nodes:
                        node.meta["_torchtrt_partition_fallback_reason"] = (
                            "below_min_block_size"
                        )
                    if result:
                        result[-1].nodes.extend(subgraph.nodes)
                    else:
                        subgraph.is_acc = False
                        result.append(subgraph)
            else:
                if result and not result[-1].is_acc:
                    result[-1].nodes.extend(subgraph.nodes)
                else:
                    result.append(subgraph)
        return result

    def partition_graph(self) -> torch.fx.GraphModule:
        """Partitions the GraphModule into subgraphs based on operator support

        Returns a GraphModule with submodules for each segment
        """
        unsupported = getattr(self.operator_support, "unsupported_operators", None)
        # unsupported_operators leaves out operators with side effects, so also check
        # fallback_operators, which records every refusal including random and in-place ops.
        # Without it a model that must run such an op in PyTorch would pass as fully supported.
        fallback = getattr(self.operator_support, "fallback_operators", None)
        # The explicit assumption comes from the compiler's earlier support walk.
        # Otherwise, an empty dict means AccNodesFinder found no unsupported ops.
        fully_supported = self.assume_full_support or (
            isinstance(unsupported, dict) and len(unsupported) == 0 and not fallback
        )

        # Fast path: user demanded a single TRT engine and every op is convertible.
        # Skip adjacency splitting; emit one ACC block and tag/split as usual so the
        # rest of compile still sees `_run_on_acc_*`.
        if self.require_full_compilation and fully_supported:
            if self.settings.min_acc_module_size != MIN_BLOCK_SIZE:
                logger.warning(
                    "Detected both require_full_compilation and min_block_size compilation "
                    "arguments were specified. Disregarding min_block_size argument for "
                    "fully supported model."
                )
            nodes = [
                node for node in self.module.graph.nodes if node.op in CALLABLE_NODE_OPS
            ]
            if not nodes:
                raise AssertionError(
                    "require_full_compilation=True was specified, but no accelerated "
                    "operators were found in the graph"
                )
            logger.info(
                "require_full_compilation + full operator support: "
                "wrapping graph as a single TRT submodule (skipping adjacency split)"
            )
            subgraphs = [Subgraph(is_acc=True, nodes=nodes)]
            self.num_trt_accelerated_subgraphs = 1
            self.tag(subgraphs)
            return self.split(remove_tag=True)

        # Delegate nodes based on operator coverage
        subgraphs = self.put_nodes_into_subgraphs()

        # A graph is fully supported if there is a single partition and all operators are
        # supported/convertible. As above, unsupported_operators excludes side-effecting ops,
        # so also require fallback_operators to be empty.
        full_support = (
            len([s for s in subgraphs if s.is_acc]) == 1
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
            and self.settings.min_acc_module_size != MIN_BLOCK_SIZE
        ):
            logger.warning(
                "Detected both require_full_compilation and min_block_size compilation "
                "arguments were specified. Disregarding min_block_size argument for "
                "fully supported model."
            )

        # Remove segments smaller than the block size (with exceptions)
        subgraphs = self.remove_small_acc_subgraphs(subgraphs)
        subgraphs = recompute_input_only_nodes(self.module, subgraphs)

        # Set the number of TRT engines to be generated
        self.num_trt_accelerated_subgraphs = len([s for s in subgraphs if s.is_acc])

        # Tag the accelerated nodes and split the graph accordingly
        self.tag(subgraphs)
        return self.split(remove_tag=True)

    def starter_nodes(self) -> Tuple[NodeSet, NodeSet]:
        """Generates starter nodes for partitioning + segmentation"""
        # Starter accelerated nodes are all callable accelerated ops
        starter_acc_nodes = {
            node for node in self.acc_nodes if node.op in CALLABLE_NODE_OPS
        }

        # Started non-accelerated nodes are the rest of the callable nodes
        starter_non_acc_nodes = {
            node
            for node in self.module.graph.nodes
            if (node not in starter_acc_nodes and node.op in CALLABLE_NODE_OPS)
        }

        return starter_non_acc_nodes, starter_acc_nodes

    def put_nodes_into_subgraphs(self) -> List[Subgraph]:
        """Builds the same subgraphs as _SplitterBase.put_nodes_into_subgraphs

        starter_nodes puts every callable node in the frontier, and the base
        class can rescan that whole frontier for a ready node at every step,
        which is quadratic on large graphs. Counting the unplaced dependencies
        of each node finds ready nodes in time proportional to the nodes plus
        their dependency entries. Each subgraph still takes every node of its
        kind whose dependencies are placed, so the node sets match. Fusion
        groups need no extra step: every callable node is counted from the
        start, and their constraints are already in deps.
        """
        pending = {
            node: len(self.deps[node])
            for node in self.module.graph.nodes
            if node.op in CALLABLE_NODE_OPS
        }
        dependents: Dict[torch.fx.Node, List[torch.fx.Node]] = defaultdict(list)
        for node in pending:
            for dep in self.deps[node]:
                dependents[dep].append(node)

        ready = {
            is_acc: deque(
                node
                for node, count in pending.items()
                if count == 0 and (node in self.acc_nodes) == is_acc
            )
            for is_acc in (False, True)
        }
        acc_subgraph = not ready[False]
        current_subgraph_nodes: List[torch.fx.Node] = []
        subgraphs: List[Subgraph] = []
        remaining = len(pending)
        while remaining:
            if not ready[acc_subgraph]:
                if not current_subgraph_nodes:
                    raise FxNetSplitterInternalError("Subgraph can't be empty")
                subgraphs.append(
                    Subgraph(is_acc=acc_subgraph, nodes=current_subgraph_nodes)
                )
                acc_subgraph = not acc_subgraph
                current_subgraph_nodes = []
                continue

            node = ready[acc_subgraph].popleft()
            current_subgraph_nodes.append(node)
            remaining -= 1
            for user in dependents[node]:
                pending[user] -= 1
                if pending[user] == 0:
                    ready[user in self.acc_nodes].append(user)

        if current_subgraph_nodes:
            subgraphs.append(
                Subgraph(is_acc=acc_subgraph, nodes=current_subgraph_nodes)
            )
        if not subgraphs:
            raise FxNetSplitterInternalError("Couldn't create subgraphs")
        return subgraphs


@with_new_validator_state  # type: ignore[misc, unused-ignore]
def partition(
    gm: torch.fx.GraphModule,
    min_block_size: int = MIN_BLOCK_SIZE,
    torch_executed_ops: Collection[Target] = set(),
    torch_executed_modules: Collection[str] = set(),
    require_full_compilation: bool = REQUIRE_FULL_COMPILATION,
    skip_fusion: bool = False,
    assume_full_support: bool = False,
) -> Tuple[torch.fx.GraphModule, OpSupportTester]:
    """Partition an FX GraphModule with aten ops into TRT engines
    Partitioning is based on converter operator support

    Args:
        gm: FX GraphModule to partition
        min_block_size: Minimum number of operators per TRT-Engine Block
        torch_executed_ops: Collection of operations to run in Torch, regardless of converter coverage
        torch_executed_modules: Collection of modules to run in Torch
        require_full_compilation: Require that all computational operators be run in TRT
        skip_fusion: Skip fusions found by FxNetAccFusionsFinder
        assume_full_support: Skip repeated support/dependency discovery because
            the caller already verified that every computational op is supported
    Returns:
        torch.fx.GraphModule, OpSupportTester
    """
    # Ensure graph is clean prior to partitioning
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()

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

    # Construct
    supported_ops = OpSupportTester(
        torch_executed_ops=torch_executed_ops,
        torch_executed_modules=torch_executed_modules,
    )
    partitioner = TRTPartitioner(
        gm,
        supported_ops,
        min_block_size=min_block_size,
        require_full_compilation=require_full_compilation,
        skip_fusion=skip_fusion,
        assume_full_support=assume_full_support,
    )

    partitioned_graph = partitioner.partition_graph()

    supported_ops.print_support_overview(partitioner.num_trt_accelerated_subgraphs)

    return partitioned_graph, supported_ops
