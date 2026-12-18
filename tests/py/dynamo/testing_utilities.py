# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest
from copy import deepcopy
from functools import partial
from typing import Any, List, Optional, Sequence, Set

import torch
from torch._dynamo.utils import detect_fake_mode
from torch._functorch.aot_autograd import aot_export_joint_simple
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt._utils import trt_rtx_targets_turing
from torch_tensorrt.dynamo import partitioning
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._TRTInterpreter import (
    set_rtx_compute_capabilities,
)
from torch_tensorrt.dynamo.lowering import (
    get_decompositions,
    post_lowering,
    repair_input_aliasing,
)

DECIMALS_OF_AGREEMENT = 4


def grouped_mm_kernel_requirements_missing() -> Optional[str]:
    """What this machine lacks for the grouped GEMM kernel, or None.

    Reads the machine directly, not through the converter's own check, so a check that
    wrongly declines fails the kernel tests instead of skipping them.
    """
    import importlib.util

    import torch_tensorrt
    from packaging.version import Version

    if not torch_tensorrt.ENABLED_FEATURES.qdp_plugin:
        return "TensorRT plugins (tensorrt.plugin) are not available"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        return "it needs a GPU with compute capability 8.0 or newer"
    try:
        import triton
    except ImportError:
        return "Triton is not installed"
    needed = "3.7" if torch.cuda.get_device_capability() == (11, 0) else "3.5"
    if Version(triton.__version__) < Version(needed):
        return f"it needs Triton {needed} or newer; found {triton.__version__}"
    # Older cuda-python releases have cuda.cuda and no cuda.bindings.
    for module in ("cuda.bindings", "cuda.cuda"):
        try:
            if importlib.util.find_spec(module) is not None:
                return None
        except (ImportError, ValueError):
            continue
    return "cuda-python is not installed"


def builder_config_for_current_gpu(builder: Any) -> Any:
    """Return a builder config for a hand-built plan that runs on the current GPU.

    The TensorRT-RTX default targets do not include Turing (SM 7.5), so a plan built
    with a default config does not deserialize there. Target the current GPU, as a
    Torch-TensorRT build does.
    """
    config = builder.create_builder_config()
    if ENABLED_FEATURES.tensorrt_rtx:
        set_rtx_compute_capabilities(config, None)
    return config


def convertible_gemm_dtype() -> torch.dtype:
    """Return the dtype for a test GEMM (nn.Linear, matmul) that must convert.

    TensorRT-RTX has no FP32 GEMM on Turing (SM 7.5), so an FP32 GEMM does not convert
    there: it runs in PyTorch, or an entry point with no partitioner rejects it. A test
    that is not about FP32 uses FP16 on Turing instead.
    """
    return torch.float16 if trt_rtx_targets_turing() else torch.float32


def fx_dynamo_testing_backend(
    gm: torch.fx.GraphModule,
    sample_inputs: Sequence[torch.Tensor],
    *,
    store_intermediate_graphs: List,
    min_block_size: int = 3,
    torch_executed_ops: Sequence[str] = set(),
    use_fast_partitioner: bool = True,
    use_fp32_acc: bool = False,
    decompose_attention: bool = False,
):
    """Helper Dynamo backend exclusively for testing"""
    custom_backend = partial(
        compile_module_testing,
        store_intermediate_graphs=store_intermediate_graphs,
        min_block_size=min_block_size,
        torch_executed_ops=torch_executed_ops,
        use_fast_partitioner=use_fast_partitioner,
    )

    settings = CompilationSettings(
        min_block_size=min_block_size,
        torch_executed_ops=torch_executed_ops,
        use_fast_partitioner=use_fast_partitioner,
        use_fp32_acc=use_fp32_acc,
        decompose_attention=decompose_attention,
    )

    fake_mode = detect_fake_mode(sample_inputs)

    # Place backend tracing within FakeTensor context allowing nonfake Tensors
    with (
        unittest.mock.patch.object(fake_mode, "allow_non_fake_inputs", True),
        fake_mode,
    ):
        repair_input_aliasing(gm, settings)

        # Invoke AOTAutograd to translate operators to aten
        gm = aot_export_joint_simple(
            gm,
            sample_inputs,
            trace_joint=False,
            decompositions=get_decompositions(
                decompose_attention=decompose_attention,
                use_fp32_acc=use_fp32_acc,
            ),
        )

        gm = post_lowering(gm, settings)

        trt_compiled = custom_backend(
            gm,
            sample_inputs,
        )
        return trt_compiled


def compile_module_testing(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[torch.Tensor],
    *,
    store_intermediate_graphs: List,
    min_block_size: int = 3,
    torch_executed_ops: Sequence[str] = str(),
    use_fast_partitioner: bool = True,
) -> torch.fx.GraphModule:
    """Helper compiler exclusively for testing"""
    if use_fast_partitioner:
        partitioned_module, _ = partitioning.fast_partition(
            gm,
            min_block_size=min_block_size,
            torch_executed_ops=torch_executed_ops,
        )
    else:
        partitioned_module, _ = partitioning.global_partition(
            gm,
            min_block_size=min_block_size,
            torch_executed_ops=torch_executed_ops,
        )

    # Store intermediate graph from partitioned module
    store_intermediate_graphs.append(partitioned_module)

    return partitioned_module


def same_output_format(trt_output, torch_output, enforce_tensor_type=True):
    """Determines whether two objects containing Tensors have the same format

    ((Tensor, Tensor), Tensor) and (Tensor (Tensor, Tensor)) do not
    have the same format, for example.

    Args:
        trt_output: TensorRT output
        torch_output: Torch output
        enforce_tensor_type: Whether to enforce Tensor type equivalence
    Returns:
        bool: True if the outputs have the same format
    """
    # For each encountered collection type, ensure the torch and trt outputs agree
    # on type and size, checking recursively through all member elements.
    if isinstance(trt_output, tuple):
        return (
            isinstance(torch_output, tuple)
            and (len(trt_output) == len(torch_output))
            and all(
                same_output_format(trt_entry, torch_entry, enforce_tensor_type)
                for trt_entry, torch_entry in zip(trt_output, torch_output)
            )
        )
    elif isinstance(trt_output, list):
        return (
            isinstance(torch_output, list)
            and (len(trt_output) == len(torch_output))
            and all(
                same_output_format(trt_entry, torch_entry, enforce_tensor_type)
                for trt_entry, torch_entry in zip(trt_output, torch_output)
            )
        )
    elif isinstance(trt_output, dict):
        return (
            isinstance(torch_output, dict)
            and (len(trt_output) == len(torch_output))
            and (trt_output.keys() == torch_output.keys())
            and all(
                same_output_format(
                    trt_output[key], torch_output[key], enforce_tensor_type
                )
                for key in trt_output.keys()
            )
        )
    elif isinstance(trt_output, set) or isinstance(trt_output, frozenset):
        raise AssertionError(
            "Unsupported output type 'set' encountered in output format check."
        )
    elif enforce_tensor_type:
        return type(trt_output) is type(torch_output)
    else:
        return True


def lower_graph_testing(
    fx_graph: torch.fx.GraphModule,
    inputs: Any,
    *,
    expected_ops: Set = set(),
    unexpected_ops: Set = set(),
    min_block_size: int = 3,
    torch_executed_ops: Sequence[str] = set(),
    testing_partitioning: bool = False,
    use_fast_partitioner: bool = True,
    use_fp32_acc: bool = False,
    decompose_attention: bool = False,
):
    """Helper function to assist with graph lowering for testing of Dynamo compile

    Args:
        fx_graph: Graph to lower
        inputs: Input values to the FX graph
        expected_ops: Operations to be expected in the lowered graph
        unexpected_ops: Operations not to be expected in the lowered graph
        min_block_size: Minimum number of operators per TRT-Engine Block
        torch_executed_ops: Sequence of operations to run in Torch, regardless of converter coverage
        testing_partitioning: Whether partitioning is being tested (to analyze only TRT-supported ops)
        use_fast_partitioner: Whether to use the fast or global partitioner
        use_fp32_acc: Enable FP32 accumulation for FP16 matmul layers while retaining FP16 inputs
            and outputs. When combined with decompose_attention=True, the complete decomposed FP16
            scaled dot product attention calculation runs in FP32 and only its final output is cast
            back to FP16. This option has no effect on FP32 or BF16 inputs.
        decompose_attention: Whether to decompose attention layers into smaller operations instead
            of using the attention converters. When combined with use_fp32_acc=True, decomposed FP16
            attention keeps its intermediate calculation in FP32 and casts only the final output
            back to FP16.
    Returns:
        If testing_partitioning:
            List[torch.fx.GraphModule], Set, Set: List of partitioned graph outputs, unexpected ops seen, expected ops unseen
        Else:
            Set, Set: unexpected ops seen and expected ops unseen (If the run was successful, both sets should be empty)
    """
    # Trace module and set up custom backend to track intermediate graphs
    partitioned_graphs = []
    custom_backend = partial(
        fx_dynamo_testing_backend,
        store_intermediate_graphs=partitioned_graphs,
        min_block_size=min_block_size,
        torch_executed_ops=torch_executed_ops,
        use_fast_partitioner=use_fast_partitioner,
        use_fp32_acc=use_fp32_acc,
        decompose_attention=decompose_attention,
    )

    # Invoke compilation
    compiled_graph = torch.compile(fx_graph, backend=custom_backend)
    compiled_graph(*inputs)

    unexpected_ops_seen = set()
    expected_ops_seen = set()

    def classify_node(node: torch.fx.Node):
        if node.target in unexpected_ops:
            unexpected_ops_seen.add(node.target)
        elif node.target in expected_ops:
            expected_ops_seen.add(node.target)

    # Iterate over intermediate graphs, attempt to match nodes
    # If an unexpected or expected op is encountered, register it
    for fx_module in partitioned_graphs:
        # For each function call in the set of graph nodes, classify the node
        for top_level_node in fx_module.graph.nodes:
            if top_level_node.op == "call_function" and not testing_partitioning:
                classify_node(top_level_node)
            elif top_level_node.op == "call_module" and (
                not testing_partitioning
                or not use_fast_partitioner
                or ("_run_on_acc_" in top_level_node.target)
            ):
                for node in fx_module.get_submodule(top_level_node.target).graph.nodes:
                    classify_node(node)

    # Return unexpected ops seen and expected ops unseen
    # If the run was successful, both sets should be empty
    expected_ops_unseen = expected_ops.difference(expected_ops_seen)

    if testing_partitioning:
        return unexpected_ops_seen, expected_ops_unseen, partitioned_graphs

    else:
        return unexpected_ops_seen, expected_ops_unseen
