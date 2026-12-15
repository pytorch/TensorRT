# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import collections.abc
import copy
import gc
import logging
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import tensorrt as trt
import torch
from torch.export import ExportedProgram
from torch.fx.experimental.proxy_tensor import unset_fake_temporarily
from torch_tensorrt._enums import dtype
from torch_tensorrt._features import needs_refit
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo import partitioning
from torch_tensorrt.dynamo._exporter import inline_torch_modules
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._conversion import infer_module_output_dtypes
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS as CONVERTERS,
)
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    with_new_validator_state,
)
from torch_tensorrt.dynamo.conversion._TRTInterpreter import TRTInterpreter
from torch_tensorrt.dynamo.conversion.truncate_double import repair_double_inputs
from torch_tensorrt.dynamo.lowering import (
    clean_up_graph_after_modifications,
    post_lowering,
    pre_export_lowering,
    remove_alias_from_exported_program,
)
from torch_tensorrt.dynamo.lowering._export_with_decomps import (
    maybe_run_decompositions,
)
from torch_tensorrt.dynamo.lowering.passes.use_fp32_pointwise import (
    use_fp32_pointwise,
)
from torch_tensorrt.dynamo.runtime._serialized_engine_layout import (
    ENGINE_IDX,
    SERIALIZED_METADATA_IDX,
    create_cpp_engine,
)
from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import TorchTensorRTModule
from torch_tensorrt.dynamo.runtime._TRTEngine import TRTEngine
from torch_tensorrt.dynamo.utils import (
    check_module_output,
    get_torch_inputs,
    to_torch_device,
    to_torch_tensorrt_device,
)
from torch_tensorrt.logging import TRT_LOGGER

logger = logging.getLogger(__name__)


@needs_refit  # type: ignore[misc]
def construct_refit_mapping(
    module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    settings: CompilationSettings = CompilationSettings(),
) -> dict[str, np.ndarray]:
    """Find out the weight mapping between weight in exported program and TensorRT engine
    Args:
        module: FX GraphModule to interpret
        inputs: Sequence of Tensors representing inputs to the module
        settings: Compilation settings
    Returns:
        Mapping from weight name in TensorRT to actual weight value in np.ndarray
    """
    # The engine was built from the rewritten graph, so map weights from that graph.
    module = use_fp32_pointwise(module, settings)

    output_dtypes = infer_module_output_dtypes(
        module,
        truncate_double=settings.truncate_double,
    )

    # Use Interpreter
    interpreter = TRTInterpreter(
        module,
        inputs,
        output_dtypes=output_dtypes,
        compilation_settings=settings,
    )
    interpreter._construct_trt_network_def()
    weight_refit_map: dict[str, torch.Tensor] = interpreter.ctx.weight_refit_map

    return weight_refit_map


@needs_refit  # type: ignore[misc]
def _refit_single_trt_engine_with_gm(
    new_gm: torch.fx.GraphModule,
    old_engine: trt.ICudaEngine,
    input_list: Sequence[Any],
    settings: CompilationSettings = CompilationSettings(),
) -> None:
    """
    Refit a TensorRT Engine in place
    """

    with unset_fake_temporarily():
        refitted = set()
        refitter = trt.Refitter(old_engine, TRT_LOGGER)
        weight_list = refitter.get_all_weights()

        mapping = construct_refit_mapping(new_gm, input_list, settings)
        trt_wt_location = trt.TensorLocation.HOST
        for layer_name in weight_list:
            if layer_name not in mapping:
                message = f"{layer_name} is not found in weight mapping"
                if settings.grouped_mm_kernel and any(
                    node.target == torch.ops.aten._grouped_mm.default
                    for node in new_gm.graph.nodes
                ):
                    message += (
                        ": the new weights module was converted differently from the "
                        "engine, for example because the grouped GEMM kernel takes "
                        "aten._grouped_mm now but did not at compile. Compile the "
                        "module again."
                    )
                raise AssertionError(message)
            # Use Tensor to create weights
            weight = mapping[layer_name]
            trt_dtype = dtype._from(weight.dtype).to(trt.DataType)
            count = torch.numel(weight)
            if refitter.get_weights_prototype(layer_name).dtype == trt.DataType.INT4:
                # INT4 weights are recorded packed, two values per byte.
                trt_dtype, count = trt.DataType.INT4, 2 * count
            trt_wt_tensor = trt.Weights(trt_dtype, weight.data_ptr(), count)
            if not refitter.set_named_weights(
                layer_name, trt_wt_tensor, trt_wt_location
            ):
                expected = refitter.get_weights_prototype(layer_name)
                raise AssertionError(
                    f"TensorRT refused the new weight for {layer_name}: the engine "
                    f"holds {expected.size} {expected.dtype}, the new weight is "
                    f"{trt_wt_tensor.size} {trt_dtype}"
                )
            refitted.add(layer_name)

        if len(refitted) != len(weight_list):
            logger.warning("Not all weights have been refitted!!!")

        if not refitter.refit_cuda_engine():
            logger.error("Error: failed to refit new weights.")
            raise AssertionError("Refitting failed.")


@needs_refit  # type: ignore[misc]
@with_new_validator_state  # type: ignore[misc, unused-ignore]
def refit_module_weights(
    compiled_module: torch.fx.GraphModule | ExportedProgram,
    new_weight_module: ExportedProgram,
    arg_inputs: Optional[Tuple[Any, ...]] = None,
    kwarg_inputs: Optional[dict[str, Any]] = None,
    verify_output: bool = False,
    in_place: bool = False,
) -> torch.fx.GraphModule:
    """
    Refit a compiled graph module with ExportedProgram. This performs weight updates in compiled_module without recompiling the engine.

    Args:
        compiled_module: compiled TensorRT module that needs to be refitted.
                        This compiled_module should be compmiled by torch_tensorrt.dynamo.compile
                        or load it from disk using trt.load.
        new_weight_module: exported program with the updated weights. This one should have the same model architecture as the compiled module.
        arg_inputs: sample arg inputs. Optional, needed if output check
        kwarg_inputs: sample kwarg inputs. Optional, needed if output check
        verify_output: whether to verify output of refitted module
    Returns:
        A new compiled TensorRT module that has the updated weights.
    Raises:
        RuntimeError: if autocast compiled the module and the new weights need ops in
            FP32 that the engine runs in the low precision type, or the new graph lacks
            ops that autocast kept in FP32 for their constants. Compile the model again.
            An engine saved by an earlier version kept no ops in FP32 for their
            constants, so it raises too when its new weights, or numbers in the
            graph such as the -1e9 of x.clamp(min=-1e9), become inf in the low
            precision type, and must be compiled again.
        AssertionError: if in_place is True and the new weights cannot go into the
            compiled engines, for example because fewer operations of new_weight_module
            can run in TensorRT than min_block_size. Compile the module again in that
            case. In the min_block_size case with in_place False, the new graph is
            returned to run in PyTorch.
    """
    inline_module = False
    if isinstance(compiled_module, ExportedProgram):
        compiled_module = compiled_module.module()

    if len(list(compiled_module.named_children())) == 0:
        inline_module = True

    if not in_place:
        compiled_module = copy.deepcopy(compiled_module)
    elif inline_module:
        raise AssertionError(
            "Exported program does not support modifying in place. Please set in_place to false and use the returned graph module."
        )

    # Get the settings and check the setting to be uniform
    settings: Optional[CompilationSettings] = None
    if inline_module:
        # Obtain the settings
        compiled_submodules = [
            (name.replace("_engine", ""), engine)
            for name, engine in compiled_module.__dict__.items()
            if "engine" in name
        ]
        # [('_run_on_acc_0', inline_module)]
        encoded_metadata = compiled_submodules[0][1].__getstate__()[0][
            SERIALIZED_METADATA_IDX
        ]
        assert (
            encoded_metadata != ""
        ), "The engine provided is either not refittable or was built with a version of Torch-TensorRT that is too old, please recompile using the latest version"
        settings = TorchTensorRTModule.decode_metadata(encoded_metadata)["settings"]
        # Handle torch modules
        compiled_submodules_map = dict(compiled_submodules)
        for name, submodule in compiled_module.named_children():
            compiled_submodules_map[name] = submodule

    else:
        # Handle torch modules
        compiled_submodules_map = {}
        guard_fn_modules = []
        for name, submodule in compiled_module.named_children():
            if (
                not isinstance(
                    submodule,
                    (TorchTensorRTModule, torch.nn.modules.module.Module),
                )
                or "_run_on_gpu" in name
            ):
                continue

            # When we re-export the graph module, torch.export._unlift.GuardsFn modules are being added as submodules.
            if isinstance(submodule, torch.export._unlift.GuardsFn):
                guard_fn_modules.append(name)
                continue

            # Torch-executed children have no engine to read settings from
            if "_run_on_acc" not in name:
                continue
            # Obtain the settings

            compiled_submodules = [
                (name.replace("_engine", ""), engine)
                for name, engine in submodule.__dict__.items()
                if "engine" in name
            ]

            settings = None
            try:
                # If the gm is not inlined or transformed by retracing, the settings is stored in the submodule
                settings = submodule.settings
            except AttributeError:

                encoded_metadata = [
                    engine for name, engine in compiled_submodules if name == "engine"
                ][0].__getstate__()[0][SERIALIZED_METADATA_IDX]
                assert (
                    encoded_metadata != ""
                ), "The engine provided is either not refittable or was built with a version of Torch-TensorRT that is too old, please recompile using the latest version"
                settings = TorchTensorRTModule.decode_metadata(encoded_metadata)[
                    "settings"
                ]

            compiled_submodules_map[name] = submodule

        # Delete the guard fn modules to avoid the guard fn modules being refitted
        # First, remove nodes in the graph that reference the guard function modules
        for node in list(compiled_module.graph.nodes):
            if node.op == "call_module" and node.target in guard_fn_modules:
                compiled_module.graph.erase_node(node)

        # Now delete the submodules themselves
        for guard_fn_module_name in guard_fn_modules:
            # delattr(compiled_module, guard_fn_module_name)
            compiled_module.delete_submodule(guard_fn_module_name)

        # Clean up the graph
        clean_up_graph_after_modifications(compiled_module)

    assert settings is not None

    from torch_tensorrt.dynamo.region_compilation import RegionError, get_region_records

    if get_region_records(compiled_module):
        raise RegionError(
            "A model compiled with regions cannot be refitted; compile it again "
            "with the new weights"
        )

    assert (
        not settings.immutable_weights
    ), "Refitting is not enabled. Please recompile the engine with immutable_weights=False."

    device = to_torch_tensorrt_device(settings.device)
    if arg_inputs:
        if not isinstance(arg_inputs, collections.abc.Sequence):
            # Prepare torch_trt inputs
            arg_inputs = [arg_inputs]
        torch_inputs = get_torch_inputs(arg_inputs, device)

    torch_kwarg_inputs: Any = {}
    if kwarg_inputs:
        torch_kwarg_inputs = get_torch_inputs(kwarg_inputs, device)
    runtime = trt.Runtime(TRT_LOGGER)
    if not isinstance(new_weight_module, ExportedProgram):
        raise AssertionError(
            f"Input graph should be an ExportedProgram but got type {type(new_weight_module)}"
        )
    new_weight_module = pre_export_lowering(new_weight_module, settings, refit=True)
    new_weight_module = maybe_run_decompositions(new_weight_module, settings)
    new_weight_module = remove_alias_from_exported_program(new_weight_module)
    new_gm = new_weight_module.module()

    logger.debug("Input graph: " + str(new_gm.graph))
    # Apply lowering on the graph module

    new_gm = post_lowering(new_gm, settings)

    logger.debug("Lowered Input graph: " + str(new_gm.graph))

    # Set torch-executed ops
    CONVERTERS.set_compilation_settings(settings)

    # Check the number of supported operations in the graph
    num_supported_ops, total_ops = partitioning.get_graph_converter_support(
        new_gm, settings.torch_executed_ops, settings.torch_executed_modules
    )

    # Matches compile, which builds an engine for a fully supported graph however
    # small it is under require_full_compilation.
    if num_supported_ops == 0 or (
        num_supported_ops < settings.min_block_size
        and not settings.dryrun
        and not (settings.require_full_compilation and num_supported_ops == total_ops)
    ):
        # An in-place refit would leave the compiled module's engines with their old
        # weights, so it fails instead of returning the new graph.
        if in_place:
            raise AssertionError(
                "New weights module is not compatible with previously compiled "
                f"Torch-TensorRT module: {num_supported_ops} of its {total_ops} "
                "operations can run in TensorRT, fewer than min_block_size "
                f"({settings.min_block_size}), so its engines cannot be refitted. "
                "Compile it again."
            )
        logger.warning(
            f"{num_supported_ops} supported operations detected in subgraph containing {total_ops} computational nodes. "
            f"Skipping this subgraph, since min_block_size was detected to be {settings.min_block_size}"
        )
        return new_gm
    else:
        logger.debug(
            f"Detected support for {num_supported_ops} operators out of {total_ops} in subgraph."
        )

    # If specified, try using the fast partitioner and fall back to the global one on failure
    if settings.use_fast_partitioner:
        try:
            logger.info("Partitioning the graph via the fast partitioner")
            new_partitioned_module, supported_ops = partitioning.fast_partition(
                new_gm,
                min_block_size=settings.min_block_size,
                torch_executed_ops=settings.torch_executed_ops,
                torch_executed_modules=settings.torch_executed_modules,
                require_full_compilation=settings.require_full_compilation,
                skip_fusion=(num_supported_ops == total_ops),
            )

        except torch.fx.passes.splitter_base.FxNetSplitterInternalError:
            logger.error(
                "Partitioning failed on the subgraph with fast partition. See trace above. "
                "Retrying with global partition.",
                exc_info=True,
            )

            settings.use_fast_partitioner = False

    if not settings.use_fast_partitioner:
        logger.info("Partitioning the graph via the global partitioner")
        new_partitioned_module, supported_ops = partitioning.global_partition(
            new_gm,
            min_block_size=settings.min_block_size,
            torch_executed_ops=settings.torch_executed_ops,
            torch_executed_modules=settings.torch_executed_modules,
            require_full_compilation=settings.require_full_compilation,
        )

    # Done Partition
    if inline_module:
        # Preprocess the partitioned module to be in the same format as the inline module
        inline_torch_modules(new_partitioned_module)
        new_partitioned_module.delete_all_unused_submodules()
        # Check the number of partitions and name
        assert {sm[0] for sm in new_partitioned_module.named_children()} == set(
            compiled_submodules_map.keys()
        ), "New weights module is not compatible with previously compiled Torch-TensorRT module. Compile it again."
    else:
        # Match compiled_module, whose guard fn modules were deleted above
        for name, submodule in list(new_partitioned_module.named_children()):
            if isinstance(submodule, torch.export._unlift.GuardsFn):
                new_partitioned_module.delete_submodule(name)
        # The global partitioner leaves the model's own submodules in place after the engines take over their
        # weights, and release_weights_after_build empties them: compare and refit the ones the graphs use.
        new_partitioned_module.delete_all_unused_submodules()
        used = {
            str(node.target).split(".")[0]
            for node in compiled_module.graph.nodes
            if node.op in ("call_module", "get_attr")
        }
        assert {sm[0] for sm in new_partitioned_module.named_children()} == {
            sm[0] for sm in compiled_module.named_children() if sm[0] in used
        }, "New weights module is not compatible with previously compiled Torch-TensorRT module. Compile it again."
    # 2. TODO: Check the hash of source fx.Graph and new fx.Graph

    # Iterate over all components that can be accelerated
    # Generate the corresponding TRT Module for those
    for name, new_submodule in new_partitioned_module.named_children():
        # Refit each submodule
        # Extract engine from the submodule
        try:
            if inline_module:
                compiled_submodule = compiled_submodules_map[name]
                # If this is a torch module, load the old state_dict
                if "_run_on_acc" not in name:
                    compiled_submodule.load_state_dict(new_submodule.state_dict())
                    continue
                else:
                    engine_info = compiled_submodule.__getstate__()[0]
                    engine = get_engine_from_encoded_engine(
                        engine_info[ENGINE_IDX], runtime
                    )
            else:
                compiled_submodule = getattr(compiled_module, name)
                if "_run_on_acc" not in name:
                    compiled_submodule.load_state_dict(new_submodule.state_dict())
                    continue

                # Rexporting the TRT compiled graph module and loading it back doesn't preserve
                # the instance type; choose the engine handle based on the actual engine object.
                if isinstance(compiled_submodule.engine, TRTEngine):
                    engine = compiled_submodule.engine.cuda_engine
                else:
                    engine_info = compiled_submodule.engine.__getstate__()[0]
                    engine = get_engine_from_encoded_engine(
                        engine_info[ENGINE_IDX], runtime
                    )
        except AttributeError:
            raise AssertionError(
                "The type of graph module is not supported for refitting or two compiled modules do not match."
            )

        # Get the submodule inputs for min, opt, max shapes of the graph inputs
        submodule_inputs = partitioning.construct_submodule_inputs(
            new_submodule, example_tensors=False
        )
        logger.debug(
            "Refitting Submodule name: %s\n",
            str(name),
        )
        assert submodule_inputs is not None
        # Handle long/double inputs if requested by the user
        if settings.truncate_double:
            submodule_inputs = repair_double_inputs(
                new_partitioned_module,
                new_submodule,
                submodule_inputs,
                to_torch_device(settings.device),
                name,
            )
        _refit_single_trt_engine_with_gm(
            new_gm=new_submodule,
            old_engine=engine,
            input_list=submodule_inputs,
            settings=settings,
        )

        # clear EXCLUDE_WEIGHTS flag and set INCLUDE_REFIT flag to make the engine refittable
        serialization_config = engine.create_serialization_config()
        serialization_config.clear_flag(trt.SerializationFlag.EXCLUDE_WEIGHTS)
        # INCLUDE_REFIT flag is only available as of TensorRT 10.14
        if hasattr(trt.SerializationFlag, "INCLUDE_REFIT"):
            serialization_config.set_flag(trt.SerializationFlag.INCLUDE_REFIT)
        serialized_engine = engine.serialize_with_config(serialization_config)
        # Only the plan is needed from here on. Free the refitted copy before the
        # runtime engine is rebuilt from it, so the weights are not on the device twice.
        # The serialization config keeps its engine alive, so it has to go too.
        del engine, serialization_config

        if isinstance(compiled_submodule, TorchTensorRTModule):
            if isinstance(compiled_submodule.engine, TRTEngine):
                # Refit already updated ``cuda_engine`` in place; avoid deserialize (slow).
                new_serialized_engine = bytes(serialized_engine)
                compiled_submodule.serialized_engine = new_serialized_engine
                py_eng = compiled_submodule.engine
                py_eng.serialized_info[ENGINE_IDX] = new_serialized_engine
                py_eng.serialized_engine = new_serialized_engine
            else:
                compiled_submodule.serialized_engine = serialized_engine
                compiled_submodule.engine = None
                compiled_submodule.setup_engine()
        elif inline_module:
            new_engine_info = list(engine_info)
            new_engine_info[ENGINE_IDX] = serialized_engine
            refitted_engine = create_cpp_engine(new_engine_info)
            setattr(compiled_module, f"{name}_engine", refitted_engine)
        elif isinstance(compiled_submodule, torch.nn.Module):
            # Torch retrace module
            new_engine_info = list(engine_info)
            new_engine_info[ENGINE_IDX] = serialized_engine
            refitted_engine = create_cpp_engine(new_engine_info)
            compiled_submodule.engine = refitted_engine
        del serialized_engine
        gc.collect()
        torch.cuda.empty_cache()

    # The global partitioner leaves the PyTorch nodes in the top graph, and they can read
    # state set on the top module itself, such as a folded constant. The loop above only
    # refits the children, so copy that state over too.
    if not settings.use_fast_partitioner and not inline_module:
        with torch.no_grad():
            for node in new_partitioned_module.graph.nodes:
                if node.op != "get_attr" or "." in node.target:
                    continue
                new_value = getattr(new_partitioned_module, node.target)
                if not isinstance(new_value, torch.Tensor):
                    continue
                value = getattr(compiled_module, node.target)
                assert (
                    value.shape == new_value.shape
                ), "New weights module is not compatible with previously compiled Torch-TensorRT module"
                value.copy_(new_value)

    if verify_output and arg_inputs is not None:
        new_gm.to(to_torch_device(settings.device))  # move to device for inference
        _restore_complex_io(new_gm)
        outputs_match = check_module_output(
            new_module=new_gm,
            refitted_module=compiled_module,
            arg_inputs=torch_inputs,
            kwarg_inputs=torch_kwarg_inputs,
        )
        if outputs_match:
            logger.info("Refitting Succeed!")
        else:
            logger.error("Refitting Failed! The outputs do not match.")
    else:
        logger.info("Refitting Completed! Output verification skipped.")

    return compiled_module


def _restore_complex_io(gm: torch.fx.GraphModule) -> None:
    """Make the lowered reference module take and return complex tensors, as the
    compiled module does, so the output check can compare the two.

    The legacy complex rewriter replaces a complex input with a real
    "<name>_unpacked_complex" one, and both complex lowerings return a complex
    output as a real tensor with a trailing dimension of 2.
    """
    graph = gm.graph
    unpacked = {f"{n}_unpacked_complex" for n in gm.meta.get("complex_input_names", [])}
    for node in list(graph.nodes):
        if node.op == "placeholder" and node.name in unpacked:
            with graph.inserting_after(node):
                real = graph.call_function(torch.ops.aten.view_as_real.default, (node,))
            node.replace_all_uses_with(real)
            real.args = (node,)
    output_node = list(graph.nodes)[-1]
    output_arg = output_node.args[0]
    outputs = (
        list(output_arg) if isinstance(output_arg, (list, tuple)) else [output_arg]
    )
    for idx in gm.meta.get("complex_output_indices", []):
        with graph.inserting_before(output_node):
            outputs[idx] = graph.call_function(
                torch.ops.aten.view_as_complex.default, (outputs[idx],)
            )
    output_node.args = (
        (
            type(output_arg)(outputs)
            if isinstance(output_arg, (list, tuple))
            else outputs[0]
        ),
    )
    gm.recompile()


# Util functions -----------
import base64


def get_engine_from_encoded_engine(
    encoded_engine: str, runtime: trt.Runtime
) -> trt.ICudaEngine:
    serialized_engine = base64.b64decode(encoded_engine)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    return engine
