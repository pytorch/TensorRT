# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.utils._pytree as pytree
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch_tensorrt._enums import dtype
from torch_tensorrt._utils import is_tegra_platform
from torch_tensorrt.dynamo._low_memory import stop_placing_parameters_on_meta
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes._FakeTensorUpdater import FakeTensorUpdater
from torch_tensorrt.dynamo.lowering.passes._undecomposed_graph import (
    any_needs_undecomposed_graph,
)
from torch_tensorrt.dynamo.lowering.passes.mark_constant_fold_exclusions import (
    mark_constant_fold_exclusions,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    changes_dtype,
    flush_deferred_graph_cleanup,
    iter_control_flow_subgraphs,
    keep_copy,
    node_subgraphs,
    set_defer_graph_cleanup,
    trace_intermediate_node_outputs,
)
from torch_tensorrt.dynamo.tools.weight_mapping import raise_if_mapped_files_changed

from .annotate_fp8_sdpa import annotate_fp8_sdpa
from .batch_cheap_fx_cleanups import batch_cheap_fx_cleanups
from .collapse_high_rank_permutes import collapse_high_rank_permutes
from .complex_decomposition_adapter import (
    complex_decomposition_adapter as _complex_decomposition_adapter_pass,
)
from .complex_graph_rewrite import complex_graph_detection
from .constant_folding import constant_fold
from .decompose_dynamic_slice_scatter import decompose_dynamic_slice_scatter
from .decompose_unsupported_attention import decompose_unsupported_attention
from .decompose_varlen_attention import decompose_varlen_attention
from .eliminate_sym_min_int64_max import eliminate_sym_min_int64_max  # noqa: F401
from .fold_shared_kv_attention import fold_shared_kv_attention
from .fold_slice_into_constant_pad import fold_slice_into_constant_pad
from .force_causal_efficient_attention import force_causal_efficient_attention
from .fuse_pad_into_convolution import fuse_pad_into_convolution
from .fuse_prims_broadcast import fuse_prims_broadcast
from .inline_autocast_regions import inline_autocast_regions, log_kept_regions
from .lower_associative_scan import lower_associative_scan
from .nodeclassifier import record_weight_magnitudes
from .normalize_negative_slice_stop import normalize_negative_slice_stop  # noqa: F401
from .pass_manager import DynamoPassManager
from .preserve_attention_output_layout import preserve_attention_output_layout
from .remove_alias import remove_alias
from .remove_assert_nodes import remove_assert_nodes
from .remove_detach import remove_detach
from .remove_input_alias_fixing_clones import remove_input_alias_fixing_clones
from .remove_num_users_is_0_nodes import remove_num_users_is_0_nodes  # noqa: F401
from .repair_input_as_output import repair_input_as_output
from .replace_fused_rms_norm import replace_fused_rms_norm
from .replace_interleave_stack_with_cat import replace_interleave_stack_with_cat
from .replace_max_pool_with_indices import replace_max_pool_with_indices
from .reset_folded_constructors import reset_folded_constructors
from .rule_based_autocast import rule_based_autocast
from .split_sequence_first_attention_heads import split_sequence_first_attention_heads

pre_lowering_pass_list = [
    remove_detach,
    remove_assert_nodes,
    rule_based_autocast,
    preserve_attention_output_layout,
    replace_interleave_stack_with_cat,
]


def complex_lowering_pass(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Select the complex-numerics lowering by settings flag (issue #4390).

    ``use_complex_decomposition`` routes to PyTorch's upstream decomposition;
    otherwise the legacy hand-rolled rewriter runs.
    """
    if getattr(settings, "use_complex_decomposition", False):
        return _complex_decomposition_adapter_pass(gm, settings)
    return complex_graph_detection(gm, settings)


post_lowering_pass_list = [
    remove_alias,
    replace_fused_rms_norm,
    remove_input_alias_fixing_clones,
    lower_associative_scan,
    mark_constant_fold_exclusions,
    constant_fold,
    repair_input_as_output,
    reset_folded_constructors,
    fuse_prims_broadcast,
    replace_max_pool_with_indices,
    fold_slice_into_constant_pad,
    fuse_pad_into_convolution,
    # One cleanup cycle for non-conflicting node repairs.
    batch_cheap_fx_cleanups,
    complex_lowering_pass,
    fold_shared_kv_attention,
    force_causal_efficient_attention,
    decompose_varlen_attention,
    decompose_unsupported_attention,
    split_sequence_first_attention_heads,
    annotate_fp8_sdpa,
    decompose_dynamic_slice_scatter,
    collapse_high_rank_permutes,
]

if not is_tegra_platform():
    from .fuse_distributed_ops import fuse_distributed_ops

    post_lowering_pass_list.append(fuse_distributed_ops)

ATEN_POST_LOWERING_PASSES = DynamoPassManager.build_from_passlist(
    post_lowering_pass_list
)

ATEN_PRE_LOWERING_PASSES = DynamoPassManager.build_from_passlist(pre_lowering_pass_list)

logger = logging.getLogger(__name__)


LoweringPassSignature = Callable[
    [torch.fx.GraphModule, Sequence[torch.Tensor]], torch.fx.GraphModule
]


def _aten_lowering_pass(
    *args: LoweringPassSignature,
    index: Optional[int] = None,
    **kwargs: Any,
) -> Union[
    LoweringPassSignature, Callable[[LoweringPassSignature], LoweringPassSignature]
]:
    """Adds a lowering pass to the registry, at a specified index if desired

    If no index is specified, the lowering pass is inserted at the end of the list

    Additional keyword arguments can be passed to configure the lowering pass behavior.
    These will be stored as metadata on the pass function.
    """

    def add_lowering_pass(
        lowering_pass: LoweringPassSignature,
    ) -> LoweringPassSignature:
        # Store additional parameters as metadata on the function
        if kwargs:
            lowering_pass._lowering_pass_config = kwargs

        ATEN_POST_LOWERING_PASSES.add_pass_with_index(lowering_pass, index)
        logger.debug(
            f"Added lowering pass {lowering_pass} to list at index {index} with config {kwargs}, current passlist: {ATEN_POST_LOWERING_PASSES}"
        )
        return lowering_pass

    # If there are arguments specified, the decorator may have been called as-is
    if args:
        # The decorator may only be called with the lowering pass
        # The index must be specified as a keyword argument
        if len(args) == 1 and callable(args[0]):
            return add_lowering_pass(args[0])
        else:
            raise AssertionError(
                f"aten_lowering_pass decorator called with invalid arguments {args} "
                "To specify an index to insert the pass, use the keyword 'index='"
            )
    # If no arguments are specified, the decorator was called with keyword arguments
    else:
        return add_lowering_pass


def _remove_lowering_pass(*, index: int) -> None:
    """Removes a lowering pass at a specific index from the registry"""
    ATEN_POST_LOWERING_PASSES.remove_pass_with_index(index)
    logger.debug(
        f"Removed lowering pass at index {index}, current passlist: {ATEN_POST_LOWERING_PASSES}"
    )
    return


def get_lowering_pass_config(lowering_pass: LoweringPassSignature) -> dict[str, Any]:
    """Get the configuration parameters for a lowering pass function

    Args:
        lowering_pass: The lowering pass function

    Returns:
        Dictionary containing the configuration parameters, or empty dict if none
    """
    return getattr(lowering_pass, "_lowering_pass_config", {})


def post_lowering(
    gm: torch.fx.GraphModule,
    settings: CompilationSettings = CompilationSettings(),
    is_branch: bool = False,
) -> torch.fx.GraphModule:
    """Apply post-export lowering and defer code generation until Python execution."""
    stop_placing_parameters_on_meta()
    logging.debug(
        f"Invoking DynamoPassManager and applying lowering passes: {ATEN_POST_LOWERING_PASSES}"
    )
    from torch_tensorrt.dynamo.region_compilation import (
        attach_region_records,
        get_region_records,
    )

    region_records = get_region_records(gm)

    if not isinstance(gm, _LazyGraphModule):
        original_gm = gm
        gm = _LazyGraphModule.from_graphmodule(original_gm)
        # GraphModule reconstruction only copies state referenced by graph nodes.
        # Preserve ExportedProgram metadata and other Torch-TensorRT annotations.
        gm.__dict__.update(original_gm.__dict__)
        gm.recompile()

    fake_mode = torch._export.utils._detect_fake_mode_from_gm(gm)
    fake_tensor_updater = FakeTensorUpdater(gm)
    # Batch DCE/lint/recompile across passes. LazyGraphModule.recompile only marks
    # forward dirty; code generation runs if a caller later executes the module.
    set_defer_graph_cleanup(True)
    try:
        gm = ATEN_POST_LOWERING_PASSES(gm, settings)
        gm = flush_deferred_graph_cleanup(gm)
    finally:
        set_defer_graph_cleanup(False)
    # A pass may return a new module; compilation audits the regions it holds.
    attach_region_records(gm, region_records)
    if fake_mode is not None:
        fake_tensor_updater.incremental_update(fake_mode)
        # The complex decomposition returns a new graph, which that updater does not see. Not
        # for a branch: with metadata TensorRT takes more of them, and it can leave rows of a
        # dynamic output unwritten (NVIDIA/TensorRT#5031).
        is_new = settings.use_complex_decomposition and "complex_input_names" in gm.meta
        if is_new and not is_branch:
            FakeTensorUpdater(gm).incremental_update(fake_mode)

    # A branch shared by several cond nodes is lowered once.
    for branch in dict.fromkeys(iter_control_flow_subgraphs(gm)):
        # torch.export renames nodes of a branch without telling its graph, so a pass
        # could give a new node the same name.
        names = branch.graph._graph_namespace._used_names
        names.update(node.name for node in branch.graph.nodes)
        lowered = post_lowering(branch, settings, is_branch=True)
        # A pass can return a new module instead of editing the branch in place.
        # The cond node was traced against the old one, so take the new module only
        # if its inputs and outputs keep their dtypes and memory layout.
        if lowered is branch or not _same_io(lowered, branch):
            continue
        for name, module in list(gm.named_modules(remove_duplicate=False)):
            if module is branch:
                gm.set_submodule(name, lowered)

    return gm


def _io_values(gm: torch.fx.GraphModule) -> List[Any]:
    """The meta value of each graph input and output, in order."""

    def value(node: Any) -> Any:
        return node.meta.get("val") if isinstance(node, torch.fx.Node) else None

    placeholders = [value(n) for n in gm.graph.nodes if n.op == "placeholder"]
    outputs = [value(n) for n in pytree.tree_leaves(gm.graph.output_node().args)]
    return placeholders + outputs


def _same_io(a: torch.fx.GraphModule, b: torch.fx.GraphModule) -> bool:
    """Whether two modules take and return tensors of the same kind and layout.

    Tensors match when their dtype, device, sizes, strides, storage offset and
    storage size match.
    """

    def same(x: Any, y: Any) -> bool:
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            return not isinstance(x, torch.Tensor) and not isinstance(y, torch.Tensor)
        # A symbolic value that cannot be proven equal counts as different.
        return (
            x.dtype == y.dtype
            and x.device == y.device
            and x.dim() == y.dim()
            and all(statically_known_true(p == q) for p, q in zip(x.shape, y.shape))
            and statically_known_true(
                x.untyped_storage().nbytes() == y.untyped_storage().nbytes()
            )
            and statically_known_true(x.storage_offset() == y.storage_offset())
            and all(
                statically_known_true(p == q) for p, q in zip(x.stride(), y.stride())
            )
        )

    a_values, b_values = _io_values(a), _io_values(b)
    return len(a_values) == len(b_values) and all(map(same, a_values, b_values))


def _get_weights_the_graph_reads(
    ep: torch.export.ExportedProgram,
) -> Dict[str, torch.Tensor]:
    """The program's weights that its graph reads, by name: lifted parameters, buffers and constants whose
    placeholders have users. ``torch.export`` lifts a parameter the module never uses too.
    """
    signature = ep.graph_signature
    names = {
        **signature.inputs_to_parameters,
        **signature.inputs_to_buffers,
        **signature.inputs_to_lifted_tensor_constants,
    }
    weights = {}
    for node in ep.graph.nodes:
        if node.op == "placeholder" and node.users and node.name in names:
            tensor = ep.state_dict.get(
                names[node.name], ep.constants.get(names[node.name])
            )
            if isinstance(tensor, torch.Tensor):
                weights[names[node.name]] = tensor
    return weights


def _raise_if_weights_on_meta(weights: Dict[str, torch.Tensor]) -> None:
    """A model built on ``meta`` whose weights were never loaded or mapped exports fine, then has nothing to
    build an engine from. A weight the graph never reads may stay on ``meta``."""
    on_meta = [name for name, tensor in weights.items() if tensor.is_meta]
    if on_meta:
        raise ValueError(
            f"{len(on_meta)} weights of the program are on the meta device, so they have no values: "
            f"{on_meta[:8]}. Load the model's weights, or map them with "
            "torch_tensorrt.dynamo.tools.map_weights, before exporting it."
        )


def _copy_program(ep: torch.export.ExportedProgram) -> torch.export.ExportedProgram:
    """Copy the graph of an ExportedProgram, sharing its weights."""
    gm = copy.deepcopy(ep.graph_module)
    # The copy renames a node named like a Python builtin, such as input to input_1,
    # which can move other nodes to new names too, such as max_1 to max_2. Give back
    # the names, which the graph signature and autocast_excluded_node_names refer to.
    for old, new in zip(ep.graph.nodes, gm.graph.nodes):
        new.name = old.name
    return ep._update(gm, copy.deepcopy(ep.graph_signature))


def pre_export_lowering(
    ep: torch.export.ExportedProgram,
    settings: CompilationSettings = CompilationSettings(),
    refit: bool = False,
) -> torch.export.ExportedProgram:
    """Apply lowering passes to an ExportedProgram before run_decompositions.

    With refit, autocast keeps the precisions that settings recorded for the engine
    instead of choosing them again.
    """
    stop_placing_parameters_on_meta()
    if ep.dialect == "ATEN" and pre_export_lowering_needs_undecomposed_graph(settings):
        # The program is already decomposed, so a pass that matches an op the
        # decompositions rewrite finds nothing and silently does nothing. This is
        # what trace() with other settings than compile() gives.
        logger.warning(
            "The exported program was already decomposed, but the lowering passes "
            "enabled by these settings need the graph before decompositions (for "
            "example replace_interleave_stack_with_cat, decompose_attention or "
            "enable_autocast), so they may find nothing to rewrite. Pass the same "
            "settings to dynamo.trace as to compile, or export with torch.export."
        )
    weights = _get_weights_the_graph_reads(ep)
    if not settings.dryrun:  # a dry run builds no engine: shapes are enough
        _raise_if_weights_on_meta(weights)
    raise_if_mapped_files_changed(weights.values())
    logging.debug(
        f"Invoking DynamoPassManager and applying lowering passes: {ATEN_PRE_LOWERING_PASSES}"
    )

    from torch_tensorrt.dynamo.region_compilation import (
        is_region_hop,
        normalize_region_scopes,
        region_hop_records,
        validate_region_settings,
    )

    # Extract regions before other passes can move or erase their operations.
    ep = normalize_region_scopes(ep)
    validate_region_settings(settings, region_hop_records(ep.graph_module))

    # Only for rule-based autocast to collect the intermediate node outputs
    if settings.enable_autocast:
        # Autocast inserts casts and changes the dtypes of nodes, so it works on a
        # copy, and the caller's program stays as it was.
        ep = _copy_program(ep)
        # Autocast can give the input of a cast the dtype the cast makes, and the cast
        # would then return its input, see keep_copy. A block such as torch.no_grad or
        # torch.autocast keeps its ops in a graph of its own. Inlining traces the ops of
        # a region again, in other dtypes, so this comes before it.
        for module in ep.graph_module.modules():
            if isinstance(module, torch.fx.GraphModule):
                casts = [node for node in module.graph.nodes if changes_dtype(node)]
                for node in casts:
                    keep_copy(node)
                if casts:
                    module.recompile()
        # Without a low precision type autocast changes nothing, so the regions keep
        # theirs. Inlining comes before calibration and the weight magnitudes, so that
        # they cover the inlined ops. Like inlining, the message about kept regions
        # reads the graph before the later passes change it.
        low_precision_type = settings.autocast_low_precision_type
        if isinstance(low_precision_type, dtype):
            low_precision_type = low_precision_type.to(torch.dtype)
        mode = settings.autocast_model_regions
        if low_precision_type is not None and mode == "keep":
            log_kept_regions(ep.graph_module, low_precision_type)
        elif low_precision_type is not None:
            inline_autocast_regions(
                ep.graph_module,
                include_disabled=mode == "reclassify_all",
                low_precision_type=low_precision_type,
            )
        if settings.autocast_low_precision_type is not None:
            record_weight_magnitudes(ep)
            settings._autocast_refit = refit
        if iter_control_flow_subgraphs(ep.graph_module):
            raise RuntimeError(
                "Autocast does not support models with torch.cond, scan, or while_loop yet: it would cast every "
                "operand of the op, integers included, to the low precision type, and "
                "calibration records values only in the main graph."
            )
        settings.autocast_calibration_trace = trace_intermediate_node_outputs(
            ep.module(),
            settings.autocast_calibration_dataloader,
            [torch.ops.higher_order.wrap_with_autocast],
        )
    elif settings.replace_interleave_stack_with_cat:
        # The stack rewrite also works on a copy, so that the caller's program
        # stays as it was.
        ep = _copy_program(ep)
    gm = ep.graph_module
    # Pre-export passes may enter region bodies; post-lowering treats them as leaves.
    for node in gm.graph.nodes:
        if is_region_hop(node):
            body_target = str(node.args[0].target)
            child = gm.get_submodule(body_target)
            gm.set_submodule(body_target, ATEN_PRE_LOWERING_PASSES(child, settings))
    gm = ATEN_PRE_LOWERING_PASSES(gm, settings)
    for sub in iter_control_flow_subgraphs(gm):
        ATEN_PRE_LOWERING_PASSES(sub, settings)
        _construct_empty_constants(sub)
        # run_decompositions retraces the subgraph's code, not its graph.
        sub.recompile()
    _lift_loop_constants(ep)
    return ep


def _lift_loop_constants(ep: torch.export.ExportedProgram) -> None:
    """Pass tensor constants in loop subgraphs as additional inputs.

    run_decompositions can't functionalize tensor constants in loop subgraphs.
    A while loop's condition and body must both accept the same input list.
    """
    loops = (torch.ops.higher_order.scan, torch.ops.higher_order.while_loop)
    gm = ep.graph_module
    specs = ep.graph_signature.input_specs
    for node in [n for n in gm.graph.nodes if n.target in loops]:
        bodies = node_subgraphs(node)
        constants = [
            (i, n)
            for i, body in enumerate(bodies)
            for n in body.graph.nodes
            if n.op == "get_attr"
            and isinstance(getattr(body, str(n.target), None), torch.Tensor)
        ]
        if not constants:
            continue
        last_inputs = [
            [n for n in body.graph.nodes if n.op == "placeholder"][-1]
            for body in bodies
        ]
        lifted = []
        for owner, constant in constants:
            value = getattr(bodies[owner], str(constant.target))
            target = f"{node.name}_{owner}_{constant.target}"
            # The program's constants come before its user inputs, in the graph as in the signature.
            index = next(
                (i for i, s in enumerate(specs) if s.kind == InputKind.USER_INPUT),
                len(specs),
            )
            placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
            if index < len(placeholders):
                inserting = gm.graph.inserting_before(placeholders[index])
            else:
                inserting = gm.graph.inserting_after(placeholders[-1])
            with inserting:
                outer = gm.graph.placeholder(target)
            outer.meta = dict(constant.meta)
            specs.insert(
                index,
                InputSpec(
                    InputKind.CONSTANT_TENSOR, TensorArgument(outer.name), target
                ),
            )
            ep.constants[target] = value
            for i, body in enumerate(bodies):
                with body.graph.inserting_after(last_inputs[i]):
                    inner = body.graph.placeholder(f"lifted_{target}")
                inner.meta = dict(constant.meta)
                last_inputs[i] = inner
                if i == owner:
                    constant.replace_all_uses_with(inner)
                    body.graph.erase_node(constant)
                    _delete_unread_attr(body, str(constant.target))
            lifted.append(outer)
        additional = node.args[3]
        assert isinstance(additional, (tuple, list))
        node.args = (*node.args[:3], (*additional, *lifted))
        for body in bodies:
            body.recompile()
    gm.recompile()


def _construct_empty_constants(gm: torch.fx.GraphModule) -> None:
    """Make each empty tensor constant of a control-flow subgraph with aten.empty instead.

    run_decompositions can't functionalize a tensor constant in a scan body. An empty one, such as the
    start of a Hugging Face cache, holds no values, so constructing it in place gives the same graph.
    """
    for node in list(gm.graph.nodes):
        if node.op != "get_attr":
            continue
        value = getattr(gm, str(node.target), None)
        if not isinstance(value, torch.Tensor) or value.numel() != 0:
            continue
        with gm.graph.inserting_before(node):
            empty = gm.graph.call_function(
                torch.ops.aten.empty.memory_format,
                (list(value.shape),),
                {"dtype": value.dtype, "device": value.device},
            )
        empty.meta = dict(node.meta)
        node.replace_all_uses_with(empty)
        gm.graph.erase_node(node)
        _delete_unread_attr(gm, str(node.target))


def _delete_unread_attr(gm: torch.fx.GraphModule, target: str) -> None:
    """Delete the module attribute ``target`` once no get_attr node reads it, which the export verifier wants."""
    if any(n.op == "get_attr" and n.target == target for n in gm.graph.nodes):
        return
    owner_name, _, attr = target.rpartition(".")
    owner = gm.get_submodule(owner_name) if owner_name else gm
    if hasattr(owner, attr):
        delattr(owner, attr)


def pre_export_lowering_needs_undecomposed_graph(settings: CompilationSettings) -> bool:
    """Whether pre_export_lowering needs the graph before Torch-TRT decompositions.

    If so, ``dynamo.trace`` exports without them and ``compile`` decomposes after
    pre_export_lowering.
    """
    return bool(any_needs_undecomposed_graph(ATEN_PRE_LOWERING_PASSES.passes, settings))


def dump_lowering_passes() -> str:
    """Returns a string containing the lowering passes"""
    return str(ATEN_POST_LOWERING_PASSES)
