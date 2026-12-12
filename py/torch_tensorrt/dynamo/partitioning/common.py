# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import unset_fake_temporarily
from torch.fx.passes.splitter_base import Subgraph
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo._meta_keys import NUM_SORT_KEY_VALUES, key_chain
from torch_tensorrt.dynamo.utils import (
    COMPLEX_TO_REAL_DTYPE,
    contains_sym_int,
    extract_var_range_info,
    extract_var_range_info_for_profile,
)

if TYPE_CHECKING:
    from ._global_partitioner import TorchTensorRTOperatorSupport

logger = logging.getLogger(__name__)

# Per-profile source-symbol bounds, indexed by optimization-profile index:
#   [ {symbol_name: {"min": int, "opt": int, "max": int}}, ... ]
# Built at the top level from ``Input.profiles`` and the export symbols, then
# propagated to submodule inputs by substituting into their SymInt expressions.
ProfileSourceBounds = List[Dict[str, Dict[str, int]]]

# Ops that communicate with the other ranks are never recomputed: a copy in each engine that reads one would
# make a rank's number of collectives depend on how its graph was split. PyTorch's own check,
# `torch._functorch.partitioners.is_not_collective`, knows only the `_c10d_functional` namespace.
COLLECTIVE_OP_PREFIXES = (
    "_c10d_functional.",
    "c10d_functional.",
    "tensorrt.fused_nccl_",
)


def _build_submodule_profiles(
    input_shape: torch.Size,
    union_min: Sequence[int],
    union_opt: Sequence[int],
    union_max: Sequence[int],
    profile_source_bounds: ProfileSourceBounds,
    num_profiles: int,
) -> Optional[List[Dict[str, Tuple[int, ...]]]]:
    """Evaluate per-profile min/opt/max for a (possibly symbolic) submodule shape.

    For each profile (by index), substitute the profile's source-symbol values
    into each SymInt dim and evaluate. Static dims and dims whose
    symbols cannot be resolved fall back to the union value. Returns an ordered
    list of profile dicts (one per profile index).
    """
    profiles: List[Dict[str, Tuple[int, ...]]] = []
    for i in range(num_profiles):
        sym_bounds = profile_source_bounds[i] if i < len(profile_source_bounds) else {}
        p_min: List[int] = []
        p_opt: List[int] = []
        p_max: List[int] = []
        for d, dim in enumerate(input_shape):
            if isinstance(dim, torch.SymInt):
                try:
                    p_min.append(
                        extract_var_range_info_for_profile(
                            dim, {s: b["min"] for s, b in sym_bounds.items()}
                        )
                    )
                    p_opt.append(
                        extract_var_range_info_for_profile(
                            dim, {s: b["opt"] for s, b in sym_bounds.items()}
                        )
                    )
                    p_max.append(
                        extract_var_range_info_for_profile(
                            dim, {s: b["max"] for s, b in sym_bounds.items()}
                        )
                    )
                except KeyError:
                    # Symbol(s) not present in this profile's source bounds;
                    # fall back to the union range for this dim.
                    p_min.append(int(union_min[d]))
                    p_opt.append(int(union_opt[d]))
                    p_max.append(int(union_max[d]))
            else:
                p_min.append(int(dim))
                p_opt.append(int(dim))
                p_max.append(int(dim))
        profiles.append(
            {
                "min_shape": tuple(p_min),
                "opt_shape": tuple(p_opt),
                "max_shape": tuple(p_max),
            }
        )
    return profiles


def get_node_module_types(node: torch.fx.Node) -> Set[str]:
    """Read qualified module names from export and Dynamo provenance metadata."""
    # torch.export records qualified names, whereas torch.compile's Dynamo
    # graph records the class objects. Keep the original metadata unchanged.
    return {
        (
            f"{module_type.__module__}.{module_type.__qualname__}"
            if isinstance(module_type, type)
            else module_type
        )
        for _, module_type in (node.meta.get("nn_module_stack") or {}).values()
    }


def node_in_torch_executed_module(
    node: torch.fx.Node, torch_executed_modules: Collection[str]
) -> bool:
    """
    Determine whether a node traces through a module that should run in Torch.
    A node matches if any level of its nn_module_stack is one of the torch_executed_modules,
    matched on fully-qualified class name (e.g. "torchvision.models.resnet.BasicBlock").
    Both torch.export's strings and torch.compile's class objects are supported.
    Args:
        node: FX node to check
        torch_executed_modules: Collection of fully-qualified module class names to run in Torch
    Returns:
        True if the node lies within a torch_executed_module, False otherwise
    """
    if not torch_executed_modules:
        return False
    for module_type in get_node_module_types(node):
        if module_type in torch_executed_modules:
            logger.debug(
                f"Excluding node {node.name} from TRT because its module type "
                f"{module_type} is in torch_executed_modules."
            )
            return True
    return False


def sort_key_group(node: torch.fx.Node) -> Optional[Set[torch.fx.Node]]:
    """A stable sort with a recorded key range, with the ops that make its keys, else None.

    The converter checks the range of the keys against those ops, so they must run in the same
    engine (see sort_stable_validator), and every partitioner keeps these nodes in one engine or
    the sort in PyTorch.
    """
    if (
        node.target != torch.ops.aten.sort.stable
        or NUM_SORT_KEY_VALUES not in node.meta
    ):
        return None
    chain = key_chain(node.args[0]) if node.args else None
    return None if chain is None else {node, *chain}


def sort_keys_supported(
    node: torch.fx.Node, is_supported: Callable[[torch.fx.Node], bool]
) -> bool:
    """False for a sort with a sort_key_group when one of its key ops is not supported, and for
    a getitem of such a sort, so that the sort runs in PyTorch.

    A sort that its own converter refuses needs no answer here: getitem_validator then refuses
    its getitems. The support testers ask about the nodes in graph order, so ``is_supported``
    reads the answers already given for the key ops.
    """
    sort = node
    if node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node):
        sort = node.args[0]
    group = sort_key_group(sort)
    return group is None or all(is_supported(n) for n in group if n is not sort)


def add_sort_key_fusions(
    fusions: Dict[torch.fx.Node, Set[torch.fx.Node]],
    nodes: Iterable[torch.fx.Node],
) -> Set[torch.fx.Node]:
    """Makes the sort_key_group of each of ``nodes`` a fusion group of the splitter, joined with
    the groups it shares a node with, so that the splitter puts it in one subgraph.

    sort_keys_supported leaves a sort in ``nodes`` only with all its key ops. A node on a path
    that leaves the group and comes back to it joins the group too, as the splitter's own fusion
    groups take such nodes. Returns the sorts, with the getitems that read them, whose joined
    group holds a node that is not in ``nodes``. The caller keeps them out of TensorRT, finds the
    splitter's fusion groups again without them, and calls this again, until it returns nothing.
    """
    nodes = set(nodes)
    refused: Set[torch.fx.Node] = set()
    groups = {n: g for n in nodes if (g := sort_key_group(n)) is not None}
    if not groups:
        return refused
    order = {n: i for i, n in enumerate(next(iter(groups)).graph.nodes)}
    # When two groups only read themselves once joined, the later one is refused, so the order
    # must not depend on how a set of nodes iterates.
    for node in sorted(groups, key=order.__getitem__):
        group = _with_fusions(groups[node], fusions)
        while path := _read_back(group, fusions, order):
            group = _with_fusions(group | path, fusions)
        # A group that holds a sort refused in this call may fit once the fusion groups are
        # found without that sort, so the next call decides.
        if group & refused:
            continue
        if not group <= nodes:
            logger.debug(
                f"The fusion group of {node.name} and the ops that make its keys would hold "
                "nodes that run outside TensorRT, so aten.sort.stable will not be converted."
            )
            refused.add(node)
            refused.update(u for u in node.users if u.target is operator.getitem)
            continue
        for n in group:
            fusions[n] = group
    return refused


def _with_fusions(
    group: Set[torch.fx.Node], fusions: Dict[torch.fx.Node, Set[torch.fx.Node]]
) -> Set[torch.fx.Node]:
    return group.union(*(fusions[n] for n in group if n in fusions))


def _read_back(
    group: Set[torch.fx.Node],
    fusions: Dict[torch.fx.Node, Set[torch.fx.Node]],
    order: Dict[torch.fx.Node, int],
) -> Set[torch.fx.Node]:
    """The nodes outside ``group`` on a path that leaves it and comes back to it.

    The splitter cannot place the group apart from them, since it would wait for itself. As in
    the splitter's dependencies, a node of a fusion group reads what any node of its group reads,
    and a node that reads one node of a fusion group reads all of it.
    """
    first = min(order[n] for n in group)
    read = set()
    stack = [i for n in group for i in n.all_input_nodes if i not in group]
    while stack:
        node = stack.pop()
        if node in group or node in read:
            continue
        unit = fusions.get(node, {node})
        read |= unit
        # Nodes come in graph order, so a unit before the whole group reads none of it.
        if max(order[n] for n in unit) > first:
            stack.extend(i for n in unit for i in n.all_input_nodes)
    back: Set[torch.fx.Node] = set()
    candidates = sorted(read, key=order.__getitem__)
    while True:
        found = len(back)
        for node in candidates:
            if node not in back and any(
                i in group or i in back for i in node.all_input_nodes
            ):
                back |= fusions.get(node, {node})
        if len(back) == found:
            return back


def sorts_split_from_keys(
    groups: Iterable[Collection[torch.fx.Node]],
    refused: Collection[torch.fx.Node],
) -> Set[torch.fx.Node]:
    """The stable sorts that partitioning put in a TensorRT engine without their keys, with the
    getitems that read them.

    The global partitioner merges partitions without fusion groups and asks about the nodes in
    reverse graph order, so it checks sort_key_group after partitioning instead. ``groups`` are
    the nodes of each proposed TensorRT engine. The caller partitions again with these nodes
    excluded from TensorRT, until none is left. ``refused`` are the nodes excluded so far;
    finding a sort of them in an engine again would make that loop endless, so it raises
    instead.
    """
    split = set()
    for group in groups:
        for node in group:
            key_group = sort_key_group(node)
            if key_group is None:
                continue
            if node in refused:
                raise RuntimeError(
                    f"{node.name} was excluded from TensorRT, but the operator support "
                    "check put it in a TensorRT engine again."
                )
            if not key_group <= set(group):
                logger.debug(
                    f"Partitioning did not put {node.name} in the TensorRT engine that makes "
                    "its keys, so aten.sort.stable will not be converted."
                )
                split.add(node)
                # The partitioner already keeps a getitem with its sort. Excluding the getitems
                # too makes the support overview list them with the reason of their sort.
                split.update(u for u in node.users if u.target is operator.getitem)
    return split


def _example_kwargs(example_tensors: bool, is_shape_tensor: bool) -> Dict[str, Any]:
    """Input kwargs that skip the random example tensor Input makes by default,
    unless it is wanted. A shape tensor keeps its example: it is the shape
    value itself, not random data, and readers such as the tuning sweeper use it."""
    return {} if example_tensors or is_shape_tensor else {"torch_tensor": None}


def construct_dynamic_input(
    input_shape: torch.Size,
    input_dtype: torch.dtype,
    name: str = "",
    is_shape_tensor: bool = False,
    profile_source_bounds: Optional[ProfileSourceBounds] = None,
    num_profiles: int = 0,
    user_symbol_bounds: Optional[Dict[sympy.Symbol, Tuple[int, int]]] = None,
    example_tensors: bool = True,
) -> Input:
    """
    Constructs a torch_tensorrt.Input based on a symbolic input
    Args:
        input_shape: A symbolic shape / regular shape of a tensor (which can have a  mix of SymInt nodes and static values)
        profile_source_bounds: Optional per-profile source-symbol bounds used to
            propagate optimization profiles to this (intermediate) input.
        num_profiles: Number of profiles to emit when ``profile_source_bounds``
            is provided.
        user_symbol_bounds: Optional ``{sym: (min, max)}`` map; forwarded to
            :func:`extract_var_range_info` to fill unbounded exporter uppers.
        example_tensors: Whether the Input carries a random example tensor (see
            :func:`construct_submodule_inputs`).
    Returns:
        A dynamic shaped torch_tensorrt.Input which has the properties of the symbolic shaped input.
    """
    example = _example_kwargs(example_tensors, is_shape_tensor)
    min_shape = []
    opt_shape = []
    max_shape = []
    for d, dim in enumerate(input_shape):
        if isinstance(dim, torch.SymInt):
            min_max_opt = extract_var_range_info(
                dim, user_symbol_bounds=user_symbol_bounds
            )
            unwrapped_min_max_opt: Dict[str, int] = {}
            if "min" not in min_max_opt or min_max_opt["min"] is None:
                logger.warning(
                    f"Dynamic input {name} (shape: {input_shape}) has no min bound for dim {d}, attempting to use a sane default (min: 1). Please set a lower bound using torch._dynamo.mark_dynamic or torch.export.Dim"
                )
                unwrapped_min_max_opt["min"] = 1
            else:
                min_bound = int(min_max_opt["min"])
                unwrapped_min_max_opt["min"] = min_bound

            if "max" not in min_max_opt or min_max_opt["max"] is None:
                fallback_max = max(unwrapped_min_max_opt["min"], 1) * (2**12)
                logger.warning(
                    f"Dynamic input {name} (shape: {input_shape}) has no max bound for dim {d}, attempting to use a sane default (max: max(min({unwrapped_min_max_opt['min']}), 1) * 2^12 = {fallback_max}). Please set an upper bound using torch._dynamo.mark_dynamic or torch.export.Dim"
                )
                unwrapped_min_max_opt["max"] = fallback_max
            else:
                unwrapped_min_max_opt["max"] = min_max_opt["max"]

            # if opt not exist, set it to the mean of min and max
            if "opt" not in min_max_opt or min_max_opt["opt"] is None:
                logger.info(
                    f"Dynamic input {name} (shape: {input_shape}) has no opt target "
                    f"for dim {d}; using the midpoint of min "
                    f"({unwrapped_min_max_opt['min']}) and max "
                    f"({unwrapped_min_max_opt['max']})."
                )
                unwrapped_min_max_opt["opt"] = (
                    unwrapped_min_max_opt["min"]
                    + (unwrapped_min_max_opt["max"] - unwrapped_min_max_opt["min"]) // 2
                )
            else:
                unwrapped_min_max_opt["opt"] = min_max_opt["opt"]

            min_shape.append(unwrapped_min_max_opt["min"])
            opt_shape.append(unwrapped_min_max_opt["opt"])
            max_shape.append(unwrapped_min_max_opt["max"])
        else:
            min_shape.append(dim)
            opt_shape.append(dim)
            max_shape.append(dim)

    for d, (min_dim, opt_dim, max_dim) in enumerate(
        zip(min_shape, opt_shape, max_shape)
    ):
        if not min_dim <= opt_dim <= max_dim:
            raise ValueError(
                f"Invalid optimization profile for input {name!r} at dimension {d}: "
                "expected min <= opt <= max, but got "
                f"min={min_dim}, opt={opt_dim}, max={max_dim}."
            )

    # Multi-profile propagation: emit profiles for this intermediate input by
    # substituting source-symbol values into its SymInt dims.
    if profile_source_bounds and num_profiles:
        profiles = _build_submodule_profiles(
            input_shape,
            min_shape,
            opt_shape,
            max_shape,
            profile_source_bounds,
            num_profiles,
        )
        if profiles is not None:
            try:
                return Input(
                    profiles=profiles,
                    dtype=input_dtype,
                    name=name,
                    is_shape_tensor=is_shape_tensor,
                    **example,
                )
            except (ValueError, TypeError) as e:
                # Non-affine / non-monotonic expressions can yield invalid
                # per-profile bounds; fall back to the single union profile.
                logger.warning(
                    f"Could not propagate optimization profiles to submodule input "
                    f"'{name}' (shape {input_shape}): {e}. Falling back to the union "
                    "range for this input."
                )

    return Input(
        min_shape=min_shape,
        opt_shape=opt_shape,
        max_shape=max_shape,
        dtype=input_dtype,
        name=name,
        is_shape_tensor=is_shape_tensor,
        **example,
    )


def get_input(
    input_shape: torch.Size,
    dtype: torch.dtype,
    name: str = "",
    is_shape_tensor: bool = False,
    profile_source_bounds: Optional[ProfileSourceBounds] = None,
    num_profiles: int = 0,
    user_symbol_bounds: Optional[Dict[sympy.Symbol, Tuple[int, int]]] = None,
    example_tensors: bool = True,
) -> Input:
    """
    Based on type of dimensions in the input_shape, construct regular or dynamic shaped inputs.

    ``user_symbol_bounds`` and ``example_tensors`` are forwarded to
    :func:`construct_dynamic_input`.
    """
    if dtype in COMPLEX_TO_REAL_DTYPE:
        real_dtype = COMPLEX_TO_REAL_DTYPE[dtype]
        real_shape = torch.Size(list(input_shape) + [2])
        logger.info(
            f"Input '{name}' has complex dtype {dtype}. TensorRT does not support complex "
            f"tensors natively; it will be implicitly unpacked to a real tensor of shape "
            f"{real_shape} and dtype {real_dtype} (last dim = [real, imag])."
        )
        dtype = real_dtype
        input_shape = real_shape

    if contains_sym_int(input_shape):
        return construct_dynamic_input(
            input_shape,
            dtype,
            name=name,
            is_shape_tensor=is_shape_tensor,
            profile_source_bounds=profile_source_bounds,
            num_profiles=num_profiles,
            user_symbol_bounds=user_symbol_bounds,
            example_tensors=example_tensors,
        )
    else:
        return Input(
            shape=input_shape,
            dtype=dtype,
            name=name,
            is_shape_tensor=is_shape_tensor,
            **_example_kwargs(example_tensors, is_shape_tensor),
        )


def construct_submodule_inputs(
    module: torch.fx.GraphModule,
    profile_source_bounds: Optional[ProfileSourceBounds] = None,
    num_profiles: int = 0,
    user_symbol_bounds: Optional[Dict[sympy.Symbol, Tuple[int, int]]] = None,
    example_tensors: bool = True,
) -> Sequence[Input]:
    """
    Construct torch_tensorrt Inputs based on the module inputs.
    The module inputs will have meta data which has the shape and dtype info
    Args:
        module: Input FX GraphModule
        profile_source_bounds: Optional per-profile source-symbol bounds. When
            provided (multi-profile compile), each dynamic submodule input gets
            ``profiles`` derived by substituting source symbols into its
            symbolic shape.
        num_profiles: Number of profiles corresponding to
            ``profile_source_bounds``.
        user_symbol_bounds: Optional ``{sym: (min, max)}`` map; forwarded to
            :func:`get_input` to fill unbounded exporter uppers.
        example_tensors: Whether each Input carries a random example tensor in
            ``torch_tensor``, as Input does by default. Building an engine reads
            only shapes and dtypes (with tuning on, the sweeper makes its own
            samples from the specs), and on a large model the examples of all the
            inputs of a part can take hundreds of GiB of host memory, so compile
            and refit pass False. Shape tensors keep their example either way
            (see :func:`_example_kwargs`).
    Returns:
        Sequence of torch_tensorrt.Input's representing inputs to given module
    """
    with unset_fake_temporarily():
        torchtrt_inputs = []
        module_inputs = [
            node for node in module.graph.nodes if node.op == "placeholder"
        ]
        for input in module_inputs:
            if input.meta:
                if "val" in input.meta:
                    input_meta = input.meta["val"]
                    if isinstance(input_meta, (FakeTensor, torch.Tensor)):
                        input_shape = input_meta.size()
                        torchtrt_inputs.append(
                            get_input(
                                input_shape,
                                input_meta.dtype,
                                name=input.name,
                                profile_source_bounds=profile_source_bounds,
                                num_profiles=num_profiles,
                                user_symbol_bounds=user_symbol_bounds,
                                example_tensors=example_tensors,
                            )
                        )
                    elif isinstance(input_meta, torch.SymInt):
                        # Assuming sym_integers | shape inputs always have torch.int64 dtype
                        torchtrt_inputs.append(
                            get_input(
                                [input_meta],
                                torch.int64,
                                name=input.name,
                                is_shape_tensor=True,
                                profile_source_bounds=profile_source_bounds,
                                num_profiles=num_profiles,
                                user_symbol_bounds=user_symbol_bounds,
                                example_tensors=example_tensors,
                            )
                        )
                    elif isinstance(input_meta, torch.SymFloat):
                        # Rank-0 to match the 0-D scalar_tensor inline_trt_modules
                        # materializes for this input at the engine boundary.
                        torchtrt_inputs.append(
                            get_input(
                                [],
                                torch.float32,
                                name=input.name,
                                is_shape_tensor=False,  # Only SymInt inputs are treated as shape tensors
                                user_symbol_bounds=user_symbol_bounds,
                                example_tensors=example_tensors,
                            )
                        )
                    else:
                        raise ValueError(
                            f"The meta val for input node {input.target} is of type : {type(input_meta)}. Supported types: torch.Tensor|FakeTensor|torch.SymInt"
                        )

                elif "tensor_meta" in input.meta:
                    input_meta = input.meta["tensor_meta"]
                    input_shape = input_meta.shape
                    torchtrt_inputs.append(
                        get_input(
                            input_shape,
                            input_meta.dtype,
                            name=input.name,
                            user_symbol_bounds=user_symbol_bounds,
                            example_tensors=example_tensors,
                        )
                    )
                else:
                    raise AssertionError(
                        f"Input {input.name} does not contain val and tensor_meta fields in the metadata. Please ensure you have exported the graph correctly"
                    )
            else:
                raise AssertionError(
                    f"Input {input.name} does not contain metadata. Please ensure you have exported the graph correctly"
                )

        return torchtrt_inputs


def build_profile_source_bounds(
    module: torch.fx.GraphModule,
    top_level_inputs: Sequence[Input],
    num_profiles: int,
) -> ProfileSourceBounds:
    """Map export source symbols to per-profile bounds from top-level inputs.

    For each top-level placeholder whose ``Input`` declares ``profiles``, read the
    export ``SymInt`` for each dynamic dim and record, per profile, the
    ``min_shape`` / ``opt_shape`` / ``max_shape`` value of the corresponding source symbol. The
    result feeds :func:`construct_submodule_inputs` so intermediate engines
    inherit the same profiles (by index) via symbolic substitution.

    Args:
        module: Top-level (partitioned) GraphModule whose placeholders carry the
            export symbolic shapes.
        top_level_inputs: Ordered top-level Inputs (arg inputs followed by kwarg
            inputs), aligned with the module placeholders.
        num_profiles: Number of optimization profiles.
    Returns:
        A list indexed by optimization-profile index:
        ``[{symbol_name: {"min": int, "opt": int, "max": int}}, ...]``
    """
    bounds: ProfileSourceBounds = [{} for _ in range(num_profiles)]
    if not num_profiles:
        return bounds

    placeholders = [n for n in module.graph.nodes if n.op == "placeholder"]
    with unset_fake_temporarily():
        for ph, inp in zip(placeholders, top_level_inputs):
            profiles = getattr(inp, "profiles", None)
            if not profiles:
                continue
            if not ph.meta or "val" not in ph.meta:
                continue
            val = ph.meta["val"]
            if not isinstance(val, (FakeTensor, torch.Tensor)):
                continue
            for d, dim in enumerate(val.size()):
                if not isinstance(dim, torch.SymInt):
                    continue
                expr = dim.node.expr
                # Top-level dynamic dims map directly to a single source symbol.
                if not getattr(expr, "is_symbol", False):
                    continue
                sym_name = expr.name
                for i, prof in enumerate(profiles):
                    if i >= len(bounds) or d >= len(prof["min_shape"]):
                        continue
                    bounds[i][sym_name] = {
                        "min": int(prof["min_shape"][d]),
                        "opt": int(prof["opt_shape"][d]),
                        "max": int(prof["max_shape"][d]),
                    }
    return bounds


def run_shape_analysis(
    parent_module: torch.fx.GraphModule,
    inputs: Sequence[Input],
    kwarg_inputs: Optional[dict[str, Any]] = None,
) -> Tuple[Dict[Any, Sequence[Any]], Dict[Any, Sequence[Any]]]:
    submod_inputs_shape_map: Dict[Any, Sequence[Any]] = {}
    submod_outputs_shape_map: Dict[Any, Sequence[Any]] = {}
    sub_inputs: Sequence[torch.Tensor] = []
    sub_outputs: Sequence[torch.Tensor] = []

    # Register a hook to capture IO shapes for submodules
    def get_submodule_io(
        self: Any, inputs: Sequence[torch.Tensor], outputs: Sequence[torch.Tensor]
    ) -> None:
        nonlocal sub_inputs, sub_outputs
        sub_inputs = inputs
        sub_outputs = outputs
        return

    if kwarg_inputs is None:
        kwarg_inputs = {}
    # Iterate through submodules (both Torch and TRT) and store IO shapes
    for name, _ in parent_module.named_children():
        submodule = getattr(parent_module, name)
        handle = submodule.register_forward_hook(get_submodule_io)
        parent_module(*inputs, **kwarg_inputs)
        handle.remove()
        submod_inputs_shape_map[name] = (
            [input.shape for input in sub_inputs]
            if isinstance(sub_inputs, (tuple, list))
            else [sub_inputs.shape]
        )
        submod_outputs_shape_map[name] = (
            [output.shape for output in sub_outputs]
            if isinstance(sub_outputs, (tuple, list))
            else [sub_outputs.shape]
        )

    return submod_inputs_shape_map, submod_outputs_shape_map


def get_graph_converter_support(
    graph_module: torch.fx.GraphModule,
    torch_executed_ops: Optional[Set[str]] = None,
    torch_executed_modules: Optional[Collection[str]] = None,
) -> Tuple[int, int]:
    """Helper function to get converter support overview pre-partitioning

    Args:
        graph_module: FX GraphModule to determine support for
        verbose: Bool representing whether to print operator support
        torch_executed_ops: Collection of operations to run in Torch, regardless of converter coverage
        torch_executed_modules: Collection of module class names to run in Torch
    Returns:
        The number of supported call_function nodes in the graph
    """
    number_of_supported_nodes, total_functional_nodes, _ = (
        get_graph_converter_support_overview(
            graph_module, torch_executed_ops, torch_executed_modules
        )
    )
    return number_of_supported_nodes, total_functional_nodes


def get_graph_converter_support_overview(
    graph_module: torch.fx.GraphModule,
    torch_executed_ops: Optional[Set[str]] = None,
    torch_executed_modules: Optional[Collection[str]] = None,
) -> Tuple[int, int, "TorchTensorRTOperatorSupport"]:
    """As get_graph_converter_support, but also returns the operator support object,
    which holds *which* operators are unsupported rather than just how many
    """
    from torch_tensorrt.dynamo.region_compilation import is_torch_region_node

    from ._global_partitioner import TorchTensorRTOperatorSupport

    # Instantiate operator support object and module dictionary
    op_support = TorchTensorRTOperatorSupport(
        torch_executed_ops=torch_executed_ops or set(),
        torch_executed_modules=torch_executed_modules or set(),
    )
    module_dict = dict(graph_module.named_modules())

    number_of_supported_nodes = 0
    total_functional_nodes = 0

    # Opaque region calls count as unsupported computation, even when every
    # visible call_function has a converter. Full-support shortcuts use this total.
    for node in graph_module.graph.nodes:
        if node.op == "call_function" or is_torch_region_node(graph_module, node):
            total_functional_nodes += 1

            if op_support.is_node_supported(module_dict, node):
                number_of_supported_nodes += 1

    # Print node support overview prior to partitioning
    op_support.print_support_overview(print_node_support=True)

    return number_of_supported_nodes, total_functional_nodes, op_support


def recompute_input_only_nodes(
    module: torch.fx.GraphModule, subgraphs: List[Subgraph]
) -> List[Subgraph]:
    """Recompute, in each TensorRT subgraph, the weightless values it reads that depend only on graph inputs.

    A model computes the values that depend only on its inputs (an attention mask, rotary cos/sin) before
    its first layer, so they land in the first TensorRT engine and reach every later one as inputs,
    whatever split made it: an operator that runs in PyTorch (the adjacency and global partitioners) or
    the size of an engine (the resource partitioner). Each later TensorRT subgraph that reads such a value
    gets its own copy of the chain that computes it instead. That removes the engine input, which can be
    large (a 4096-token float mask is 64 MiB, read by every layer), and keeps TensorRT's fused attention
    on sm_110 (11.0 to 11.4) building: a layer fed both the mask and cos/sin as inputs needs 0x39174 bytes
    of shared memory, 0x38c00 max.

    This is the rematerialization AOTAutograd's min-cut partitioner does between the forward and backward
    graphs [1], at each engine boundary:

    - Where a chain starts. The min-cut cuts between the graph inputs and the values a boundary needs where
      the fewest bytes cross [2]. Here the cut is at the nodes that read a graph input, which cross as
      they are: that keeps each input a single reader, as GPU-resident ExecuTorch programs
      (`skip_h2d_for_method_inputs`) require, and what they make (padding views, position sums) is the
      small data a mask or cos/sin is expanded from.
    - What a chain may contain. As in `should_ban_recomputation` [3], no op that is impure (random, in
      place, an assert) or a collective; also no op that runs in PyTorch, since TensorRT couldn't build
      its copy, no converted stable sort, whose copy could be cut off from the ops that make its keys,
      and no weight. A weight is told by where it comes from, not its size: a parameter, or a
      constant that constant folding built from one (`w.T`, `w.to(dtype)`). Any other constant is copied
      into each engine that recomputes from it: a buffer (rotary's `inv_freq`), a tensor constant, or a
      value constant folding built without reading a parameter (an attention mask's causal part). One of
      those that is large (an old GPT-2-style max_positions^2 causal buffer) is copied all the same.
    - What a chain costs. As in the min-cut, recomputing a weightless chain is taken to be cheap. PyTorch's
      op classes [4] don't describe these graphs: lowering keeps `aten.matmul`, which isn't among the
      compute-intensive ops (`mm`, `bmm`, ...), and the recomputable allowlist leaves out `matmul` and
      `cat`, which Hugging Face rotary embeddings build cos/sin with.

    A value passed in as a graph input (a mask the caller builds) still arrives as one.

    [1] https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467
    [2] https://github.com/pytorch/pytorch/blob/45f9fe1c9c9997a94cd6e2afd5b93920427b566b/torch/_functorch/partitioners.py#L2491
    [3] https://github.com/pytorch/pytorch/blob/45f9fe1c9c9997a94cd6e2afd5b93920427b566b/torch/_functorch/partitioners.py#L2585
    [4] https://github.com/pytorch/pytorch/blob/45f9fe1c9c9997a94cd6e2afd5b93920427b566b/torch/_functorch/partitioners.py#L3224

    Args:
        module: The graph the subgraphs' nodes are in; the copies are inserted into it.
        subgraphs: Its TensorRT (`is_acc`) and PyTorch subgraphs, best in graph order: from the last one
            back, every chain is then copied from original nodes.

    Returns:
        The subgraphs with the copies in them, without those left empty.
    """
    from torch_tensorrt.dynamo.conversion.impl.quantize import quantize_read_by
    from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
        FOLDED_WITHOUT_PARAMETERS_META,
    )

    graph = module.graph
    on_trt = {n for s in subgraphs if s.is_acc for n in s.nodes}
    # Whether each node is weightless, built by TensorRT, and computed from the graph inputs alone. One
    # pass in graph order, which puts a node's inputs before it: chains can be thousands of nodes deep,
    # too deep to walk recursively.
    input_only: Dict[torch.fx.Node, bool] = {}
    for node in graph.nodes:
        if node.op == "placeholder":
            input_only[node] = True
        elif node.op == "get_attr":
            constant = operator.attrgetter(str(node.target))(module)
            input_only[node] = isinstance(constant, torch.Tensor) and (
                not isinstance(constant, torch.nn.Parameter)
                or bool(node.meta.get(FOLDED_WITHOUT_PARAMETERS_META))
            )
        else:
            input_only[node] = (
                node in on_trt
                and node.op == "call_function"
                and not node.is_impure()  # random, in place, or an assert
                and not str(node.target).startswith(COLLECTIVE_OP_PREFIXES)
                # A copy of a converted sort could be cut off from the ops that make its keys.
                and sort_key_group(node) is None
                and all(input_only[i] for i in node._input_nodes)
            )

    def reads_graph_input(node: torch.fx.Node) -> bool:
        """Whether the node reads a graph input, so later subgraphs are passed its value rather than
        recomputing it: each input keeps a single reader."""
        # A getitem goes with its producer: copied alone, it would make the producer's engine
        # output a tuple. A dequantize goes with its quantize: copied alone, it would make the
        # quantize's int8 values an engine input, which TensorRT-RTX cannot take.
        producer = (
            node.args[0] if node.target is operator.getitem else quantize_read_by(node)
        )
        reads = (
            producer._input_nodes
            if isinstance(producer, torch.fx.Node)
            else node._input_nodes
        )
        return any(i.op == "placeholder" for i in reads)

    where = {n: i for i, s in enumerate(subgraphs) for n in s.nodes}
    order = {
        n: k for k, n in enumerate(graph.nodes)
    }  # subgraph lists aren't in graph order
    values: List[torch.fx.Node] = []
    copied: List[torch.fx.Node] = []
    for j in reversed(range(len(subgraphs))):
        subgraph = subgraphs[j]
        if not subgraph.is_acc:  # PyTorch reads the values as they are
            continue
        copies: Dict[torch.fx.Node, torch.fx.Node] = {}

        def needs_copy(node: torch.fx.Node) -> bool:
            """Whether subgraph j needs its own copy of the node rather than reading the node itself: a
            node of another subgraph that doesn't read a graph input. That includes a constant in another
            global partition, which `fuse_as_graphmodule` would make an engine input; a constant in no
            subgraph is copied into each submodule that reads it by the split itself."""
            return where.get(node, j) != j and not reads_graph_input(node)

        def copy_chain(node: torch.fx.Node, before: torch.fx.Node) -> torch.fx.Node:
            """Copy the chain that computes `node` into subgraph j, ahead of `before`."""
            chain, stack = set(), [node]
            while stack:  # not recursive, for the same reason as `input_only`
                n = stack.pop()
                if n not in chain and n not in copies and needs_copy(n):
                    chain.add(n)
                    stack.extend(n._input_nodes)
            chain_in_order = sorted(chain, key=order.__getitem__)
            for n in chain_in_order:
                with graph.inserting_before(before):
                    copies[n] = graph.node_copy(n, lambda i: copies.get(i, i))
                # Input-only like its original, so the cleanup erases it if left unread.
                input_only[copies[n]] = True
            position = subgraph.nodes.index(before)
            subgraph.nodes[position:position] = [copies[n] for n in chain_in_order]
            copied.extend(chain_in_order)
            return copies.get(node, node)

        for user in sorted(subgraph.nodes, key=order.__getitem__):
            for node in list(user._input_nodes):
                if input_only[node] and needs_copy(node):
                    user.replace_input_with(node, copy_chain(node, user))
                    values.append(node)
    for subgraph in subgraphs:  # the originals and copies nothing reads any more
        for node in reversed(list(subgraph.nodes)):
            if (
                not node.users
                and node.op in ("call_function", "get_attr")
                and input_only.get(node)
            ):
                subgraph.nodes.remove(node)
                graph.erase_node(node)
    if values:
        logger.info(
            f"Recomputed {len(set(values))} input-only values, {len(copied)} nodes in all, in the "
            "TensorRT subgraphs that read them instead of passing them between engines."
        )
    return [s for s in subgraphs if s.nodes]
