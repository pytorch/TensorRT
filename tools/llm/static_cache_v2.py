# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from typing import List, Optional, Tuple

import torch
import torch.utils._pytree as pytree
from cache_utils import (
    SDPA_OPS,
    add_graph_input,
    create_random_output_tensors,
    get_kv_nodes,
    set_output_spec,
)
from torch.fx import Node
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import (
    _aten_lowering_pass,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)
from torch_tensorrt.dynamo.utils import extract_var_range_info

logger = logging.getLogger(__name__)

# Length of the static KV cache; None ties it to the largest per-call sequence length. Set before
# compiling (the lowering pass has no way to receive arguments).
KV_CACHE_LEN: Optional[int] = None


def add_kv_as_outputs(gm, kv_cache_for_graph: List[Tuple[torch.Tensor, torch.Tensor]]):
    """
    Modifies the graph to add query, key, and value tensors as outputs.

    This function identifies all scaled dot-product attention (SDPA) operations
    in the graph, creates copies of their query, key, and value inputs, and adds
    these copies to the graph's outputs. This allows for accessing these tensors
    externally, which is useful for operations like key-value caching.

    Args:
        graph: The torch.fx.Graph to modify

    Returns:
        None. The graph is modified in-place.
    """
    output_node = next(node for node in gm.graph.nodes if node.op == "output")

    # Get the current output args (typically a tuple)
    current_outputs = output_node.args[0]

    # If the current output is a tuple, extend it with our new outputs
    if isinstance(current_outputs, tuple):
        new_outputs = current_outputs + tuple(kv_cache_for_graph)
    else:
        # If there's only one output or it's not a tuple, create a new tuple
        new_outputs = (current_outputs,) + tuple(kv_cache_for_graph)

    gm.graph.output(new_outputs)
    gm.graph.erase_node(output_node)

    return new_outputs


def add_kv_cache_inputs(gm, fixed_kv: bool = True, kv_cache_len: Optional[int] = None):
    """
    Add key-value tensors, index parameters as inputs to the graph.

    Args:
        gm: The GraphModule to modify
        fixed_kv: Boolean indicating whether to use static tensors for KV cache. Default is True.
        kv_cache_len: Length of the static KV cache. Default (None): the maximum of the dynamic
            sequence-length range, which ties the cache to the largest single call.

    Returns:
        A tuple containing:
        - List of (k_input, v_input) node pairs for each SDPA operation
        - start_idx input node for slicing operations
        - end_idx input node for slicing operations
    """

    def get_static_tensor(tensor: torch.Tensor):
        key_shape = []
        for dim in tensor.shape:
            if isinstance(dim, torch.SymInt):
                min_max_opt = extract_var_range_info(dim)
                key_shape.append(min_max_opt["max"])
            else:
                key_shape.append(dim)

        static_tensor = torch.randn(key_shape, dtype=tensor.dtype, device=tensor.device)
        return static_tensor

    def get_cache_tensor(tensor: torch.Tensor):
        """Cache for ``tensor`` ([B, H, L, D]): its length is ``kv_cache_len`` (decoupled from the
        per-call ``L`` range) and a dynamic batch stays dynamic (same symbol as the new keys).
        """
        if kv_cache_len is None and not isinstance(tensor.shape[0], torch.SymInt):
            return get_static_tensor(tensor)
        seq = kv_cache_len
        if seq is None:
            seq = extract_var_range_info(tensor.shape[2])["max"]
            assert (
                seq is not None
            ), "unable to extract sequence length from kv cache tensor"
        return tensor.new_empty(
            (tensor.shape[0], tensor.shape[1], seq, tensor.shape[3])
        )

    kv_inputs = []
    for key_value in get_kv_nodes(gm):
        k_val = key_value[0].meta["val"]
        v_val = key_value[1].meta["val"]
        if fixed_kv:
            k_val = get_cache_tensor(k_val)
            v_val = get_cache_tensor(v_val)

        # Add new inputs using _add_graph_input
        k_input = add_graph_input(gm, key_value[0].name + "_k_input", k_val)
        v_input = add_graph_input(gm, key_value[1].name + "_v_input", v_val)
        kv_inputs.append((k_input, v_input))

    # Add start_idx and end_idx as inputs
    start_idx_input = add_graph_input(gm, "start_idx", torch.tensor(0))
    end_idx_input = add_graph_input(gm, "end_idx", torch.tensor(1))

    # Get the max sequence length from the first key_cache node. The order of input nodes
    # is: input_ids, key_cache1, value_cache1, key_cache2, value_cache2, start_idx, end_idx
    input_nodes = [node for node in gm.graph.nodes if node.op == "placeholder"]
    # Get the third last input which should be the last value cache node and store the max_seq_len
    input_ids_meta = input_nodes[-3].meta["val"]
    seq_len = input_ids_meta.shape[2]

    if isinstance(seq_len, torch.SymInt):
        min_max_opt = extract_var_range_info(seq_len)
        max_seq_len = min_max_opt["max"]
    else:
        max_seq_len = seq_len

    # Get the ShapeEnv from the existing fake tensors in the graph rather than
    # creating a new one. Using a fresh ShapeEnv causes a KeyError in
    # FakeTensorUpdater because the unbacked symints (u0, u1) are unknown to
    # the FakeTensorMode's ShapeEnv.
    fake_tensors = [
        node.meta["val"]
        for node in gm.graph.nodes
        if "val" in node.meta
        and isinstance(node.meta["val"], torch._subclasses.fake_tensor.FakeTensor)
    ]
    shape_env = fake_tensors[0].fake_mode.shape_env

    # Create symbolic ints for start_idx and end_idx with range [0, seq_len] inclusive
    start_idx_unbacked_symint = shape_env.create_unbacked_symint()
    torch._check(start_idx_unbacked_symint >= 0)
    torch._check(start_idx_unbacked_symint <= max_seq_len)

    end_idx_unbacked_symint = shape_env.create_unbacked_symint()
    torch._check(end_idx_unbacked_symint >= 0)
    torch._check(end_idx_unbacked_symint <= max_seq_len)
    # Set the symbolic ints as the metadata for start_idx and end_idx inputs
    start_idx_input.meta["val"] = start_idx_unbacked_symint
    end_idx_input.meta["val"] = end_idx_unbacked_symint

    # u0/u1 are scalar index values, not tensor shape dimensions, so they will
    # never appear in any output tensor shape. Clear them from the pending list
    # so FakeTensorUpdater doesn't raise PendingUnbackedSymbolNotFound when
    # processing subsequent call_function nodes (placeholder nodes are skipped).
    shape_env.pending_fresh_unbacked_symbols.clear()

    return kv_inputs, start_idx_input, end_idx_input


def create_kv_cache_update_nodes(
    gm, sdpa_node, current_kv_node, incoming_kv_node, start_idx_input, end_idx_input
):
    """
    Create slicing and concatenation nodes for KV cache update.

    This function creates the necessary slicing and concatenation nodes to update the KV cache
    during the generation process. It takes the SDPA node, the current KV cache node, and the
    incoming KV cache node as input.
    Returns:
        for a particular SDPA node, a tuple containing:
        - List of new current KV  nodes
        - List of updated incoming KV cache nodes

    """

    # Create a slice node for key_cache[:,:,:start_idx,:]. The shape of key_cache is batch_size x num_heads x seq_len x head_dim
    with gm.graph.inserting_before(sdpa_node):
        slice_1 = gm.graph.create_node(
            "call_function",
            torch.ops.aten.slice.Tensor,
            args=(incoming_kv_node,),
            kwargs={},
        )
        slice_2 = gm.graph.create_node(
            "call_function", torch.ops.aten.slice.Tensor, args=(slice_1, 1), kwargs={}
        )
        slice_3 = gm.graph.create_node(
            "call_function",
            torch.ops.aten.slice.Tensor,
            args=(slice_2, 2, None, start_idx_input),
            kwargs={},
        )
        slice_4 = gm.graph.create_node(
            "call_function", torch.ops.aten.slice.Tensor, args=(slice_3, 3), kwargs={}
        )
        # Concat key_cache[:,:,:start_idx,:] with current key (k)
        concat_keys_or_values = gm.graph.create_node(
            "call_function",
            torch.ops.aten.cat.default,
            args=([slice_4, current_kv_node], 2),
            kwargs={},
        )

        # =============================================== #
        # Create nodes for key_cache[:,:, end_idx:,:]. The shape of key_cache is batch_size x num_heads x seq_len x head_dim
        slice_5 = gm.graph.create_node(
            "call_function",
            torch.ops.aten.slice.Tensor,
            args=(incoming_kv_node,),
            kwargs={},
        )
        slice_6 = gm.graph.create_node(
            "call_function", torch.ops.aten.slice.Tensor, args=(slice_5, 1), kwargs={}
        )
        slice_7 = gm.graph.create_node(
            "call_function",
            torch.ops.aten.slice.Tensor,
            args=(slice_6, 2, end_idx_input),
            kwargs={},
        )
        slice_8 = gm.graph.create_node(
            "call_function", torch.ops.aten.slice.Tensor, args=(slice_7, 3), kwargs={}
        )
        # =============================================== #
        # Concatenate the sliced tensors to build KV cache
        new_incoming_keys_or_values = gm.graph.create_node(
            "call_function",
            torch.ops.aten.cat.default,
            args=([concat_keys_or_values, slice_8], 2),
            kwargs={},
        )
        # Update the metadata of the newly built KV cache node with the metadata of the input KV cache node to the graph
        new_incoming_keys_or_values.meta.update(incoming_kv_node.meta)

    return concat_keys_or_values, new_incoming_keys_or_values


def build_cache_causal_mask(gm, sdpa_node, q_node, k_node, start_idx_input) -> Node:
    """
    Boolean mask [q_len, k_len]: query row ``i`` (the ``i``-th of the *last* ``q_len`` positions)
    attends key ``j`` iff ``j <= start_idx + i`` (``start_idx`` = ``k_len - q_len``, the cached prefix).
    """
    g = gm.graph
    device = q_node.meta["val"].device
    with g.inserting_before(sdpa_node):
        q_len = g.call_function(torch.ops.aten.sym_size.int, (q_node, 2))
        k_len = g.call_function(torch.ops.aten.sym_size.int, (k_node, 2))
        rows = g.call_function(
            torch.ops.aten.arange.start_step,
            (0, q_len, 1),
            {"dtype": torch.int32, "device": device},
        )
        rows = g.call_function(torch.ops.aten.add.Tensor, (rows, start_idx_input))
        cols = g.call_function(
            torch.ops.aten.arange.start_step,
            (0, k_len, 1),
            {"dtype": torch.int32, "device": device},
        )
        rows = g.call_function(torch.ops.aten.unsqueeze.default, (rows, 1))
        return g.call_function(torch.ops.aten.le.Tensor, (cols, rows))


def insert_kv_slicing_before_sdpa(
    gm,
    incoming_keys_values: List[Tuple[torch.Tensor, torch.Tensor]],
    start_idx_input: Node,
    end_idx_input: Node,
):
    """
    Insert slicing and concatenation operations before each scaled_dot_product_attention operation as per the following KV cache update logic:
    concat_keys = torch.cat((key_cache[:, :, :start_idx, :], k), dim=2)
    concat_values = torch.cat((value_cache[:, :, :start_idx, :], v), dim=2)
    new_key_cache = torch.cat((concat_keys, key_cache[:, :, end_idx:, :]), dim=2)
    new_value_cache = torch.cat((concat_values, value_cache[:, :, end_idx:, :]), dim=2)
    out = torch._C._nn.scaled_dot_product_attention(q, concat_keys, concat_values, dropout_p=0.0, is_causal=is_causal)
    """
    # Find all nodes with scaled_dot_product_attention
    sdpa_nodes = []
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in SDPA_OPS:
            sdpa_nodes.append(node)
    kv_cache_for_graph = []
    causal_mask = None  # identical for every layer: built once, before the first SDPA
    for idx, sdpa_node in enumerate(sdpa_nodes):
        q_node, k_node, v_node = sdpa_node.args[:3]
        # (attn_mask, dropout_p, is_causal) are positional or keyword depending on the op form
        attn_mask, dropout_p, _ = (
            list(sdpa_node.args[3:6]) + [None, 0.0, False][len(sdpa_node.args[3:6]) :]
        )
        incoming_key, incoming_value = incoming_keys_values[idx]
        # For keys
        new_current_key_node, new_incoming_key_cache_node = (
            create_kv_cache_update_nodes(
                gm, sdpa_node, k_node, incoming_key, start_idx_input, end_idx_input
            )
        )
        # For values
        new_current_value_node, new_incoming_value_cache_node = (
            create_kv_cache_update_nodes(
                gm, sdpa_node, v_node, incoming_value, start_idx_input, end_idx_input
            )
        )

        # Store the KV cache nodes for the current SDPA node
        kv_cache_for_graph.extend(
            [new_incoming_key_cache_node, new_incoming_value_cache_node]
        )

        # K/V now come from the cache (a slice + cat), which TensorRT's fused FP8 attention kernel
        # cannot take: drop the FP8 softmax annotation (``annotate_fp8_sdpa``, set while K/V were
        # still the quantizers' outputs) so the attention stays decomposable.
        sdpa_node.meta.pop("_fp8_softmax_scale", None)

        # Update the SDPA node arguments with current key and value nodes
        # The keys are the cache's prefix plus the new ones, so the query rows are the *last* rows of
        # the causal mask. ``is_causal=True`` would align it to the top-left for a shorter query, so
        # the mask is explicit.
        if causal_mask is None:
            causal_mask = build_cache_causal_mask(
                gm, sdpa_node, q_node, new_current_key_node, start_idx_input
            )
        attn_mask = causal_mask
        sdpa_node.args = (q_node, new_current_key_node, new_current_value_node) + (
            attn_mask,
            dropout_p,
            False,
        )

    # kv_cache_for_graph.extend([k_node, v_node])
    return gm, kv_cache_for_graph


@_aten_lowering_pass
def insert_static_cache_v2(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Insert KV cache ops in the graph"""
    """Perform insertion of kv-caches and attention kernel."""
    # Add static key and value as inputs to the graph
    kv_inputs, start_idx_input, end_idx_input = add_kv_cache_inputs(
        gm, fixed_kv=True, kv_cache_len=KV_CACHE_LEN
    )

    # Build and update the KV cache using computed KV inputs for current token and
    # incoming keys and values from previous tokens (which were added as inputs)
    gm, kv_cache_for_graph = insert_kv_slicing_before_sdpa(
        gm, kv_inputs, start_idx_input, end_idx_input
    )

    # Call the function to add KV as outputs
    logits_keys_values = add_kv_as_outputs(gm, kv_cache_for_graph)

    gm = clean_up_graph_after_modifications(gm)

    new_output_tensors = create_random_output_tensors(logits_keys_values)

    new_out_spec = pytree.tree_flatten(new_output_tensors)[1]
    set_output_spec(gm, new_out_spec)

    logger.debug("After inserting KV cache into the graph: " + str(gm.graph))
    return gm
