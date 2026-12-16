# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import logging
import math
import operator
from typing import Collection, Dict, List, Optional

import torch
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
    _may_read_storage,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
    iter_cond_subgraphs,
)
from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
    _aliases_input,
)

logger = logging.getLogger(__name__)

aten = torch.ops.aten

_LOW_PRECISION = (torch.float16, torch.bfloat16)
# Integer dtypes with values that neither 16-bit dtype holds.
_WIDE_INTEGERS = (torch.int16, torch.int32, torch.int64)
_FLOATING = (*_LOW_PRECISION, torch.float32)
_POINTWISE = {
    aten.abs.default,
    aten.add.Scalar,
    aten.add.Tensor,
    aten.clamp.default,
    aten.cos.default,
    aten.div.Scalar,
    aten.div.Tensor,
    aten.elu.default,
    aten.erf.default,
    aten.exp.default,
    aten.expm1.default,
    aten.gelu.default,
    aten.hardsigmoid.default,
    aten.leaky_relu.default,
    aten.log.default,
    aten.log1p.default,
    aten.maximum.default,
    aten.minimum.default,
    aten.mul.Scalar,
    aten.mul.Tensor,
    aten.neg.default,
    aten.pow.Tensor_Scalar,
    aten.pow.Tensor_Tensor,
    aten.relu.default,
    aten.sigmoid.default,
    aten.sin.default,
    aten.softplus.default,
    aten.sqrt.default,
    aten.sub.Scalar,
    aten.sub.Tensor,
    aten.tanh.default,
    aten.where.self,
}
_REDUCTIONS = {
    aten.amax.default,
    aten.amin.default,
    aten.mean.default,
    aten.mean.dim,
    aten.sum.default,
    aten.sum.dim_IntList,
}
# These ops only pick or negate their inputs, so a chain of them gives the same
# result in float32.
_EXACT = {
    aten.abs.default,
    aten.amax.default,
    aten.amin.default,
    aten.maximum.default,
    aten.minimum.default,
    aten.neg.default,
    aten.relu.default,
    aten.where.self,
}
_VIEWS = {
    aten._reshape_copy.default,
    aten.cat.default,
    aten.clone.default,
    aten.expand.default,
    aten.permute.default,
    aten.reshape.default,
    aten.select.int,
    aten.slice.Tensor,
    aten.squeeze.dim,
    aten.squeeze.dims,
    aten.unsqueeze.default,
    aten.view.default,
}
_SPLITS = {aten.split.Tensor, aten.split.sizes, aten.split_with_sizes.default}


def _dtype(node: torch.fx.Node) -> Optional[torch.dtype]:
    val = node.meta.get("val")
    return val.dtype if isinstance(val, torch.Tensor) else None


def _storage_is_read(node: torch.fx.Node) -> bool:
    """Whether an op, such as as_strided, reads the memory around the elements of
    node, directly or through views of it, including the pieces of a split."""
    pending, seen = list(node.users), set()
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if _may_read_storage(user):
            return True
        if user.target is operator.getitem or _aliases_input(user):
            pending.extend(user.users)
    return False


def _converts_16_bit(node: torch.fx.Node) -> bool:
    """Whether node casts to float16 or bfloat16 a value of the other 16-bit dtype or
    of a wide integer dtype, directly or through casts to float32 or float64, and the
    ops _source follows around them. With truncate_double, float64 is float32 in the
    engine."""
    if node.target != aten._to_copy.default or _dtype(node) not in _LOW_PRECISION:
        return False
    source = _source(node.args[0])
    while source.target == aten._to_copy.default and _dtype(source) in (
        torch.float32,
        torch.float64,
    ):
        source = _source(source.args[0])
    return _dtype(source) in _WIDE_INTEGERS or (
        _dtype(source) in _LOW_PRECISION and _dtype(source) != _dtype(node)
    )


def _source(node: torch.fx.Node) -> torch.fx.Node:
    """node, followed back through the views listed above, the pieces of a split,
    copies to the same dtype, multiplications or divisions by the number 1 and
    concatenations of one tensor. TensorRT removes such an op when it does nothing,
    as a full slice or a split into one piece does, so each is followed to be safe."""
    while True:
        if node.target == aten.cat.default and len(node.args[0]) == 1:
            node = node.args[0][0]
        elif (
            (node.target in _VIEWS and node.target != aten.cat.default)
            or node.target in _SPLITS
            or (node.target is operator.getitem and node.args[0].target in _SPLITS)
            or (
                node.target == aten._to_copy.default
                and _dtype(node) == _dtype(node.args[0])
            )
            or (
                node.target
                in (aten.div.Scalar, aten.div.Tensor, aten.mul.Scalar, aten.mul.Tensor)
                and not node.kwargs
                and isinstance(node.args[1], (int, float))
                and node.args[1] == 1
            )
        ):
            node = node.args[0]
        else:
            return node


def _rounds_to_16_bit(node: torch.fx.Node) -> bool:
    """Whether node casts a value of another dtype to float16 or bfloat16."""
    return (
        node.target == aten._to_copy.default
        and _dtype(node) in _LOW_PRECISION
        and _dtype(node) != _dtype(node.args[0])
    )


def _holds(dtype: Optional[torch.dtype], number: object) -> bool:
    """Whether number is a finite int or float that dtype holds exactly."""
    return (
        isinstance(number, (int, float))
        and not isinstance(number, bool)
        and math.isfinite(number)
        and torch.tensor(number, dtype=dtype, device="cpu").item() == number
    )


def _rounds_once(node: torch.fx.Node) -> bool:
    """Whether node is an add, sub or mul of tensors of its own dtype, or of such a
    tensor and a number that dtype holds exactly."""
    dtype = _dtype(node)
    return (
        node.target
        in (
            aten.add.Scalar,
            aten.add.Tensor,
            aten.mul.Scalar,
            aten.mul.Tensor,
            aten.sub.Scalar,
            aten.sub.Tensor,
        )
        and not node.kwargs
        and len(node.args) == 2
        and all(
            (
                _dtype(arg) == dtype
                if isinstance(arg, torch.fx.Node)
                else _holds(dtype, arg)
            )
            for arg in node.args
        )
    )


def _exact(node: torch.fx.Node) -> bool:
    """Whether node gives the same result in float32. A clamp rounds a bound that its
    dtype does not hold."""
    if node.target == aten.clamp.default:
        bounds = (*node.args[1:], *node.kwargs.values())
        return all(b is None or _holds(_dtype(node), b) for b in bounds)
    return node.target in _EXACT


def _may_join(node: torch.fx.Node) -> bool:
    """Whether a region can hold node, before looking at which region its inputs
    are in."""
    if node.op != "call_function" or _dtype(node) not in _FLOATING:
        return False
    # An earlier pass may add a node without meta, and then its dtype is unknown.
    if any("val" not in arg.meta for arg in node.all_input_nodes):
        return False
    if node.target == aten._to_copy.default:
        source, result = node.args[0].meta["val"], node.meta["val"]
        # type_as and to(tensor) name the device and layout the tensor already has.
        return (
            _dtype(node.args[0]) in _FLOATING
            and set(node.kwargs) <= {"dtype", "device", "layout", "memory_format"}
            and result.device == source.device
            and result.layout == source.layout
        )
    # An op with its own output dtype keeps that dtype, so it stays out.
    if "dtype" in node.kwargs:
        return False
    return (
        node.target in _VIEWS or node.target in _POINTWISE or node.target in _REDUCTIONS
    )


def _reads_16_bit_conversion(node: torch.fx.Node) -> bool:
    """Whether node reads a cast that _converts_16_bit finds, directly or through the
    ops _source follows. TensorRT drops such a cast whose result is cast to float32,
    even across ops that do nothing, so math that reads one stays in 16 bits to keep
    its rounding."""
    return any(_converts_16_bit(_source(arg)) for arg in node.all_input_nodes)


def _feeds_region_math(node: torch.fx.Node) -> bool:
    """Whether node has uses, and every use, followed through views and casts, is a
    pointwise op or a reduction that can join a region."""
    pending, seen = list(node.users), set()
    if not pending:
        return False
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if (
            not _may_join(user)
            or _converts_16_bit(user)
            or _reads_16_bit_conversion(user)
        ):
            return False
        if user.target in _VIEWS or user.target == aten._to_copy.default:
            if not user.users:
                return False
            pending.extend(user.users)
    return True


def _from_outside(node: torch.fx.Node, members: Collection[torch.fx.Node]) -> bool:
    """Whether node holds only values from outside the region. An expand of an outside
    value joins when it feeds region math, and so does a copy or a multiply by 1, so
    concatenations and the ops _source follows are followed."""
    pending, seen = [node], set()
    while pending:
        node = pending.pop()
        if node in seen or node not in members:
            continue
        seen.add(node)
        if node.target == aten.cat.default:
            pending.extend(node.args[0])
        elif _source(node) is not node:
            pending.append(node.args[0])
        else:
            return False
    return True


def _in_region(node: torch.fx.Node, members: Collection[torch.fx.Node]) -> bool:
    if not _may_join(node) or _reads_16_bit_conversion(node):
        return False
    # A cast joins only when its result goes on into region math, so a value cast for
    # a matrix multiply is rounded to its 16-bit dtype first, as without the setting.
    if node.target == aten._to_copy.default:
        # It rounds to 16 bits on purpose, as fake quantization does.
        if _from_outside(node.args[0], members) and _rounds_to_16_bit(node):
            return False
        return _feeds_region_math(node)
    if node.target in _VIEWS:
        # The cast back gives new memory, so a view whose memory is read stays out.
        if _storage_is_read(node):
            return False
        # Like a cast, so when it joins, a value is cast before it is expanded, on the
        # smaller tensor.
        if node.target == aten.expand.default:
            return _feeds_region_math(node)
        tensors = [arg for arg in node.all_input_nodes if _dtype(arg) is not None]
        if all(arg in members for arg in tensors):
            return True
        # An outside input is cast in full, so it joins only when the result goes back
        # into float32 math anyway. A cache that a concatenation extends for a matrix
        # multiply stays out.
        return any(arg in members for arg in tensors) and _feeds_region_math(node)
    return True


def _regions(gm: torch.fx.GraphModule) -> List[List[torch.fx.Node]]:
    """The connected groups of region ops, each in graph order."""
    root: Dict[torch.fx.Node, torch.fx.Node] = {}
    for node in gm.graph.nodes:
        if _in_region(node, root):
            root[node] = node

    def find(node: torch.fx.Node) -> torch.fx.Node:
        while root[node] is not node:
            root[node] = root[root[node]]
            node = root[node]
        return node

    for node in root:
        for arg in node.all_input_nodes:
            if arg in root:
                root[find(arg)] = find(node)
    regions: Dict[torch.fx.Node, List[torch.fx.Node]] = {}
    for node in root:
        regions.setdefault(find(node), []).append(node)
    return list(regions.values())


def _cast(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    dtype: torch.dtype,
    owner: torch.fx.Node,
) -> torch.fx.Node:
    with gm.graph.inserting_after(node):
        cast = gm.graph.call_function(aten._to_copy.default, (node,), {"dtype": dtype})
    # Take the meta of the region node the cast serves, for its nn_module_stack, which
    # engine layer names read.
    cast.meta.update({k: v for k, v in owner.meta.items() if k != "tensor_meta"})
    cast.meta["val"] = torch.empty_like(node.meta["val"], dtype=dtype)
    return cast


def use_fp32_pointwise(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Compute each float16 or bfloat16 region of pointwise ops in float32.

    TensorRT builds a strongly typed network, so each 16-bit op rounds its own
    result, and the error grows with the length of a chain of such ops. A region is
    a connected group of pointwise, reduction, view, concatenation and cast ops, and
    any other op, such as a matrix multiply, an attention or a softmax, ends it. Each
    16-bit value that enters a region is cast to float32 once, casts inside it become
    float32, and each value that leaves it is cast back to its own dtype. A region
    that gives the same values in float32, or that rounds to 16 bits where the model
    asks for it, as in fake quantization, is left as it is. This is how PyTorch's
    Inductor computes inside one fused kernel, but a region can be larger: residual
    adds join the ops around a matrix multiply into one region, so a residual stream
    stays in float32 from layer to layer.

    It runs on each graph that becomes a TensorRT engine, including the branches of
    a torch.cond in it, and never on code that runs in PyTorch. Constant folding runs
    earlier, so values computed only from constants arrive folded in 16 bits. It
    rewrites a copy that shares the weights of gm, so gm is left as it was. The
    torch.compile backend runs gm in PyTorch if the engine build fails.
    """
    if not settings.use_fp32_pointwise:
        return gm
    gm = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
    count = 0
    inputs: Dict[torch.fx.Node, torch.fx.Node] = {}
    # Every region is planned before any is rewritten, so the casts added for one
    # region do not look like roundings the model asked for to the next.
    plans = []
    for region in _regions(gm):
        members = set(region)
        entering = {
            arg
            for n in region
            for arg in n.all_input_nodes
            if arg not in members and _dtype(arg) in _LOW_PRECISION
        }
        # A region that casts to 16 bits and whose 16-bit inputs all come from such
        # casts computes from values the model rounded on purpose, so its casts are
        # rounding the model asks for too, as in chained fake quantization.
        if any(_rounds_to_16_bit(n) for n in region) and all(
            _rounds_to_16_bit(_source(arg)) for arg in entering
        ):
            continue
        rounding = [
            n
            for n in region
            if _dtype(n) in _LOW_PRECISION
            and n.target not in _VIEWS
            and not _exact(n)
            and (n.target != aten._to_copy.default or _dtype(n.args[0]) != _dtype(n))
        ]
        # A region that rounds nowhere, or rounds once in a single add, sub or mul
        # and holds only values of that op's dtype, gives the same values in
        # float32, since float32 has more than twice the precision bits of either
        # 16-bit dtype. New casts would only add work.
        if not rounding or (
            len(rounding) == 1
            and _rounds_once(rounding[0])
            and all(_dtype(n) == _dtype(rounding[0]) for n in region)
        ):
            continue
        plans.append((region, members, entering))
    for region, members, entering in plans:
        dtypes = {n: _dtype(n) for n in region}
        for node in region:
            for arg in node.all_input_nodes:
                if arg in entering:
                    if arg not in inputs:
                        inputs[arg] = _cast(gm, arg, torch.float32, node)
                    node.replace_input_with(arg, inputs[arg])
            if node.target == aten._to_copy.default:
                node.kwargs = {**node.kwargs, "dtype": torch.float32}
            node.meta["val"] = torch.empty_like(node.meta["val"], dtype=torch.float32)
            node.meta.pop("tensor_meta", None)
        for node in region:
            outside = [u for u in node.users if u not in members]
            if dtypes[node] in _LOW_PRECISION and outside:
                output = _cast(gm, node, dtypes[node], node)
                for user in outside:
                    user.replace_input_with(node, output)
        count += len(region)
    if count:
        gm = clean_up_graph_after_modifications(gm)
        logger.debug(
            f"Computing {count} node(s) of 16-bit regions in float32:\n{gm.graph}"
        )
    # The branches of a torch.cond are converted into the same engine.
    for branch in dict.fromkeys(iter_cond_subgraphs(gm)):
        rewritten = use_fp32_pointwise(branch, settings)
        for name, module in list(gm.named_modules(remove_duplicate=False)):
            if module is branch:
                gm.set_submodule(name, rewritten)
    return gm
