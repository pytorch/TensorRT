# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import tensorrt as trt
import torch
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    get_trt_tensor,
    set_layer_name,
)
from torch_tensorrt.dynamo.utils import DYNAMIC_DIM


def _recurrences(
    ctx: ConversionContext,
    loop: trt.ILoop,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    init: Sequence[Any],
) -> List[trt.IRecurrenceLayer]:
    recurrences = []
    for i, value in enumerate(init):
        tensor = get_trt_tensor(ctx, value, f"{name}_init_{i}", min_rank=0)
        recurrence = loop.add_recurrence(tensor)
        set_layer_name(recurrence, target, f"{name}_carry_{i}", source_ir)
        recurrences.append(recurrence)
    return recurrences


def _invariants(ctx: ConversionContext, name: str, inputs: Sequence[Any]) -> List[Any]:
    # Invariant tensors may be constants in the outer graph but converters in the
    # loop body can still require ITensors.
    return [
        (
            get_trt_tensor(ctx, value, f"{name}_input_{i}", min_rank=0)
            if isinstance(value, torch.Tensor)
            else value
        )
        for i, value in enumerate(inputs)
    ]


def _last_values(
    ctx: ConversionContext,
    loop: trt.ILoop,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    recurrences: Sequence[trt.IRecurrenceLayer],
    next_values: Sequence[Any],
) -> List[TRTTensor]:
    results = []
    for i, (recurrence, value) in enumerate(zip(recurrences, next_values, strict=True)):
        tensor = get_trt_tensor(ctx, value, f"{name}_next_carry_{i}", min_rank=0)
        recurrence.set_input(1, tensor)
        # LAST_VALUE must read a recurrence output, including at zero iterations.
        last = loop.add_loop_output(recurrence.get_output(0), trt.LoopOutput.LAST_VALUE)
        set_layer_name(last, target, f"{name}_last_{i}", source_ir)
        results.append(last.get_output(0))
    return results


def scan(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    combine_fn: torch.fx.GraphModule,
    init: Sequence[Any],
    xs: Sequence[Any],
    additional_inputs: Sequence[Any],
) -> Tuple[TRTTensor, ...]:
    """Convert torch.ops.higher_order.scan to a TensorRT ILoop that runs ``combine_fn`` once per row of ``xs``.

    The HOP scans dim 0 forward: ``combine_fn(*carries, *x_rows, *additional_inputs)`` returns the next
    carries and the step's outputs, and the scan returns the last carries and the outputs stacked on dim 0.
    Each carry is a recurrence and each ``xs`` tensor an iterator; the additional inputs, such as weights,
    are read inside the loop as they are, so the loop body holds one copy of them however many steps run.
    """
    if not xs:
        raise RuntimeError(f"{name}: a scan without xs has no length to loop over")
    length = xs[0].shape[0]
    if length == DYNAMIC_DIM:
        # The loop would run no steps, and the scan would return its start value.
        raise RuntimeError(
            f"{name}: TensorRT does not know the length of the scan. Add "
            "torch.ops.higher_order.scan to torch_executed_ops to run it in PyTorch."
        )
    trip_limit = get_trt_tensor(
        ctx, np.array(length, dtype=np.int32), f"{name}_trip_limit", min_rank=0
    )

    loop = ctx.net.add_loop()
    loop.add_trip_limit(trip_limit, trt.TripLimit.COUNT)

    recurrences = _recurrences(ctx, loop, target, source_ir, name, init)
    rows = []
    for i, value in enumerate(xs):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_xs_{i}")
        iterator = loop.add_iterator(value, 0, False)
        set_layer_name(iterator, target, f"{name}_row_{i}", source_ir)
        rows.append(iterator.get_output(0))

    from torch_tensorrt.dynamo.conversion._SubgraphInterpreter import convert_subgraph

    carries = [recurrence.get_output(0) for recurrence in recurrences]
    invariants = _invariants(ctx, name, additional_inputs)
    outputs = convert_subgraph(
        ctx, combine_fn, [*carries, *rows, *invariants], f"{name}_body"
    )
    next_carries, ys = outputs[: len(carries)], outputs[len(carries) :]

    results = _last_values(
        ctx, loop, target, source_ir, name, recurrences, next_carries
    )
    for i, value in enumerate(ys):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_y_{i}")
        stacked = loop.add_loop_output(value, trt.LoopOutput.CONCATENATE, 0)
        stacked.set_input(1, trip_limit)
        set_layer_name(stacked, target, f"{name}_ys_{i}", source_ir)
        results.append(stacked.get_output(0))
    return tuple(results)


def while_loop(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    cond_fn: torch.fx.GraphModule,
    body_fn: torch.fx.GraphModule,
    init: Sequence[Any],
    additional_inputs: Sequence[Any],
) -> Tuple[TRTTensor, ...]:
    """Evaluate the scalar condition on the current carries before each body execution."""
    from torch_tensorrt.dynamo.conversion._SubgraphInterpreter import convert_subgraph

    loop = ctx.net.add_loop()
    recurrences = _recurrences(ctx, loop, target, source_ir, name, init)
    operands = [
        *(r.get_output(0) for r in recurrences),
        *_invariants(ctx, name, additional_inputs),
    ]
    (condition,) = convert_subgraph(ctx, cond_fn, operands, f"{name}_cond")
    predicate = get_trt_tensor(ctx, condition, f"{name}_predicate", min_rank=0)
    loop.add_trip_limit(predicate, trt.TripLimit.WHILE)
    next_values = convert_subgraph(ctx, body_fn, operands, f"{name}_body")
    return tuple(
        _last_values(ctx, loop, target, source_ir, name, recurrences, next_values)
    )
