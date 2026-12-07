# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, Optional, Sequence, Tuple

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
    trip_limit = get_trt_tensor(
        ctx, np.array(length, dtype=np.int32), f"{name}_trip_limit", min_rank=0
    )

    loop = ctx.net.add_loop()
    loop.add_trip_limit(trip_limit, trt.TripLimit.COUNT)

    recurrences = []
    for i, value in enumerate(init):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_init_{i}")
        recurrence = loop.add_recurrence(value)
        set_layer_name(recurrence, target, f"{name}_carry_{i}", source_ir)
        recurrences.append(recurrence)
    rows = []
    for i, value in enumerate(xs):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_xs_{i}")
        iterator = loop.add_iterator(value, 0, False)
        set_layer_name(iterator, target, f"{name}_row_{i}", source_ir)
        rows.append(iterator.get_output(0))

    from torch_tensorrt.dynamo.conversion._SubgraphInterpreter import convert_subgraph

    carries = [recurrence.get_output(0) for recurrence in recurrences]
    # A converter in the body may take only tensors of the network, such as for a constant the main graph
    # would have folded but the body reads as an input.
    invariants = [
        (
            value
            if isinstance(value, TRTTensor) or not isinstance(value, torch.Tensor)
            else get_trt_tensor(ctx, value, f"{name}_input_{i}")
        )
        for i, value in enumerate(additional_inputs)
    ]
    outputs = convert_subgraph(
        ctx, combine_fn, [*carries, *rows, *invariants], f"{name}_body"
    )
    next_carries, ys = outputs[: len(carries)], outputs[len(carries) :]

    results = []
    for i, (recurrence, value) in enumerate(zip(recurrences, next_carries)):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_next_carry_{i}")
        recurrence.set_input(1, value)
        # TensorRT takes a last value only from a recurrence, which ends holding the last step's carry.
        last = loop.add_loop_output(recurrence.get_output(0), trt.LoopOutput.LAST_VALUE)
        set_layer_name(last, target, f"{name}_last_{i}", source_ir)
        results.append(last.get_output(0))
    for i, value in enumerate(ys):
        if not isinstance(value, TRTTensor):
            value = get_trt_tensor(ctx, value, f"{name}_y_{i}")
        stacked = loop.add_loop_output(value, trt.LoopOutput.CONCATENATE, 0)
        stacked.set_input(1, trip_limit)
        set_layer_name(stacked, target, f"{name}_ys_{i}", source_ir)
        results.append(stacked.get_output(0))
    return tuple(results)
