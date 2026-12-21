# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
from unittest import mock

import pytest
import torch
from torch.fx.passes.shape_prop import ShapeProp
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_CONVERTERS as CONVERTERS,
)
from torch_tensorrt.dynamo.lowering.passes.constant_folding import constant_fold
from torch_tensorrt.dynamo.region_compilation import (
    RegionRecord,
    attach_region_records,
    audit_region_placement,
    get_region_records,
    is_torch_region_node,
)


def make_region_graph(
    *, neighbors=True, frozen_state=False, constant_only=False, tuple_output=False
):
    body_graph = torch.fx.Graph()
    body_input = body_graph.placeholder("x")
    if frozen_state:
        weight = body_graph.placeholder("weight")
        body_input = body_graph.call_function(
            torch.ops.aten.add.Tensor, (body_input, weight)
        )
    body_output = body_graph.call_function(torch.ops.aten.relu.default, (body_input,))
    body_graph.output((body_output,) if tuple_output else body_output)
    body = torch.fx.GraphModule(torch.nn.Module(), body_graph)
    body.meta["torch_tensorrt_region_id"] = "test#0"

    root = torch.nn.Module()
    root.add_module("region_body", body)
    if frozen_state or constant_only:
        root.register_buffer("_frozen_param0", torch.ones(2, 3))
    graph = torch.fx.Graph()
    x = graph.get_attr("_frozen_param0") if constant_only else graph.placeholder("x")
    before = graph.call_function(torch.ops.aten.relu.default, (x,)) if neighbors else x
    args = (before,)
    if frozen_state:
        args += (graph.get_attr("_frozen_param0"),)
    region = graph.call_module("region_body", args)
    region.meta["torch_tensorrt_region"] = {"id": "test#0", "route": "torch"}
    value = (
        graph.call_function(operator.getitem, (region, 0)) if tuple_output else region
    )
    result = (
        graph.call_function(torch.ops.aten.sigmoid.default, (value,))
        if neighbors
        else value
    )
    graph.output(result)
    gm = torch.fx.GraphModule(root, graph)
    ShapeProp(gm).propagate(*(() if constant_only else (torch.randn(2, 3),)))
    records = [
        RegionRecord(
            id="test#0",
            name="test",
            child_target="region_body",
            input_names=tuple(
                node.name for node in body.graph.nodes if node.op == "placeholder"
            ),
            output_names=(body_output.name,),
        )
    ]
    attach_region_records(gm, records)
    return gm


@pytest.fixture(autouse=True)
def preserve_converter_settings():
    previous = CONVERTERS.compilation_settings
    previous_targets = CONVERTERS.disallowed_targets
    CONVERTERS.set_compilation_settings(
        CompilationSettings(offload_module_to_cpu=False)
    )
    yield
    CONVERTERS.compilation_settings = previous
    CONVERTERS.set_disallowed_targets(previous_targets)


@pytest.mark.parametrize("tuple_output", [False, True])
def test_constant_input_region_is_not_folded(tuple_output):
    gm = make_region_graph(
        neighbors=False, constant_only=True, tuple_output=tuple_output
    )
    expected = gm()
    with mock.patch.object(
        gm.region_body,
        "forward",
        side_effect=AssertionError("region executed while folding"),
    ):
        result = constant_fold(gm, CompilationSettings(offload_module_to_cpu=False))
    assert sum(is_torch_region_node(result, node) for node in result.graph.nodes) == 1
    audit_region_placement(result, get_region_records(result))
    torch.testing.assert_close(result(), expected)
