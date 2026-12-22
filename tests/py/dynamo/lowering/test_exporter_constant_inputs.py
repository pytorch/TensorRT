# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import io

import pytest
import torch
from torch.utils._sympy.value_ranges import ValueRanges
from torch_tensorrt.dynamo._exporter import create_trt_exp_program, export


@pytest.mark.unit
def test_rebuilt_program_preserves_generated_input_guards():
    class Model(torch.nn.Module):
        def forward(self, x, scale):
            return x * scale

    x = torch.randn(2, 4)
    original = torch.export.export(
        Model(),
        (x, 2.0),
        dynamic_shapes={
            "x": {0: torch.export.Dim("batch", min=1, max=8)},
            "scale": None,
        },
    )
    rebuilt = export(original.module(), use_legacy_exporter=True, share_tensors=True)
    assert rebuilt.range_constraints == original.range_constraints
    assert not any(n.op == "call_module" for n in rebuilt.graph.nodes)
    saved = io.BytesIO()
    torch.export.save(rebuilt, saved)
    saved.seek(0)
    loaded = torch.export.load(saved).module()
    for size in (1, 2, 5, 8):
        inputs = torch.randn(size, 4)
        torch.testing.assert_close(loaded(inputs, 2.0), original.module()(inputs, 2.0))
    for inputs, scale in [(torch.randn(9, 4), 2.0), (x, 3.0)]:
        with pytest.raises((RuntimeError, ValueError, AssertionError)):
            original.module()(inputs, scale)
        with pytest.raises((RuntimeError, ValueError, AssertionError)):
            loaded(inputs, scale)


@pytest.mark.unit
@pytest.mark.parametrize(
    "source, expected_max",
    [("graph", 6), ("contract", 9), ("explicit", 7), ("empty", None)],
)
def test_export_range_constraint_priority(source, expected_max):
    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1

    original = torch.export.export(
        Model(),
        (torch.randn(3, 4),),
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=9)}},
    )
    (batch,) = original.range_constraints
    gm = original.module()
    gm.range_constraints = {batch: ValueRanges(1, 6)}
    explicit = None
    if source == "explicit":
        explicit = {batch: ValueRanges(1, 7)}
    elif source == "empty":
        explicit = {}

    rebuilt = create_trt_exp_program(
        gm,
        input_contract=None if source == "graph" else original,
        input_range_constraints=explicit,
    )
    expected = {} if expected_max is None else {batch: ValueRanges(1, expected_max)}
    assert rebuilt.range_constraints == expected


@pytest.mark.unit
def test_erase_export_guards_removes_all_calls_and_shared_targets():
    from torch.export import _unlift
    from torch_tensorrt.dynamo.lowering._buffer_lifting import erase_export_guards

    if not hasattr(_unlift, "GuardsFn"):
        pytest.skip("This PyTorch version does not define GuardsFn")

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.call_module("first_guard", (x,))
    graph.call_module("second_guard", (x,))
    graph.call_module("first_guard", (x,))
    graph.output(x)
    gm = torch.fx.GraphModule(
        {"first_guard": _unlift.GuardsFn(), "second_guard": _unlift.GuardsFn()}, graph
    )

    erase_export_guards(gm)
    assert not any(node.op == "call_module" for node in gm.graph.nodes)
    assert not dict(gm.named_children())
    value = torch.ones(2)
    torch.testing.assert_close(gm(value), value)


@pytest.mark.unit
@pytest.mark.parametrize("inherit_guard", [False, True])
def test_user_module_named_like_an_export_guard_is_not_removed(inherit_guard):
    from torch._export.verifier import SpecViolationError
    from torch.export import _unlift

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1

    base = (
        getattr(_unlift, "GuardsFn", torch.nn.Module)
        if inherit_guard
        else torch.nn.Module
    )

    class UserGuard(base):
        _is_impure = True

        def forward(self, *args):
            return None

    graph = torch.export.export(Model(), (torch.randn(2, 4),)).module()
    graph.add_submodule("_guards_fn", UserGuard())
    if not any(
        n.op == "call_module" and n.target == "_guards_fn" for n in graph.graph.nodes
    ):
        first = next(n for n in graph.graph.nodes if n.op == "call_function")
        placeholder = next(n for n in graph.graph.nodes if n.op == "placeholder")
        with graph.graph.inserting_before(first):
            graph.graph.call_module("_guards_fn", args=(placeholder,))
    with pytest.raises(SpecViolationError, match="call_module"):
        create_trt_exp_program(graph)
