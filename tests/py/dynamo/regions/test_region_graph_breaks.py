# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Reject interrupted module rules before compiling any partial region, on CPU."""

import contextlib

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch_tensorrt import region
from torch_tensorrt.dynamo.region_compilation._selection import (
    _reject_split_modules,
    _rules_without_a_model,
    bind_rules,
)


class _Activation(torch.nn.Module):
    def __init__(self, interrupted):
        super().__init__()
        self.interrupted = interrupted

    def forward(self, x):
        x = x.relu()
        if self.interrupted:
            torch._dynamo.graph_break()
        return x * 3


class _Model(torch.nn.Module):
    def __init__(self, interrupted):
        super().__init__()
        self.activation = _Activation(interrupted)

    def forward(self, x):
        return self.activation(x + 1) * 2


@pytest.mark.parametrize("selector", ["class", "module"])
@pytest.mark.parametrize("entry", ["model", "function"])
@pytest.mark.parametrize("interrupted", [True, False])
@pytest.mark.parametrize("nested", [True, False])
def test_module_rule_rejects_only_interrupted_calls(
    selector, entry, interrupted, nested
):
    if not hasattr(torch._dynamo.config, "nested_graph_breaks") and nested:
        pytest.skip("This PyTorch version has no nested graph breaks")
    model = _Model(interrupted).eval()
    selected = _Activation if selector == "class" else model.activation
    rules = {selected: region.ExecuteInTorch()}
    owner = model if entry == "model" else None
    bound = (
        bind_rules(model, rules) if owner is not None else _rules_without_a_model(rules)
    )
    graphs = []

    def backend(graph, inputs):
        _reject_split_modules(graph, owner, bound)
        graphs.append(graph)
        return graph.forward

    def call(x):
        return model(x)

    setting = (
        torch._dynamo.config.patch(nested_graph_breaks=nested)
        if hasattr(torch._dynamo.config, "nested_graph_breaks")
        else contextlib.nullcontext()
    )
    torch._dynamo.reset()
    try:
        with setting:
            compiled = torch.compile(
                model if owner is not None else call, backend=backend
            )
            x = torch.randn(2, 3)
            if interrupted:
                with pytest.raises(
                    BackendCompilerFailed, match="traced part of"
                ) as error:
                    compiled(x)
                assert isinstance(
                    error.value.inner_exception, region.RegionCaptureError
                )
            else:
                torch.testing.assert_close(compiled(x), model(x))
                assert len(graphs) == 1
    finally:
        torch._dynamo.reset()


def test_graph_break_after_a_completed_module_call_is_allowed():
    model = _Model(False).eval()
    bound = _rules_without_a_model({_Activation: region.ExecuteInTorch()})
    graphs = []

    def backend(graph, inputs):
        _reject_split_modules(graph, None, bound)
        graphs.append(graph)
        return graph.forward

    def call(x):
        x = model(x)
        torch._dynamo.graph_break()
        return x + 1

    torch._dynamo.reset()
    try:
        x = torch.randn(2, 3)
        torch.testing.assert_close(torch.compile(call, backend=backend)(x), call(x))
        assert len(graphs) == 2
    finally:
        torch._dynamo.reset()
