# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Verify region backend selection, real Inductor execution, and TRT placement."""

import pytest
import torch
from torch_tensorrt import region
from torch_tensorrt.dynamo.region_compilation import (
    audit_region_placement,
    configure_region_backends,
    get_region_records,
)

from ._utils import capture_regions as capture


class RegionModel(torch.nn.Module):
    def __init__(self, backend="inductor", only_region=False):
        super().__init__()
        self.backend = backend
        self.only_region = only_region

    def forward(self, x):
        before = x if self.only_region else x + 1
        with region.execute_in_torch(name="activation", backend=self.backend):
            result = torch.relu(before + 0.25) * 2
        return result if self.only_region else result - 1


@pytest.mark.parametrize("backend,error", [(42, TypeError), ("unknown", ValueError)])
def test_invalid_backend_is_rejected(backend, error):
    with pytest.raises(error, match="backend"):
        with region.execute_in_torch(backend=backend):
            pass


def test_real_inductor_is_lazy_reused_and_keeps_graph(observed_inductor):
    x = torch.randn(2, 8)
    model = RegionModel().eval()
    graph = capture(model, x)
    record = get_region_records(graph)[0]
    child = graph.get_submodule(record.child_target)
    before = str(child.graph)
    assert child._compiled_call_impl is None
    configure_region_backends(graph)
    configure_region_backends(graph)
    assert len(observed_inductor.requests) == 1
    assert observed_inductor.counter.frame_count == 0
    assert observed_inductor.executions == 0
    with torch.no_grad():
        for value in (x, x + 1):
            torch.testing.assert_close(graph(value), model(value))
    assert observed_inductor.counter.frame_count == 1
    assert observed_inductor.executions == 2
    assert isinstance(child, torch.fx.GraphModule)
    assert str(child.graph) == before
    audit_region_placement(graph, [record])
