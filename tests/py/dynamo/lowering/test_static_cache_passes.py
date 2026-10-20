# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import sys
from pathlib import Path

import pytest
import torch
from torch_tensorrt.dynamo.lowering.passes import _aten_lowering_pass as lowering


@pytest.mark.parametrize("version", ("v1", "v2"))
def test_static_cache_pass_preserves_output_spec_through_post_lowering(
    version, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "tools/llm"))
    # The scripts register their pass on import. Replace the registry for this
    # test so it can run either version independently.
    passes = []
    monkeypatch.setattr(
        lowering,
        "ATEN_POST_LOWERING_PASSES",
        lambda gm, settings: passes[0](gm, settings),
    )
    monkeypatch.setattr(lowering, "_aten_lowering_pass", lambda fn: fn)
    name = f"static_cache_{version}"
    # Record absence as well as an existing module for MonkeyPatch teardown.
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    module = importlib.import_module(name)
    passes.append(getattr(module, f"insert_static_cache_{version}"))

    class Attention(torch.nn.Module):
        def forward(self, tokens):
            q = tokens.unsqueeze(1)
            return {
                "logits": torch.nn.functional.scaled_dot_product_attention(
                    q, q + 1, q + 2
                )
            }

    tokens = torch.randn(1, 2, 8)
    ep = torch.export.export(
        Attention(),
        (tokens,),
        dynamic_shapes=({1: torch.export.Dim("seq", min=2, max=8)},),
    )
    gm = ep.module()
    sdpa = next(
        node
        for node in gm.graph.nodes
        if node.target is torch.ops.aten.scaled_dot_product_attention.default
    )
    # The LLM cache passes receive this form from the Transformers tracing path.
    sdpa.target = torch._C._nn.scaled_dot_product_attention
    sdpa.args = (*sdpa.args, None, 0.0, True)
    gm = lowering.post_lowering(gm)
    key_cache = torch.zeros(1, 1, 8, 8)
    value_cache = torch.zeros_like(key_cache)
    logits, keys, values = gm(tokens, key_cache, value_cache, 0, 2)
    query = tokens.unsqueeze(1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, query + 1, query + 2, is_causal=True
    )
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(keys[:, :, :2], query + 1)
    torch.testing.assert_close(values[:, :, :2], query + 2)
    torch.testing.assert_close(keys[:, :, 2:], key_cache[:, :, 2:])
    torch.testing.assert_close(values[:, :, 2:], value_cache[:, :, 2:])
