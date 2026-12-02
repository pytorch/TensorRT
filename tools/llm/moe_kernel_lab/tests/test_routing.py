"""Routing regressions against the independent full-expert reference."""

import pytest
import torch

from moe_ep_a2a_wrapper import RefMoE, md, shard_moe_block
from moe_kernel_lab.packed import install_packed_experts
from moe_kernel_lab.routing import dispatch_tokens, install_indexed_routing


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("skewed", [False, True])
def test_indexed_routing_matches_full_reference(monkeypatch, dtype, skewed):
    monkeypatch.setattr(md, "all_to_all", lambda x, *a, **kw: x)
    monkeypatch.setattr(md, "all_gather", lambda x, *a, **kw: x)
    torch.manual_seed(83)
    reference = RefMoE(11, 17, 8, 2).to(dtype).eval()
    if skewed:
        reference.gate.weight.data.zero_()
    wrapper = install_indexed_routing(
        install_packed_experts(shard_moe_block(reference, 1, 0))
    )
    x = torch.randn(1, 13, 11, dtype=dtype)
    with torch.no_grad():
        expected = reference(x)
        actual = wrapper(x)[0]
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.003)
        exported = torch.export.export(wrapper, (x,))
        torch.testing.assert_close(exported.module()(x)[0], actual)
        assert not any("einsum" in str(n.target) for n in exported.graph.nodes)


def test_indexed_dispatch_keeps_all_skewed_tokens():
    x = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    ids = torch.tensor([[6, 2]] * 5)
    buffer, indices = dispatch_tokens(x, ids, 8, 5)
    torch.testing.assert_close(buffer[6], x)
    torch.testing.assert_close(buffer[2], x)
    assert indices.unique().numel() == 10
    assert torch.count_nonzero(buffer[[0, 1, 3, 4, 5, 7]]) == 0
    with pytest.raises(ValueError, match="dropless"):
        dispatch_tokens(x, ids, 8, 4)
