"""Execute the CUDA prefix implementation inside a compiled TRT engine."""

import pytest
import torch

from moe_kernel_lab.routing_kernel import register_routing_kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and TensorRT")
@pytest.mark.parametrize("tokens,top_k,experts", [(13, 2, 8), (257, 3, 8)])
def test_cuda_prefix_matches_stable_reference(tokens, top_k, experts):
    import torch_tensorrt
    from moe_kernel_lab.harness import disable_profiling

    op = register_routing_kernel(experts)

    class Prefix(torch.nn.Module):
        def forward(self, ids):
            return op(ids.to(torch.int32))

    torch.manual_seed(101)
    ids = torch.rand(tokens, experts, device="cuda").topk(top_k, -1).indices
    module = Prefix().eval()
    exported = torch.export.export(module, (ids,))
    compiled = torch_tensorrt.dynamo.compile(
        exported,
        inputs=[ids],
        require_full_compilation=True,
        min_block_size=1,
        enabled_precisions={torch.float32},
    )
    assert any(
        type(m).__name__ in ("TorchTensorRTModule", "PythonTorchTensorRTModule")
        for m in compiled.modules()
    ), "prefix test must execute a TRT engine"
    disable_profiling(compiled)
    for skewed in (False, True):
        if skewed:
            ids = torch.arange(top_k, device="cuda").expand(tokens, top_k).contiguous()
        with torch.no_grad():
            expected = module(ids)
            actual = compiled(ids)
            torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.unique().numel() == tokens * top_k
