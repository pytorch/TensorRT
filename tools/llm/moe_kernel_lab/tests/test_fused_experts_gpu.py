"""Fused expert numerics, zero-padding and actual TRT integration."""

import importlib.util

import pytest
import torch

from moe_ep_a2a_wrapper import RefMoE
from moe_kernel_lab.packed import PackedExperts
from moe_kernel_lab.measure import compare_output


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None,
    reason="requires CUDA, TensorRT and FlashInfer",
)
def test_fused_experts_in_trt_including_empty_experts():
    from moe_kernel_lab.fused_experts import FlashInferExperts
    from moe_kernel_lab.harness import compile_full, disable_profiling

    torch.manual_seed(97)
    reference = RefMoE(256, 512, 4, 2).cuda().bfloat16().eval()
    packed = PackedExperts.from_experts(reference.experts)
    fused = FlashInferExperts(packed, 32).eval()
    x = torch.randn(4, 32, 256, device="cuda", dtype=torch.bfloat16)
    compiled = compile_full(fused, x)
    assert any(
        type(m).__name__ in ("TorchTensorRTModule", "PythonTorchTensorRTModule")
        for m in compiled.modules()
    ), "fused test must execute a TRT engine"
    disable_profiling(compiled)
    with torch.inference_mode():
        for case in ("random", "padding", "all_empty"):
            if case == "padding":
                x[:, 4:] = 0
                x[1] = 0
            elif case == "all_empty":
                x.zero_()
            expected = packed(x)
            for fn in (fused, compiled):
                actual = fn(x)
                torch.cuda.synchronize()
                passed, absolute, relative = compare_output(
                    actual, expected, 0.03, 0.003
                )
                assert passed, (case, absolute, relative)
                torch.testing.assert_close(
                    actual[x.eq(0).all(-1)], expected[x.eq(0).all(-1)], rtol=0, atol=0
                )
