# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch
import torch_tensorrt
from torch_tensorrt._utils import trt_rtx_targets_turing


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale", [None, 0.125])
@pytest.mark.parametrize("decompose_attention", [False, True])
@pytest.mark.parametrize("mask_dtype", [None, torch.bool, torch.float16])
def test_native_attention_fp32_acc_cancellation(scale, decompose_attention, mask_dtype):
    if decompose_attention and trt_rtx_targets_turing():
        pytest.skip("TensorRT-RTX on SM75 requires fallback for decomposed FP32 GEMMs")

    class Attention(torch.nn.Module):
        def __init__(self, mask):
            super().__init__()
            self.register_buffer("mask", mask)

        def forward(self, query, key, value):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=self.mask, scale=scale
            )

    # Three K tiles contribute 128, 1/64 and -128 after scaling.
    # FP16 accumulation loses the small term before cancellation.
    query = torch.zeros((1, 2, 64, 64), device="cuda", dtype=torch.float16)
    query[..., 0] = 32
    query[..., 16] = 0.125
    query[..., 32] = 32
    key = torch.zeros_like(query)
    key[..., 1::2, 0] = 32
    key[..., 1::2, 16] = 1
    key[..., 1::2, 32] = -32
    value = torch.zeros_like(query)
    value[..., 1::2, :] = 1
    mask = None
    if mask_dtype == torch.bool:
        mask = torch.ones((64, 64), device="cuda", dtype=mask_dtype)
        mask[:, -1:] = False
    elif mask_dtype == torch.float16:
        # Additive masks stay on the original path. Check that the engine
        # builds and masks the last key without requiring FP32 accumulation.
        query[..., 16] = 0
        mask = torch.zeros((64, 64), device="cuda", dtype=mask_dtype)
        mask[:, -1:] = float("-inf")
    model = Attention(mask).eval()
    exported = torch.export.export(model, (query, key, value))
    compiled = torch_tensorrt.dynamo.compile(
        exported,
        inputs=[query, key, value],
        use_fp32_acc=True,
        decompose_attention=decompose_attention,
        min_block_size=1,
        disable_tf32=False,
        require_full_compilation=True,
    )
    with torch.no_grad():
        result = compiled(query, key, value)
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(),
            key.float(),
            value.float(),
            attn_mask=mask.float() if mask_dtype == torch.float16 else mask,
            scale=scale,
        ).half()
    assert result.dtype == query.dtype
    torch.testing.assert_close(result, reference, rtol=0, atol=5e-4)
