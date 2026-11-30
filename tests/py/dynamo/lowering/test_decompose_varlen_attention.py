# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import unittest

import torch
import torch.nn.functional as F
from parameterized import parameterized
from torch.nn.attention.varlen import AuxRequest, varlen_attn
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import DYNAMO_CONVERTERS
from torch_tensorrt.dynamo.lowering import get_decompositions, post_lowering
from torch_tensorrt.dynamo.lowering.passes.decompose_varlen_attention import (
    decompose_varlen_attention,
)

VARLEN = torch.ops.torch_attn._varlen_attn.default
SDPA = torch.ops.aten.scaled_dot_product_attention.default


class PackedAttention(torch.nn.Module):
    def __init__(self, cu_q, cu_k, **kwargs):
        super().__init__()
        self.register_buffer("cu_q", torch.tensor(cu_q, dtype=torch.int32))
        self.register_buffer("cu_k", torch.tensor(cu_k, dtype=torch.int32))
        self.max_q = max(b - a for a, b in zip(cu_q, cu_q[1:]))
        self.max_k = max(b - a for a, b in zip(cu_k, cu_k[1:]))
        self.kwargs = kwargs

    def forward(self, q, k, v):
        return varlen_attn(
            q, k, v, self.cu_q, self.cu_k, self.max_q, self.max_k, **self.kwargs
        )


def _inputs(cu_q, cu_k, dtype=torch.float16, gqa=False, device="cpu"):
    return (
        torch.randn(cu_q[-1], 4, 32, dtype=dtype, device=device),
        torch.randn(cu_k[-1], 2 if gqa else 4, 32, dtype=dtype, device=device),
        torch.randn(cu_k[-1], 2 if gqa else 4, 32, dtype=dtype, device=device),
    )


def _reference(q, k, v, cu_q, cu_k, scale=None, enable_gqa=False):
    # Independent per-sequence reference: no global mask or sequence-ID construction.
    outputs = []
    for qs, qe, ks, ke in zip(cu_q, cu_q[1:], cu_k, cu_k[1:]):
        result = F.scaled_dot_product_attention(
            q[qs:qe].float().transpose(0, 1).unsqueeze(0),
            k[ks:ke].float().transpose(0, 1).unsqueeze(0),
            v[ks:ke].float().transpose(0, 1).unsqueeze(0),
            scale=scale,
            enable_gqa=enable_gqa,
        )
        outputs.append(result.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outputs)


def _targets(gm):
    return {node.target for node in gm.graph.nodes if node.op == "call_function"}


class TestDecomposeVarlenAttention(unittest.TestCase):
    @parameterized.expand(
        [
            ("self_fp16", [0, 2, 7], [0, 2, 7], torch.float16, None, False),
            ("self_bf16", [0, 2, 7], [0, 2, 7], torch.bfloat16, None, False),
            ("cross", [0, 2, 7], [0, 3, 9], torch.float16, None, False),
            ("scale", [0, 2, 7], [0, 3, 9], torch.float16, 0.25, False),
            ("gqa", [0, 2, 7], [0, 3, 9], torch.float16, None, True),
            ("one_sequence", [0, 5], [0, 8], torch.float16, None, False),
            ("empty_sequence", [0, 2, 2, 7], [0, 3, 3, 9], torch.float16, None, False),
        ]
    )
    def test_matches_independent_sequences(self, _, cu_q, cu_k, dtype, scale, gqa):
        torch.manual_seed(0)
        inputs = _inputs(cu_q, cu_k, dtype, gqa)
        module = PackedAttention(cu_q, cu_k, scale=scale, enable_gqa=gqa).eval()
        gm = torch.export.export(module, inputs).module()
        self.assertIn(VARLEN, _targets(gm))
        gm = decompose_varlen_attention(gm, CompilationSettings())
        self.assertNotIn(VARLEN, _targets(gm))
        self.assertIn(SDPA, _targets(gm))
        gm.graph.lint()
        torch.testing.assert_close(
            gm(*inputs),
            _reference(*inputs, cu_q, cu_k, scale=scale, enable_gqa=gqa),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_sequences_cannot_read_each_other(self):
        cu = [0, 2, 5, 9]
        q, k, v = _inputs(cu, cu)
        q.zero_()
        k.zero_()
        for i, (start, end) in enumerate(zip(cu, cu[1:])):
            v[start:end].fill_(i + 1)
        gm = torch.export.export(PackedAttention(cu, cu), (q, k, v)).module()
        gm = decompose_varlen_attention(gm, CompilationSettings())
        torch.testing.assert_close(gm(q, k, v), v, atol=0, rtol=0)

    @parameterized.expand(
        [
            ("causal", {"window_size": (-1, 0)}),
            ("sliding_window", {"window_size": (2, 0)}),
            ("lse", {"return_aux": AuxRequest(lse=True)}),
            ("split_kv", {"num_splits": 1}),
        ]
    )
    def test_unsupported_options_preserve_fallback(self, _, kwargs):
        cu = [0, 2, 7]
        inputs = _inputs(cu, cu)
        gm = torch.export.export(PackedAttention(cu, cu, **kwargs), inputs).module()
        before = gm.code
        decompose_varlen_attention(gm, CompilationSettings())
        self.assertEqual(before, gm.code)
        self.assertIn(VARLEN, _targets(gm))

    def test_runtime_boundaries_preserve_fallback(self):
        class RuntimeBoundaries(torch.nn.Module):
            def forward(self, q, k, v, cu):
                return varlen_attn(q, k, v, cu, cu, 5, 5)

        inputs = _inputs([0, 2, 7], [0, 2, 7]) + (
            torch.tensor([0, 2, 7], dtype=torch.int32),
        )
        gm = torch.export.export(RuntimeBoundaries(), inputs).module()
        decompose_varlen_attention(gm, CompilationSettings())
        self.assertIn(VARLEN, _targets(gm))

    @parameterized.expand(
        [
            ("nonzero_start", [1, 2, 7], [0, 2, 7]),
            ("wrong_end", [0, 2, 6], [0, 2, 7]),
            ("decreasing", [0, 5, 4, 7], [0, 2, 5, 7]),
            ("empty_keys", [0, 2, 7], [0, 0, 7]),
        ]
    )
    def test_invalid_boundaries_preserve_fallback(self, _, cu_q, cu_k):
        module = PackedAttention([0, 2, 7], [0, 2, 7])
        module.cu_q = torch.tensor(cu_q, dtype=torch.int32)
        module.cu_k = torch.tensor(cu_k, dtype=torch.int32)
        inputs = _inputs([0, 2, 7], [0, 2, 7])
        gm = torch.export.export(module, inputs).module()
        decompose_varlen_attention(gm, CompilationSettings())
        self.assertIn(VARLEN, _targets(gm))

    @parameterized.expand([("op", False), ("qualified_name", True)])
    def test_explicit_torch_execution_is_respected(self, _, qualified_name):
        cu = [0, 2, 7]
        gm = torch.export.export(PackedAttention(cu, cu), _inputs(cu, cu)).module()
        settings = CompilationSettings(
            torch_executed_ops={
                (
                    "torch.ops.torch_attn._varlen_attn.default"
                    if qualified_name
                    else VARLEN
                )
            }
        )
        decompose_varlen_attention(gm, settings)
        self.assertIn(VARLEN, _targets(gm))

    def test_decompose_attention_setting(self):
        cu = [0, 2, 7]
        inputs = _inputs(cu, cu)
        gm = torch.export.export(PackedAttention(cu, cu), inputs).module()
        gm = decompose_varlen_attention(
            gm, CompilationSettings(decompose_attention=True)
        )
        self.assertNotIn(VARLEN, _targets(gm))
        self.assertNotIn(SDPA, _targets(gm))
        torch.testing.assert_close(
            gm(*inputs), _reference(*inputs, cu, cu), atol=2e-2, rtol=2e-2
        )

    def test_refit_preserves_fallback(self):
        cu = [0, 2, 7]
        gm = torch.export.export(PackedAttention(cu, cu), _inputs(cu, cu)).module()
        decompose_varlen_attention(gm, CompilationSettings(immutable_weights=False))
        self.assertIn(VARLEN, _targets(gm))

    def test_module_exclusion_is_respected(self):
        cu = [0, 2, 7]
        gm = torch.export.export(PackedAttention(cu, cu), _inputs(cu, cu)).module()
        settings = CompilationSettings(
            torch_executed_modules={
                f"{PackedAttention.__module__}.{PackedAttention.__qualname__}"
            }
        )
        decompose_varlen_attention(gm, settings)
        self.assertIn(VARLEN, _targets(gm))

    @parameterized.expand([("lse", 1), ("rng", 2)])
    def test_live_private_auxiliary_output_preserves_fallback(self, _, index):
        cu = [0, 2, 7]
        gm = torch.export.export(PackedAttention(cu, cu), _inputs(cu, cu)).module()
        varlen = next(node for node in gm.graph.nodes if node.target == VARLEN)
        aux = next(user for user in varlen.users if user.args[1] == index)
        output = next(node for node in gm.graph.nodes if node.op == "output")
        output.args = ((aux,),)
        gm.recompile()
        decompose_varlen_attention(gm, CompilationSettings())
        self.assertIn(VARLEN, _targets(gm))

    def test_whole_private_tuple_preserves_fallback(self):
        cu = [0, 2, 7]
        gm = torch.export.export(PackedAttention(cu, cu), _inputs(cu, cu)).module()
        varlen = next(node for node in gm.graph.nodes if node.target == VARLEN)
        output = next(node for node in gm.graph.nodes if node.op == "output")
        # A direct tuple user must be declined even though an FX output node
        # has no users of its own.
        output.args = ((varlen,),)
        gm.recompile()
        before = gm.code
        decompose_varlen_attention(gm, CompilationSettings())
        self.assertEqual(gm.code, before)
        gm.graph.lint()

    @parameterized.expand([("native_sdpa", False), ("decomposed_sdpa", True)])
    def test_default_lowering_pipeline(self, _, decompose_attention):
        cu_q, cu_k = [0, 2, 7], [0, 3, 9]
        inputs = _inputs(cu_q, cu_k)
        program = torch.export.export(PackedAttention(cu_q, cu_k), inputs)
        gm = program.run_decompositions(
            get_decompositions(decompose_attention=decompose_attention)
        ).module()
        settings = CompilationSettings(
            decompose_attention=decompose_attention,
            target_compute_capabilities=(
                [(12, 0)] if ENABLED_FEATURES.tensorrt_rtx else None
            ),
        )
        gm = post_lowering(gm, settings)
        self.assertNotIn(VARLEN, _targets(gm))
        DYNAMO_CONVERTERS.set_compilation_settings(settings)
        unsupported = [
            str(node.target)
            for node in gm.graph.nodes
            if node.op == "call_function" and DYNAMO_CONVERTERS.get(node) is None
        ]
        self.assertEqual(unsupported, [])
        torch.testing.assert_close(
            gm(*inputs), _reference(*inputs, cu_q, cu_k), atol=2e-2, rtol=2e-2
        )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and TensorRT")
class TestVarlenAttentionTensorRT(unittest.TestCase):
    @parameterized.expand([("fp16", torch.float16), ("bf16", torch.bfloat16)])
    def test_full_compilation(self, _, dtype):
        import torch_tensorrt

        if torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("PyTorch varlen attention requires SM80 or newer")
        cu_q, cu_k = [0, 64, 96, 256], [0, 64, 96, 256]
        module = PackedAttention(cu_q, cu_k).eval().cuda()
        inputs = _inputs(cu_q, cu_k, dtype=dtype, device="cuda")
        with torch.no_grad():
            expected = module(*inputs)
            program = torch.export.export(copy.deepcopy(module), inputs)
            compiled = torch_tensorrt.dynamo.compile(
                program,
                arg_inputs=inputs,
                min_block_size=1,
                require_full_compilation=True,
                use_python_runtime=True,
                enabled_precisions={dtype},
            )
            actual = compiled(*inputs)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            actual,
            _reference(*inputs, cu_q, cu_k),
            atol=2e-2,
            rtol=2e-2,
        )
        self.assertTrue(
            any("_run_on_acc" in name for name, _ in compiled.named_children())
        )
        self.assertFalse(
            any("_run_on_gpu" in name for name, _ in compiled.named_children())
        )


if __name__ == "__main__":
    unittest.main()
