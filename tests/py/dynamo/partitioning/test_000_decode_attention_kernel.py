# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys
import tempfile
import textwrap
from unittest import mock

import tensorrt as trt
import torch
import torch.nn.functional as F
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._engine_cache import BaseEngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import aten_ops_converters, impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion._ConverterRegistry import DYNAMO_CONVERTERS


class Attention(torch.nn.Module):
    def __init__(self, masked, gqa, scale=None):
        super().__init__()
        self.masked, self.gqa, self.scale = masked, gqa, scale

    def forward(self, q, k, v, mask):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask if self.masked else None,
            enable_gqa=self.gqa,
            scale=self.scale,
        )


class FixedHeadsAttention(Attention):
    # A head count the program fixes is a SymInt with a constant value.
    def forward(self, q, k, v, mask):
        torch._check(q.shape[1] == 8)
        return super().forward(q, k, v, mask)


class SharedQueryAttention(torch.nn.Module):
    def forward(self, q, k1, v1, k2, v2):
        return F.scaled_dot_product_attention(
            q, k1, v1
        ) + F.scaled_dot_product_attention(q, k2, v2)


class FlatQueryAttention(Attention):
    # As in Llama: under a dynamic batch, TensorRT reports this query's head count as -1.
    def forward(self, x, k, v, mask):
        q = x.view(x.shape[0], 1, -1, k.shape[-1]).transpose(1, 2)
        return super().forward(q, k, v, mask)


def _kernel_spy():
    return mock.patch.object(
        impl.attention,
        "decode_attention_kernel",
        wraps=impl.attention.decode_attention_kernel,
    )


def _sdpa_node(model, inputs, dynamic_shapes=None):
    program = torch.export.export(
        model.eval(), tuple(inputs), dynamic_shapes=dynamic_shapes
    )
    return next(
        node
        for node in program.graph.nodes
        if node.target == torch.ops.aten.scaled_dot_product_attention.default
    )


def _compile(model, inputs, **kwargs):
    with torch.no_grad(), _kernel_spy() as spy:
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model.eval(), tuple(inputs)),
            inputs=inputs,
            min_block_size=1,
            decode_attention_kernel=True,
            **kwargs,
        )
        out = compiled(*inputs)
    return spy.call_count, out


def _reference(q, k, v, mask, scale=None):
    group = q.shape[1] // k.shape[1]
    w = (
        q.float()
        @ k.float().repeat_interleave(group, 1).transpose(-1, -2)
        * (scale or q.shape[-1] ** -0.5)
    )
    if mask is not None:
        w = w + mask.float()
    return torch.softmax(w, -1) @ v.float().repeat_interleave(group, 1)


# Runs a serialized engine in a process without Triton or Torch-TensorRT.
_EXECUTE = textwrap.dedent("""
    import sys

    import tensorrt as trt
    import torch

    engine_path, io_path, out_path = sys.argv[1:]
    io = {name: t.cuda() for name, t in torch.load(io_path).items()}
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        context = runtime.deserialize_cuda_engine(f.read()).create_execution_context()
    for name in ("q", "k", "v", "mask"):
        context.set_input_shape(name, tuple(io[name].shape))
    for name, tensor in io.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.save(io["out"].cpu(), out_path)
    assert "triton" not in sys.modules and "torch_tensorrt" not in sys.modules
    """)


class TestDecodeAttentionKernel(TestCase):
    def setUp(self):
        reason = aten_ops_converters._grouped_mm_kernel_unavailable()
        if reason is not None:
            self.skipTest(reason)

    @parameterized.expand(
        [
            # name, batch, q heads, kv heads, head dim, cache length,
            # mask batch and heads (None: no mask), mask dtype, dtype
            ("gqa_masked_bf16", 1, 24, 8, 128, 2048, (1, 24), None, torch.bfloat16),
            ("gqa_odd_length", 1, 24, 8, 128, 2049, (1, 24), None, torch.bfloat16),
            ("gqa_no_mask", 1, 24, 8, 128, 1000, None, None, torch.bfloat16),
            ("mha_fp16_mask_over_heads", 2, 8, 8, 64, 777, (2, 1), None, torch.float16),
            ("gqa_mask_over_batch", 2, 8, 2, 64, 640, (1, 8), None, torch.float16),
            ("fp32_mask", 2, 8, 2, 64, 640, (2, 1), torch.float32, torch.bfloat16),
            ("head_size_80", 2, 8, 2, 80, 640, (2, 1), None, torch.bfloat16),
            # The plugin gets the scale as an attribute.
            ("scale", 1, 8, 2, 64, 640, (1, 8), None, torch.float16, 0.3),
        ]
    )
    def test_kernel_matches_pytorch(
        self,
        _,
        batch,
        heads,
        kv_heads,
        dim,
        length,
        mask_dims,
        mask_dtype,
        dtype,
        scale=None,
    ):
        torch.manual_seed(0)
        q = torch.randn(batch, heads, 1, dim, dtype=dtype, device="cuda")
        k = torch.randn(batch, kv_heads, length, dim, dtype=dtype, device="cuda")
        v = torch.randn(batch, kv_heads, length, dim, dtype=dtype, device="cuda")
        mask = torch.randn(
            *(mask_dims or (1, 1)), 1, length, dtype=mask_dtype or dtype, device="cuda"
        )
        # The end of a static cache is masked out, as during decoding.
        mask[..., length * 3 // 4 :] = float("-inf")
        calls, out = _compile(
            Attention(mask_dims is not None, heads != kv_heads, scale), [q, k, v, mask]
        )
        self.assertEqual(calls, 1)
        expected = _reference(q, k, v, mask if mask_dims is not None else None, scale)
        torch.testing.assert_close(out.float(), expected, rtol=0, atol=2e-2)

    def test_splits_stay_at_most_128(self):
        # Merging 256 chunks, as 132 SMs would give one key head, is slower than 128.
        from torch_tensorrt.dynamo.conversion.impl import _decode_attention_kernel

        properties = mock.Mock(multi_processor_count=132)
        with mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ):
            self.assertEqual(_decode_attention_kernel.num_splits(1, 1, None), 128)

    def test_takes_a_constant_symbolic_head_count(self):
        q = torch.randn(1, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 8, 128, 64, dtype=torch.bfloat16, device="cuda")
        node = _sdpa_node(
            FixedHeadsAttention(False, False),
            [q, k, k, None],
            ({1: torch.export.Dim.AUTO}, None, None, None),
        )
        self.assertIsInstance(node.args[0].meta["val"].shape[1], torch.SymInt)
        with mock.patch.object(
            DYNAMO_CONVERTERS,
            "compilation_settings",
            CompilationSettings(decode_attention_kernel=True),
        ):
            converter = DYNAMO_CONVERTERS[node][0]
        self.assertIs(converter, aten_ops_converters.aten_ops_decode_attention_kernel)

    def test_engine_cache_key_records_whether_the_kernel_takes_the_op(self):
        # Whether the kernel builds depends on the machine, so an engine cached where it
        # did not must not be reused where it does, and the other way round.
        from torch_tensorrt.dynamo.conversion.impl import _decode_attention_kernel

        q = torch.randn(1, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 8, 128, 64, dtype=torch.bfloat16, device="cuda")
        node = _sdpa_node(Attention(False, False), [q, k, k, None])
        settings = CompilationSettings(decode_attention_kernel=True)

        def key():
            return BaseEngineCache.get_hash(
                torch.fx.GraphModule({}, node.graph), [], settings
            )

        taken = key()
        with mock.patch.object(
            _decode_attention_kernel,
            "compile_kernels",
            side_effect=RuntimeError("no kernel"),
        ):
            self.assertNotEqual(key(), taken)

    @parameterized.expand(
        [
            ("query_head_size", (1, 8, 1, 32), (1, 8, 128, 64), None, "query"),
            ("key_heads", (1, 8, 1, 64), (1, 4, 128, 64), None, "key"),
            ("mask_heads", (1, 8, 1, 64), (1, 8, 128, 64), (1, 2, 1, 128), "mask"),
        ]
    )
    def test_shapes_other_than_the_kernel_was_built_for_are_refused(
        self, _, query_shape, key_shape, mask_shape, what
    ):
        q = torch.randn(1, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 8, 128, 64, dtype=torch.bfloat16, device="cuda")
        mask = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16, device="cuda")
        node = _sdpa_node(Attention(mask_shape is not None, False), [q, k, k, mask])
        network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        query, key, value, attn_mask = (
            network.add_input(name, trt.bfloat16, shape) if shape else None
            for name, shape in (
                ("q", query_shape),
                ("k", key_shape),
                ("v", key_shape),
                ("mask", mask_shape),
            )
        )
        ctx = ConversionContext(network)
        ctx.current_node = node
        with self.assertRaisesRegex(ValueError, f"{what} must have shape"):
            impl.attention.decode_attention_kernel(
                ctx,
                node.target,
                SourceIR.ATEN,
                "attention",
                query,
                key,
                value,
                attn_mask,
                None,
            )

    def test_fully_masked_query_matches_pytorch(self):
        # PyTorch gives zeros where the mask is -inf for every key. Its default CUDA
        # kernels also give zeros for bfloat16's lowest value, which overflows.
        torch.manual_seed(0)
        q = torch.randn(3, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(3, 8, 300, 64, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(3, 8, 300, 64, dtype=torch.bfloat16, device="cuda")
        mask = torch.zeros(3, 1, 1, 300, dtype=torch.bfloat16, device="cuda")
        mask[0] = float("-inf")
        mask[1] = torch.finfo(torch.bfloat16).min
        calls, out = _compile(Attention(True, False), [q, k, v, mask])
        self.assertEqual(calls, 1)
        with torch.no_grad():
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.testing.assert_close(out, expected, rtol=0, atol=2e-2)

    def test_bool_mask_matches_pytorch(self):
        torch.manual_seed(0)
        q = torch.randn(2, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(2, 2, 640, 64, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(2, 2, 640, 64, dtype=torch.bfloat16, device="cuda")
        mask = torch.rand(2, 1, 1, 640, device="cuda") > 0.2
        mask[..., 480:] = False
        calls, out = _compile(Attention(True, True), [q, k, v, mask])
        self.assertEqual(calls, 1)
        with torch.no_grad():
            expected = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, enable_gqa=True
            )
        torch.testing.assert_close(out, expected, rtol=0, atol=2e-2)

    def test_attentions_sharing_a_query_use_the_kernel(self):
        # IAttention declines them, and they must reach the kernel, not the decomposition.
        torch.manual_seed(0)
        q = torch.randn(1, 8, 1, 64, dtype=torch.bfloat16, device="cuda")
        kv = [
            torch.randn(1, 8, 256, 64, dtype=torch.bfloat16, device="cuda")
            for _ in range(4)
        ]
        calls, out = _compile(SharedQueryAttention(), [q, *kv])
        self.assertEqual(calls, 2)
        expected = _reference(q, kv[0], kv[1], None) + _reference(q, kv[2], kv[3], None)
        torch.testing.assert_close(out.float(), expected, rtol=0, atol=4e-2)

    def test_dynamic_batch_and_length_engine_runs_without_triton(self):
        torch.manual_seed(0)
        heads, kv_heads, dim = 8, 2, 64
        batch = torch.export.Dim("batch", min=1, max=8)
        length = torch.export.Dim("length", min=2, max=1024)

        def tensors(b, s):
            q = torch.randn(b, 1, heads * dim, dtype=torch.float16, device="cuda")
            k = torch.randn(b, kv_heads, s, dim, dtype=torch.float16, device="cuda")
            v = torch.randn(b, kv_heads, s, dim, dtype=torch.float16, device="cuda")
            mask = torch.randn(b, 1, 1, s, dtype=torch.float16, device="cuda")
            return q, k, v, mask

        example = tensors(2, 256)
        inputs = [
            torch_tensorrt.Input(
                min_shape=(1, 1, heads * dim),
                opt_shape=(2, 1, heads * dim),
                max_shape=(8, 1, heads * dim),
                dtype=torch.float16,
            ),
            *(
                torch_tensorrt.Input(
                    min_shape=(1, kv_heads, 2, dim),
                    opt_shape=(2, kv_heads, 256, dim),
                    max_shape=(8, kv_heads, 1024, dim),
                    dtype=torch.float16,
                )
                for _ in range(2)
            ),
            torch_tensorrt.Input(
                min_shape=(1, 1, 1, 2),
                opt_shape=(2, 1, 1, 256),
                max_shape=(8, 1, 1, 1024),
                dtype=torch.float16,
            ),
        ]
        dynamic_shapes = (
            {0: batch},
            {0: batch, 2: length},
            {0: batch, 2: length},
            {0: batch, 3: length},
        )
        model = FlatQueryAttention(True, True).eval()
        with torch.no_grad(), _kernel_spy() as spy:
            serialized = (
                torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                    torch.export.export(model, example, dynamic_shapes=dynamic_shapes),
                    arg_inputs=inputs,
                    min_block_size=1,
                    decode_attention_kernel=True,
                    arg_input_binding_names=("q", "k", "v", "mask"),
                    output_binding_names="out",
                )
            )
        self.assertEqual(spy.call_count, 1)
        # A batch and a length other than the ones the engine was built from.
        q, k, v, mask = tensors(3, 300)
        out = torch.full((3, heads, 1, dim), 7.0, dtype=torch.float16, device="cuda")
        with tempfile.TemporaryDirectory() as tmp:
            engine, io, result = (
                os.path.join(tmp, f) for f in ("engine", "io.pt", "out.pt")
            )
            with open(engine, "wb") as f:
                f.write(serialized)
            torch.save(
                {
                    name: t.cpu()
                    for name, t in zip(
                        ("q", "k", "v", "mask", "out"), (q, k, v, mask, out)
                    )
                },
                io,
            )
            subprocess.run(
                [sys.executable, "-c", _EXECUTE, engine, io, result], check=True
            )
            out = torch.load(result).cuda()
        torch.testing.assert_close(
            out.float(),
            _reference(q.view(3, 1, heads, dim).transpose(1, 2), k, v, mask),
            rtol=0,
            atol=2e-2,
        )

    def test_declines_more_than_one_query_row(self):
        q = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 8, 128, 64, dtype=torch.bfloat16, device="cuda")
        mask = torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16, device="cuda")
        calls, out = _compile(Attention(True, False), [q, k, k, mask])
        self.assertEqual(calls, 0)
        torch.testing.assert_close(
            out.float(), _reference(q, k, k, mask), rtol=0, atol=2e-2
        )

    def test_declines_with_a_warning_when_the_kernel_does_not_build(self):
        # tl.dot needs a head size of at least 16.
        q = torch.randn(1, 8, 1, 8, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 8, 128, 8, dtype=torch.bfloat16, device="cuda")
        unused_mask = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16, device="cuda")
        with self.assertLogs(aten_ops_converters._LOGGER, "WARNING") as logs:
            calls, out = _compile(Attention(False, False), [q, k, k, unused_mask])
        self.assertEqual(calls, 0)
        self.assertTrue(
            any("does not build for this GPU and shape" in m for m in logs.output),
            logs.output,
        )
        self.assertEqual(
            sum("decode attention kernel is not used" in m for m in logs.output), 1
        )
        torch.testing.assert_close(
            out.float(), _reference(q, k, k, None), rtol=0, atol=2e-2
        )


if __name__ == "__main__":
    run_tests()
