# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import ENABLED_FEATURES, Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import TRTInterpreter, impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    attention_capability_validator,
)

from .harness import DispatchTestCase, skip_if_trt_rtx_turing

import tensorrt as trt  # isort: skip  # imported after torch_tensorrt for RTX alias


class RepeatedAttention(nn.Module):
    """Runs one attention block three times on one input, as classifier-free guidance does twice."""

    def __init__(self, scale=None, upcast=False):
        super().__init__()
        self.query = nn.Linear(32, 64, bias=False)
        self.key = nn.Linear(40, 64, bias=False)
        self.scale, self.upcast = scale, upcast

    def attend(self, x, context):
        # A new constant for each call, a view with a step. TensorRT merges equal small constants.
        query = self.query(x) * x.new_tensor([8.0, 0.0])[::2]
        query, key = (
            t.unflatten(-1, (4, 16)).transpose(1, 2) for t in (query, self.key(context))
        )
        if self.upcast:
            query, key = query.float(), key.float()
        return nn.functional.scaled_dot_product_attention(
            query, key, key, scale=self.scale
        ).to(x.dtype)

    def forward(self, x, a, b):
        same = x.transpose(0, 1).transpose(0, 1)
        return self.attend(x, a), self.attend(x, b), self.attend(same, a)


class AttentionInBranches(nn.Module):
    """Reads one query in both branches of a torch.cond, and two equal ones after it."""

    def forward(self, x, a, b):
        def attend(x):
            return nn.functional.scaled_dot_product_attention(x, x, x)

        x = x[None]
        branch = torch.cond(x.sum() > 0, attend, attend, (x,))
        efficient = torch.ops.aten._scaled_dot_product_efficient_attention.default
        return branch, attend(x.tanh()), efficient(x.tanh(), x, x, None, False)[0]


def build_repeated_attention(rank, dtype, scale):
    model = RepeatedAttention(scale).eval().to("cuda", dtype)
    inputs = tuple(torch.randn(1, 16, n).to("cuda", dtype) for n in (32, 40, 40))
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=inputs,
        deduplicate_weights=True,
        require_full_compilation=True,
    )
    torch.testing.assert_close(trt_model(*inputs), model(*inputs), rtol=1e-2, atol=1e-2)


class TestScaledDotProductAttention(DispatchTestCase):
    @parameterized.expand(
        [
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                0.1,
                torch.float16,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                None,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                0.5,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 128),
                False,
                1.0,
                torch.float16,
                0.0,
                False,
            ),
            (
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 128),
                False,
                2.0,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 1, 64),
                (4, 8, 4, 64),
                (4, 8, 4, 64),
                (1, 1, 4),
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),  # decoder-style single-token attention
        ]
    )
    def test_sdpa_bool_mask(
        self,
        q_shape,
        k_shape,
        v_shape,
        attn_mask_shape,
        is_causal,
        scale,
        dtype,
        dropout_p=0.0,
        enable_gqa=False,
    ):
        if dtype == torch.float32:
            skip_if_trt_rtx_turing(self, "FP32 scaled dot-product attention")

        class SDPA(nn.Module):
            def forward(self, query, key, value, attn_mask=None):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    attn_mask,
                    dropout_p,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        inputs = []
        query = torch.randn(q_shape, dtype=dtype)
        key = torch.rand(k_shape, dtype=dtype)
        value = torch.rand(v_shape, dtype=dtype)
        inputs.extend([query, key, value])
        if attn_mask_shape is not None:
            # bool mask
            attn_mask = torch.randint(0, 2, attn_mask_shape, dtype=torch.bool)
            inputs.append(attn_mask)
        self.run_test(
            SDPA(),
            inputs,
            rtol=1e-2,
            atol=1e-2,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                0.1,
                torch.float16,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                None,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                0.5,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 128),
                False,
                1.0,
                torch.float16,
                0.0,
                False,
            ),
            (
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 64),
                (2, 8, 128, 128),
                False,
                2.0,
                torch.float32,
                0.0,
                False,
            ),
            (
                (4, 8, 1, 64),
                (4, 8, 4, 64),
                (4, 8, 4, 64),
                (1, 1, 4),
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),  # decoder-style single-token attention
        ]
    )
    def test_sdpa_fp_mask(
        self,
        q_shape,
        k_shape,
        v_shape,
        attn_mask_shape,
        is_causal,
        scale,
        dtype,
        dropout_p=0.0,
        enable_gqa=False,
    ):
        if dtype == torch.float32:
            skip_if_trt_rtx_turing(self, "FP32 scaled dot-product attention")

        class SDPA(nn.Module):
            def forward(self, query, key, value, attn_mask=None):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    attn_mask,
                    dropout_p,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        inputs = []
        query = torch.randn(q_shape, dtype=dtype)
        key = torch.rand(k_shape, dtype=dtype)
        value = torch.rand(v_shape, dtype=dtype)
        inputs.extend([query, key, value])
        if attn_mask_shape is not None:
            # fp mask
            attn_mask = torch.randn(attn_mask_shape, dtype=dtype)
            inputs.append(attn_mask)
        self.run_test(
            SDPA(),
            inputs,
            rtol=1e-2,
            atol=1e-2,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                None,
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                None,
                True,
                None,
                torch.float32,
                0.0,
                False,
            ),
            (
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 16), (4, 8, 32, 16), (16, 8, 32, 16)],
                [(2, 8, 32, 32), (4, 8, 32, 32), (16, 8, 32, 32)],
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),
            (
                [(2, 4, 128, 64), (4, 4, 128, 64), (8, 4, 128, 64)],
                [(2, 4, 128, 64), (4, 4, 128, 64), (8, 4, 128, 64)],
                [(2, 4, 128, 64), (4, 4, 128, 64), (8, 4, 128, 64)],
                [(2, 4, 128, 128), (4, 4, 128, 128), (8, 4, 128, 128)],
                # is_causal must be False when an explicit attn_mask is provided:
                # newer torch rejects passing both to scaled_dot_product_attention
                # ("Explicit attn_mask should not be set when is_causal=True").
                False,
                2.0,
                torch.float32,
                0.0,
                False,
            ),
            (
                [(2, 8, 1, 64), (4, 8, 1, 64), (8, 8, 1, 64)],
                [(2, 8, 4, 64), (4, 8, 4, 64), (8, 8, 4, 64)],
                [(2, 8, 4, 64), (4, 8, 4, 64), (8, 8, 4, 64)],
                [(1, 1, 4), (1, 1, 4), (1, 1, 4)],
                False,
                None,
                torch.float16,
                0.0,
                False,
            ),  # decoder-style single-token attention
        ]
    )
    def test_dynamic_sdpa_fp_mask(
        self,
        q_shape,
        k_shape,
        v_shape,
        attn_mask_shape,
        is_causal,
        scale,
        dtype,
        dropout_p=0.0,
        enable_gqa=False,
    ):
        if dtype == torch.float32:
            skip_if_trt_rtx_turing(self, "FP32 scaled dot-product attention")

        class SDPA(nn.Module):
            def forward(self, query, key, value, attn_mask=None):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    attn_mask,
                    dropout_p,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        input_specs = [
            Input(
                min_shape=q_shape[0],
                opt_shape=q_shape[1],
                max_shape=q_shape[2],
                dtype=dtype,
            ),
            Input(
                min_shape=k_shape[0],
                opt_shape=k_shape[1],
                max_shape=k_shape[2],
                dtype=dtype,
            ),
            Input(
                min_shape=v_shape[0],
                opt_shape=v_shape[1],
                max_shape=v_shape[2],
                dtype=dtype,
            ),
        ]
        if attn_mask_shape is not None:
            input_specs.append(
                Input(
                    min_shape=attn_mask_shape[0],
                    opt_shape=attn_mask_shape[1],
                    max_shape=attn_mask_shape[2],
                    dtype=dtype,
                ),
            )
        self.run_test_with_dynamic_shape(SDPA(), input_specs, output_dtypes=[dtype])

    @parameterized.expand(["sdpa", "efficient"])
    def test_sdpa_default_scale_bf16(self, op):
        skip_if_trt_rtx_turing(self, "bfloat16")

        class SDPA(nn.Module):
            def forward(self, query, key, value):
                if op == "efficient":
                    return (
                        torch.ops.aten._scaled_dot_product_efficient_attention.default(
                            query, key, value, None, False
                        )[0]
                    )
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query, key, value
                )

        # A peaked softmax magnifies any bfloat16 rounding of the scaled query,
        # and sqrt(80) is not a power of two, so dividing by it rounds.
        shape = (2, 8, 64, 80)
        query = 4 * torch.randn(shape, dtype=torch.bfloat16)
        key = 4 * torch.randn(shape, dtype=torch.bfloat16)
        value = torch.randn(shape, dtype=torch.bfloat16)
        self.run_test(
            SDPA(), [query, key, value], rtol=1e-2, atol=1e-2, enable_passes=True
        )

    @parameterized.expand(
        [(trt.float16, True), (trt.float32, True), (trt.bfloat16, False)]
    )
    def test_default_scale_comes_from_query_shape_except_in_bf16(
        self, dtype, from_shape
    ):
        for attention in (
            impl.attention.scaled_dot_product_attention,
            impl.attention.scaled_dot_product_efficient_attention,
        ):
            network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            query, key, value = (
                network.add_input(n, dtype, (2, 8, 64, 80)) for n in "qkv"
            )
            attention(
                ConversionContext(network),
                torch.ops.aten.scaled_dot_product_attention.default,
                SourceIR.ATEN,
                "attention",
                query,
                key,
                value,
            )
            layers = {network.get_layer(i).type for i in range(network.num_layers)}
            with self.subTest(attention=attention.__name__):
                self.assertEqual(trt.LayerType.SHAPE in layers, from_shape)

    @parameterized.expand([(torch.bfloat16, None), (torch.float32, 0.2)])
    def test_attentions_on_equal_queries_build(self, *args):
        skip_if_trt_rtx_turing(self, "bfloat16")
        # The builder crash of NVIDIA/TensorRT#4963 would end this process, so build in a child.
        torch.multiprocessing.spawn(build_repeated_attention, args)

    @parameterized.expand(
        [
            ("own_weights", 0),
            ("shared_weights", 2),
            ("refit", 0),
            ("fp16", 0),
            ("fused_fp8", 0),
            ("upcast", 0),
            ("branches", 1),
        ]
    )
    def test_which_queries_are_kept_apart(self, case, count):
        skip_if_trt_rtx_turing(self, "bfloat16")
        dtype = torch.float16 if case == "fp16" else torch.bfloat16
        # With a given scale, TensorRT folds the casts of "upcast" into the attention.
        models = {
            "branches": AttentionInBranches(),
            "upcast": RepeatedAttention(0.2, True),
        }
        model = models.get(case, RepeatedAttention())
        inputs = [torch.randn(1, 16, n, dtype=dtype) for n in (32, 40, 40)]
        module = self.generate_graph(
            model.to(dtype), inputs, use_dynamo_tracer=True, enable_passes=True
        )
        for node in module.graph.nodes:
            if case == "fused_fp8" and "scaled_dot_product" in str(node.target):
                # Set by the pass that finds the FP8 attention of ModelOpt.
                node.meta["_fp8_softmax_scale"] = 1 / 448
        interpreter = TRTInterpreter(
            module,
            [Input.from_tensor(i) for i in inputs],
            compilation_settings=CompilationSettings(
                deduplicate_weights=case != "own_weights",
                immutable_weights=False,
                # A refit can make equal constants differ.
                refit_identical_engine_weights=case != "refit",
            ),
        )
        interpreter._construct_trt_network_def()
        numbers = [
            value.item() * 2.0**126
            for name, value in interpreter.ctx.weight_refit_map.items()
            if "query_apart" in name
        ]
        # TensorRT-RTX does not crash.
        expected = 0 if ENABLED_FEATURES.tensorrt_rtx else count
        self.assertEqual(numbers, list(range(1, expected + 1)))

    @parameterized.expand([("query", 0), ("value", 2)])
    def test_sdpa_constant_input(self, _, index):
        shape = (2, 8, 32, 16)

        class SDPA(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "constant", torch.randn(shape, dtype=torch.float16)
                )

            def forward(self, query, other):
                args = [query, other, other]
                args[index] = self.constant
                return torch.ops.aten.scaled_dot_product_attention.default(*args)

        inputs = [torch.randn(shape, dtype=torch.float16) for _ in range(2)]
        self.run_test(SDPA(), inputs, rtol=1e-2, atol=1e-2, enable_passes=True)

    def test_only_a_constant_key_is_declined(self):
        graph = torch.fx.Graph()
        query, value, start = (graph.placeholder(n) for n in ("q", "v", "start"))
        key = graph.get_attr("k")
        is_constant = {
            key: True,
            graph.call_function(torch.ops.aten.view.default, (key, [-1])): True,
            graph.call_function(torch.ops.aten.slice.Tensor, (key, 0, 0, 1)): True,
            # The slice offset comes from an input, so the key is not a constant.
            graph.call_function(torch.ops.aten.slice.Tensor, (key, 0, start)): False,
        }
        sdpa = torch.ops.aten.scaled_dot_product_attention.default
        for k, constant in is_constant.items():
            k.meta["val"] = torch.empty(1, dtype=torch.float16, device="meta")
            with self.subTest(key=k.name):
                node = graph.call_function(sdpa, (query, k, value))
                self.assertEqual(
                    attention_capability_validator(node, CompilationSettings()),
                    not constant,
                )

    @parameterized.expand([("sdpa", 1, 8), ("efficient", 6, 4)])
    def test_causal_with_unequal_lengths(self, op, query_len, key_len):
        # PyTorch aligns the causal mask to the top left, so a decode step attends to the first key only.
        class Causal(nn.Module):
            def forward(self, query, key, value):
                if op == "sdpa":
                    return torch.ops.aten.scaled_dot_product_attention.default(
                        query, key, value, None, 0.0, True
                    )
                return torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query, key, value, None, False, 0.0, True
                )[0]

        query = torch.randn(2, 4, query_len, 32, dtype=torch.float16)
        key, value = (
            torch.randn(2, 4, key_len, 32, dtype=torch.float16) for _ in range(2)
        )
        self.run_test(
            Causal(), [query, key, value], rtol=1e-2, atol=1e-2, enable_passes=True
        )

    def test_causal_mask_kind(self):
        # TensorRT's LOWER_RIGHT is PyTorch's mask for equal lengths and for its flash kernel.
        sdpa = torch.ops.aten.scaled_dot_product_attention.default
        flash = torch.ops.aten._scaled_dot_product_flash_attention.default
        efficient = torch.ops.aten._scaled_dot_product_efficient_attention.default

        class Attention(nn.Module):
            def forward(self, x, memory):
                return (
                    sdpa(x, x, x, None, 0.0, True),
                    efficient(x, memory, memory, None, False, 0.0, True)[0],
                )

        # Equal example lengths, so only the symbols can tell the second attention's lengths apart.
        ep = torch.export.export(
            Attention(),
            (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)),
            dynamic_shapes=({2: torch.export.Dim("x")}, {2: torch.export.Dim("m")}),
        )
        nodes = {n.target: n for n in ep.graph.nodes}
        same, different = nodes[sdpa], nodes[efficient]
        network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        four, six, dynamic = (
            network.add_input(name, trt.float16, (1, 2, length, 8))
            for name, length in (("four", 4), ("six", 6), ("dynamic", -1))
        )
        lower, upper = trt.CausalMaskKind.LOWER_RIGHT, trt.CausalMaskKind.UPPER_LEFT
        for node, target, query, key, kind in (
            (None, sdpa, four, four, lower),
            (None, sdpa, four, six, upper),
            (None, flash, four, six, lower),
            (same, sdpa, dynamic, dynamic, lower),
            (different, efficient, dynamic, dynamic, upper),
        ):
            with self.subTest(target=target, query=query.name, key=key.name, node=node):
                ctx = ConversionContext(network, current_node=node)
                self.assertEqual(
                    impl.attention._causal_mask_kind(ctx, target, query, key), kind
                )


class TestScaledDotProductEfficientAttention(DispatchTestCase):
    @parameterized.expand(
        [
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                1.0,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                None,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                True,
                0.5,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                True,
                2.0,
                torch.float32,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                False,
                2.0,
                torch.float32,
                0.0,
            ),
            (
                (4, 8, 1, 64),
                (4, 8, 8, 64),
                (4, 8, 8, 64),
                # attn_bias needs to match query @ key.transpose(-2, -1), and seq_k>=8 for kernel layout constraint to the FP16
                (4, 8, 1, 8),
                False,
                None,
                torch.float16,
                0.0,
            ),  # decoder-style single-token attention
            (
                (4, 8, 1, 64),
                (4, 8, 4, 64),
                (4, 8, 4, 64),
                (4, 8, 1, 4),  # need to match query @ key.transpose(-2, -1)
                False,
                2.0,
                torch.float32,
                0.0,
            ),  # decoder-style single-token attention
        ]
    )
    def test_efficient_sdpa(
        self,
        q_shape,
        k_shape,
        v_shape,
        attn_bias_shape,
        is_causal,
        scale,
        dtype,
        dropout_p=0.0,
    ):
        if dtype == torch.float32:
            skip_if_trt_rtx_turing(self, "FP32 scaled dot-product attention")

        class EfficientSDPA(nn.Module):
            def forward(self, query, key, value, attn_bias=None):
                attn = torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query,
                    key,
                    value,
                    attn_bias,
                    False,
                    dropout_p,
                    is_causal,
                    scale=scale,
                )
                return attn[0]

        inputs = []
        query = torch.randn(q_shape, dtype=dtype)
        key = torch.rand(k_shape, dtype=dtype)
        value = torch.rand(v_shape, dtype=dtype)
        inputs.extend([query, key, value])
        if attn_bias_shape is not None:
            # create a lower triangular mask that is 0 for lower and -inf for upper
            attn_bias = torch.zeros(attn_bias_shape, dtype=dtype)
            upper = torch.triu(
                torch.ones(attn_bias_shape, dtype=torch.bool), diagonal=1
            )
            attn_bias = attn_bias.masked_fill(upper, float("-inf"))
            inputs.append(attn_bias)
        self.run_test(
            EfficientSDPA(),
            inputs,
            rtol=1e-2,
            atol=1e-2,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                True,
                1.0,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                None,
                False,
                None,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                True,
                0.5,
                torch.float16,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                True,
                2.0,
                torch.float32,
                0.0,
            ),
            (
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 16),
                (4, 8, 32, 32),
                False,
                2.0,
                torch.float32,
                0.0,
            ),
            (
                (4, 8, 1, 64),
                (4, 8, 8, 64),
                (4, 8, 8, 64),
                # attn_bias needs to match query @ key.transpose(-2, -1), and seq_k>=8 for kernel layout constraint to the FP16
                (4, 8, 1, 8),
                False,
                None,
                torch.float16,
                0.0,
            ),  # decoder-style single-token attention
            (
                (4, 8, 1, 64),
                (4, 8, 4, 64),
                (4, 8, 4, 64),
                (4, 8, 1, 4),  # need to match query @ key.transpose(-2, -1)
                False,
                2.0,
                torch.float32,
                0.0,
            ),  # decoder-style single-token attention
        ]
    )
    def test_efficient_sdpa_random_attn_bias(
        self,
        q_shape,
        k_shape,
        v_shape,
        attn_bias_shape,
        is_causal,
        scale,
        dtype,
        dropout_p=0.0,
    ):
        if dtype == torch.float32:
            skip_if_trt_rtx_turing(self, "FP32 scaled dot-product attention")

        class EfficientSDPA(nn.Module):
            def forward(self, query, key, value, attn_bias=None):
                attn = torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query,
                    key,
                    value,
                    attn_bias,
                    False,
                    dropout_p,
                    is_causal,
                    scale=scale,
                )
                return attn[0]

        inputs = []
        query = torch.randn(q_shape, dtype=dtype)
        key = torch.rand(k_shape, dtype=dtype)
        value = torch.rand(v_shape, dtype=dtype)
        inputs.extend([query, key, value])
        if attn_bias_shape is not None:
            attn_bias = torch.randn(attn_bias_shape, dtype=dtype)
            inputs.append(attn_bias)
        self.run_test(
            EfficientSDPA(),
            inputs,
            rtol=1e-2,
            atol=1e-2,
            enable_passes=True,
        )

    def test_efficient_sdpa_constant_value(self):
        shape = (2, 8, 32, 16)

        class EfficientSDPA(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("value", torch.randn(shape, dtype=torch.float16))

            def forward(self, query, key):
                return torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query, key, self.value, None, False
                )[0]

        inputs = [torch.randn(shape, dtype=torch.float16) for _ in range(2)]
        self.run_test(EfficientSDPA(), inputs, rtol=1e-2, atol=1e-2, enable_passes=True)


class TestOddKeyLengthPadding(DispatchTestCase):
    """A masked attention with an odd key length gets one blocked key (issue 5009)."""

    @parameterized.expand(
        [
            (f"{op}_{mask}_{kv}", op, mask, kv)
            for op in ("sdpa", "efficient", "efficient_causal")
            for mask in ("bool", "float")
            for kv in (37, 38)
            if not (op != "sdpa" and mask == "bool")
        ]
    )
    def test_matches_pytorch(self, _, op, mask_kind, kv_len):
        # A multiple of 8, which PyTorch's memory-efficient kernel needs for the bias strides.
        q_len = 8
        is_causal = op == "efficient_causal"

        class Attention(nn.Module):
            def forward(self, query, key, value, mask):
                if op == "sdpa":
                    return torch.ops.aten.scaled_dot_product_attention.default(
                        query, key, value, mask
                    )
                # PyTorch's kernel also needs bias rows that start at multiples of 8 elements.
                aligned = nn.functional.pad(mask, (0, -kv_len % 8))[..., :kv_len]
                return torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query, key, value, aligned, False, 0.0, is_causal
                )[0]

        query = torch.randn(1, 4, q_len, 16, dtype=torch.float16)
        key = torch.randn(1, 4, kv_len, 16, dtype=torch.float16)
        value = torch.randn(1, 4, kv_len, 16, dtype=torch.float16)
        keep = torch.rand(1, 1, q_len, kv_len) < 0.5
        keep[..., 0] = True  # no query has every key blocked
        if mask_kind == "bool":
            mask = keep
        else:
            mask = torch.where(keep, 0.0, float("-inf")).to(torch.float16)
            if op != "sdpa":
                mask = mask.expand(1, 4, q_len, kv_len).contiguous()
        self.run_test(
            Attention(),
            [query, key, value, mask],
            rtol=1e-2,
            atol=1e-2,
            enable_passes=True,
        )

    @parameterized.expand(
        [
            ("odd", 6, 37, 37, 38),
            ("odd_bf16", 6, 37, 37, 38, trt.bfloat16),
            ("even", 6, 38, 38, None),
            ("single_query", 1, 37, 37, None),
            ("mask_broadcast_over_keys", 6, 37, 1, None),
            ("dynamic_keys", 6, -1, -1, None),
            ("no_mask", 6, 37, None, None),
            ("float32", 6, 37, 37, None, trt.float32),
        ]
    )
    def test_key_length_seen_by_attention(
        self, _, q_len, kv_len, mask_len, padded_len, dtype=trt.float16
    ):
        for attention in (
            impl.attention.scaled_dot_product_attention,
            impl.attention.scaled_dot_product_efficient_attention,
        ):
            network = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            query = network.add_input("q", dtype, (1, 4, q_len, 16))
            key = network.add_input("k", dtype, (1, 4, kv_len, 16))
            value = network.add_input("v", dtype, (1, 4, kv_len, 16))
            mask = (
                None
                if mask_len is None
                else network.add_input("mask", trt.bool, (1, 1, q_len, mask_len))
            )
            attention(
                ConversionContext(network),
                torch.ops.aten.scaled_dot_product_attention.default,
                SourceIR.ATEN,
                "attention",
                query,
                key,
                value,
                mask,
            )
            # The attention's query, key, value and mask are the inputs of its input layer.
            layer = next(
                network.get_layer(i)
                for i in range(network.num_layers)
                if network.get_layer(i).type == trt.LayerType.ATTENTION_INPUT
            )
            expected = kv_len if padded_len is None else padded_len
            with self.subTest(attention=attention.__name__):
                self.assertEqual(layer.get_input(1).shape[-2], expected)
                self.assertEqual(layer.get_input(2).shape[-2], expected)
                if mask is not None:
                    self.assertEqual(
                        layer.get_input(3).shape[-1],
                        mask_len if padded_len is None else expected,
                    )


if __name__ == "__main__":
    run_tests()
