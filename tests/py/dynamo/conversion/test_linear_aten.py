# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import tensorrt as trt
import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import TRTInterpreter

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestLinearConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (10, 10),
            (10, 100),
            (100, 10),
            (100, 100),
        ]
    )
    def test_linear_converter(self, in_features, out_features):
        skip_if_trt_rtx_turing(self, "nn.Linear (an FP32 GEMM)")

        class LinearModel(nn.Module):
            def __init__(self, in_features, out_features):
                super(LinearModel, self).__init__()
                self.linear = nn.Linear(in_features, out_features)

            def forward(self, x):
                return self.linear(x)

        model = LinearModel(in_features, out_features).eval().cuda()
        inputs = [torch.randn(int(torch.randint(1, 20, (1,))), in_features).cuda()]
        self.run_test(model, inputs, use_dynamo_tracer=True, enable_passes=True)

    def test_linear_with_dynamic_shape(self):
        skip_if_trt_rtx_turing(self, "aten.linear (an FP32 GEMM)")

        class LinearModel(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.linear.default(x, weight, bias)

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=(1, 10),
                opt_shape=(10, 10),
                max_shape=(100, 10),
            ),
            Input(dtype=torch.float32, shape=(20, 10)),
            Input(dtype=torch.float32, shape=(20,)),
        ]

        self.run_test_with_dynamic_shape(
            LinearModel(), input_specs, use_dynamo_tracer=True, enable_passes=True
        )

    def test_linear_with_rank_3_input_and_bias(self):
        skip_if_trt_rtx_turing(self, "aten.linear (an FP32 GEMM)")

        class LinearModel(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.linear.default(x, weight, bias)

        inputs = [
            torch.randn(2, 3, 4).cuda(),
            torch.randn(5, 4).cuda(),
            torch.randn(5).cuda(),
        ]

        self.run_test(LinearModel(), inputs, use_dynamo_tracer=True, enable_passes=True)

    def test_deduplicate_weights(self):
        skip_if_trt_rtx_turing(self, "nn.Linear (an FP32 GEMM)")

        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Linear(4, 6)
                self.single = nn.Linear(4, 5)

            def forward(self, a, b, c):
                return self.shared(a) + self.shared(b) * self.shared(c), self.single(a)

        inputs = [torch.randn(3, 4).cuda()] + [
            torch.randn(2, 3, 4).cuda() for _ in range(2)
        ]
        graph = self.generate_graph(
            LinearModel().eval().cuda(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )

        def network(deduplicate_weights, immutable_weights=True):
            interpreter = TRTInterpreter(
                graph,
                [Input.from_tensor(i) for i in inputs],
                compilation_settings=CompilationSettings(
                    deduplicate_weights=deduplicate_weights,
                    immutable_weights=immutable_weights,
                ),
            )
            interpreter.run()
            net = interpreter.ctx.net
            layers = [net.get_layer(i) for i in range(net.num_layers)]
            producers = {layer.get_output(0).name: layer for layer in layers}
            constants = [
                layer.get_output(0)
                for layer in layers
                if layer.type == trt.LayerType.CONSTANT
            ]
            copies = [
                layer
                for layer in layers
                if layer.type == trt.LayerType.SHUFFLE
                and len(layer.get_input(0).shape) == 2
                and len(layer.get_output(0).shape) == 2
            ]
            matmuls = [
                layer for layer in layers if layer.type == trt.LayerType.MATRIX_MULTIPLY
            ]
            return constants, copies, matmuls, producers

        constants, copies, matmuls, _ = network(False)
        self.assertEqual([tuple(t.shape) for t in constants].count((6, 4)), 3)
        self.assertEqual(copies, [])
        self.assertEqual(
            sorted(tuple(m.get_input(1).shape) for m in matmuls),
            [(1, 6, 4)] * 2 + [(5, 4), (6, 4)],
        )

        constants, copies, matmuls, producers = network(True)
        (weight,) = [t for t in constants if tuple(t.shape) == (6, 4)]
        (copy,) = copies
        self.assertEqual(copy.get_input(0).name, weight.name)
        self.assertEqual(tuple(copy.get_output(0).shape), (4, 6))
        # Each reader, the 2-D one included, reads its own reshape of the shared copy.
        reshaped = [
            m.get_input(1) for m in matmuls if tuple(m.get_input(1).shape) == (1, 4, 6)
        ]
        self.assertEqual(len({t.name for t in reshaped}), 3)
        for t in reshaped:
            self.assertEqual(
                producers[t.name].get_input(0).name, copy.get_output(0).name
            )

        # A refittable build keeps one shared copy at the rank of the 3-D readers.
        _, _, matmuls, _ = network(True, immutable_weights=False)
        shared = [
            m.get_input(1) for m in matmuls if tuple(m.get_input(1).shape) == (1, 4, 6)
        ]
        self.assertEqual(len(shared), 2)
        self.assertEqual(len({t.name for t in shared}), 1)

        self.run_test(
            LinearModel(),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
            deduplicate_weights=True,
        )

    def test_deduplicate_weights_with_1d_input_and_weight(self):
        skip_if_trt_rtx_turing(self, "nn.Linear (an FP32 GEMM)")

        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.vector = nn.Parameter(torch.randn(4))
                self.matrix = nn.Linear(4, 6, bias=False)

            def forward(self, a, b):
                return (
                    nn.functional.linear(a, self.vector),
                    nn.functional.linear(b, self.vector),
                    self.matrix(a[0]),
                    self.matrix(b),
                )

        self.run_test(
            LinearModel(),
            [torch.randn(3, 4).cuda(), torch.randn(5, 4).cuda()],
            use_dynamo_tracer=True,
            enable_passes=True,
            deduplicate_weights=True,
        )

    @parameterized.expand([(True,), (False,)])
    def test_deduplicate_weights_with_empty_input(self, immutable_weights):
        skip_if_trt_rtx_turing(self, "nn.Linear (an FP32 GEMM)")

        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 6)
                self.empty = nn.Linear(4, 0)

            def forward(self, a, b):
                return self.linear(a), self.linear(b), self.empty(b), self.empty(b[0])

        self.run_test(
            LinearModel(),
            [torch.randn(0, 4).cuda(), torch.randn(2, 3, 4).cuda()],
            use_dynamo_tracer=True,
            enable_passes=True,
            immutable_weights=immutable_weights,
            deduplicate_weights=True,
        )

    def test_deduplicate_weights_with_dynamic_shape(self):
        skip_if_trt_rtx_turing(self, "nn.Linear (an FP32 GEMM)")

        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 6)
                self.empty = nn.Linear(4, 0)

            def forward(self, a, b):
                return self.linear(a), self.linear(b), self.empty(a), self.empty(b)

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=(1, 4),
                opt_shape=(3, 4),
                max_shape=(8, 4),
            ),
            Input(
                dtype=torch.float32,
                min_shape=(2, 1, 4),
                opt_shape=(2, 3, 4),
                max_shape=(2, 8, 4),
            ),
        ]
        self.run_test_with_dynamic_shape(
            LinearModel(),
            input_specs,
            use_dynamo_tracer=True,
            enable_passes=True,
            deduplicate_weights=True,
        )

    @parameterized.expand(
        [
            ("immutable", True, False),
            ("refit_identical", False, True),
        ]
    )
    def test_deduplicate_weights_with_attention_run_twice(
        self, _, immutable_weights, refit_identical_engine_weights
    ):
        skip_if_trt_rtx_turing(self, "bfloat16 attention")

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q, self.k, self.v, self.o = (nn.Linear(64, 64) for _ in range(4))

            def forward(self, x):
                def heads(t):
                    return t.reshape(-1, 4, 16).transpose(0, 1).unsqueeze(0)

                a = nn.functional.scaled_dot_product_attention(
                    heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
                )
                return self.o(a[0].transpose(0, 1).reshape(x.shape))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = Attention()

            def forward(self, x):
                return self.attention(x), self.attention(x)

        torch.manual_seed(0)
        model = Model().eval().to(torch.bfloat16).cuda()
        x = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            trt_model = torch_tensorrt.dynamo.compile(
                torch.export.export(model, (x,)),
                arg_inputs=(x,),
                min_block_size=1,
                deduplicate_weights=True,
                immutable_weights=immutable_weights,
                refit_identical_engine_weights=refit_identical_engine_weights,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            torch.testing.assert_close(trt_model(x), model(x), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    run_tests()
