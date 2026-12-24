# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import TRTInterpreter, aten_ops_converters

from .harness import DispatchTestCase, skip_if_trt_rtx_turing

# Import torch_tensorrt first to define the TensorRT-RTX alias.
import tensorrt as trt  # isort: skip


class AddmmActivation(nn.Module):
    def __init__(self, use_gelu, beta=1, alpha=1):
        super().__init__()
        self.use_gelu, self.beta, self.alpha = use_gelu, beta, alpha

    # Named bias, not input: export names an input argument input_1, and then
    # torch_tensorrt.compile gives the Input specs to the wrong arguments.
    def forward(self, bias, mat1, mat2):
        return torch.ops.aten._addmm_activation.default(
            bias, mat1, mat2, beta=self.beta, alpha=self.alpha, use_gelu=self.use_gelu
        )


class TestAddmmConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((2, 2), (2, 3), (3, 2)),
            ((4, 6), (4, 5), (5, 6)),
            ((2, 1), (2, 3), (3, 1)),
            ((4, 1), (4, 1), (1, 1)),
            ((1, 2), (1, 3), (3, 2)),
        ]
    )
    def test_addmm(self, input_shape, mat1_shape, mat2_shape):
        skip_if_trt_rtx_turing(self, "aten.addmm (an FP32 GEMM)")

        class Addmm(nn.Module):
            def forward(self, input, mat1, mat2):
                return torch.ops.aten.addmm.default(input, mat1, mat2)

        inputs = [
            torch.randn(input_shape),
            torch.randn(mat1_shape),
            torch.randn(mat2_shape),
        ]

        self.run_test(
            Addmm(),
            inputs,
        )

    @parameterized.expand(
        [
            ((2, 2), (2, 3), (3, 2), 1.0, 1.0),
            ((4, 6), (4, 5), (5, 6), 1.2, 0.8),
            ((2, 1), (2, 3), (3, 1), 3, 2),
            ((4, 1), (4, 1), (1, 1), 1, 1),
            ((1, 2), (1, 3), (3, 2), 2, 1.0),
            ((1, 2), (1, 3), (3, 2), 1, 2.0),
            ((2, 2), (2, 3), (3, 2), 0, 1.0),
        ]
    )
    def test_addmm_scale(self, input_shape, mat1_shape, mat2_shape, beta, alpha):
        skip_if_trt_rtx_turing(self, "aten.addmm (an FP32 GEMM)")

        class Addmm(nn.Module):
            def forward(self, input, mat1, mat2):
                return torch.ops.aten.addmm.default(
                    input, mat1, mat2, beta=beta, alpha=alpha
                )

        inputs = [
            torch.randn(input_shape),
            torch.randn(mat1_shape),
            torch.randn(mat2_shape),
        ]
        if beta == 0:
            # PyTorch ignores the input then, even inf and NaN.
            inputs[0][:2] = torch.tensor([float("inf"), float("nan")])

        self.run_test(
            Addmm(),
            inputs,
        )

    @parameterized.expand(
        [
            (True, 1, 1),
            (False, 1, 1),
            (True, 0.5, 2.5),
            (False, 0.5, 2.5),
            (True, 0, 1),
            (False, 0, 1),
        ]
    )
    def test_addmm_activation(self, use_gelu, beta, alpha):
        skip_if_trt_rtx_turing(self, "aten._addmm_activation (an FP32 GEMM)")

        inputs = [
            torch.randn(16),
            torch.randn(8, 32),
            torch.randn(32, 16),
        ]
        if beta == 0:
            # PyTorch ignores the bias then, even inf and NaN.
            inputs[0][:2] = torch.tensor([float("inf"), float("nan")])

        # On TensorRT this bound pins the tanh GELU, since exact GELU differs from it by
        # up to 5e-4. TensorRT-RTX ignores disable_tf32, so its bound cannot tell them apart.
        self.run_test(
            AddmmActivation(use_gelu, beta, alpha),
            inputs,
            rtol=0,
            atol=1e-1 if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx else 5e-5,
            disable_tf32=True,
        )

    @parameterized.expand(
        [
            (dtype, use_gelu)
            for dtype in (torch.float16, torch.bfloat16)
            for use_gelu in (True, False)
        ]
    )
    def test_addmm_activation_16_bit(self, dtype, use_gelu):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        inputs = [
            torch.randn(16, dtype=dtype),
            torch.randn(8, 32, dtype=dtype),
            torch.randn(32, 16, dtype=dtype),
        ]

        # The engine rounds the product to 16 bits before the bias and the activation.
        self.run_test(AddmmActivation(use_gelu), inputs, rtol=2e-2, atol=2e-2)

    @parameterized.expand([(False,), (True,)])
    def test_addmm_activation_bfloat16_gelu_with_use_fp32_pointwise(self, parameters):
        skip_if_trt_rtx_turing(self, "bfloat16")

        # Each sum is a product between -2.5 and -1.5, plus a bias of -1. In a bfloat16
        # engine the GELU returns 0 from about -3 down.
        bias = torch.full((16,), -1.0)
        mat1 = torch.zeros(8, 32)
        mat1[:, 0] = 1
        mat2 = torch.zeros(32, 16)
        mat2[0] = torch.arange(-40, -24) / 16
        model = AddmmActivation(use_gelu=True)
        inputs = [x.bfloat16().cuda() for x in (bias, mat1, mat2)]

        class Linear(AddmmActivation):
            def __init__(self, bias, weight):
                super().__init__(use_gelu=True)
                self.bias, self.weight = nn.Parameter(bias), nn.Parameter(weight)

            def forward(self, x):
                return super().forward(self.bias, x, self.weight)

        if parameters:
            model, inputs = Linear(inputs[0], inputs[2]), inputs[1:2]
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, tuple(inputs)),
            arg_inputs=inputs,
            use_fp32_pointwise=True,
            require_full_compilation=True,
        )
        torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=2e-2, atol=0)

    @parameterized.expand(
        [
            (torch.bfloat16, False, 0),
            (torch.bfloat16, True, 2),
            (torch.float16, True, 0),
        ]
    )
    def test_addmm_activation_gelu_casts(self, dtype, use_fp32_pointwise, casts):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        inputs = [torch.randn(s, dtype=dtype) for s in ((16,), (8, 32), (32, 16))]
        graph = self.generate_graph(
            AddmmActivation(use_gelu=True),
            inputs,
            use_dynamo_tracer=True,
            enable_passes=True,
        )
        interpreter = TRTInterpreter(
            graph,
            [Input.from_tensor(x) for x in inputs],
            compilation_settings=CompilationSettings(
                use_fp32_pointwise=use_fp32_pointwise
            ),
        )
        interpreter.run()
        net = interpreter.ctx.net
        layers = [net.get_layer(i).type for i in range(net.num_layers)]
        self.assertEqual(layers.count(trt.LayerType.CAST), casts)

    @parameterized.expand([(True,), (False,)])
    def test_addmm_activation_parameters(self, use_gelu):
        skip_if_trt_rtx_turing(self, "aten._addmm_activation (an FP32 GEMM)")

        # In an MLP block the weight and bias are parameters, so they reach the
        # converter as constants.
        class Linear(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(32, 16))
                self.bias = nn.Parameter(torch.randn(16))

            def forward(self, x):
                return torch.ops.aten._addmm_activation.default(
                    self.bias, x, self.weight, use_gelu=use_gelu
                )

        self.run_test(
            Linear(),
            [torch.randn(8, 32)],
            rtol=0,
            atol=1e-1 if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx else 5e-5,
            disable_tf32=True,
        )

    def test_addmm_activation_dynamic_rows(self):
        skip_if_trt_rtx_turing(self, "aten._addmm_activation (an FP32 GEMM)")

        model = AddmmActivation(use_gelu=True)
        compiled = torch_tensorrt.compile(
            model,
            ir="dynamo",
            inputs=[
                Input(shape=(16,)),
                Input(min_shape=(1, 32), opt_shape=(8, 32), max_shape=(64, 32)),
                Input(shape=(32, 16)),
            ],
            min_block_size=1,
        )
        self.assertEqual(
            sum("_run_on_acc" in name for name, _ in compiled.named_children()), 1
        )
        # The harness runs one shape, so run the one engine at several row counts.
        bias, mat2 = torch.randn(16).cuda(), torch.randn(32, 16).cuda()
        for rows in (1, 8, 64):
            mat1 = torch.randn(rows, 32).cuda()
            torch.testing.assert_close(
                compiled(bias, mat1, mat2),
                model(bias, mat1, mat2),
                rtol=1e-2,
                atol=1e-2,
            )

    @parameterized.expand(
        [
            ("turing_target",),
            ("float64",),
            ("float64_truncated",),
        ]
    )
    def test_addmm_activation_partitioning(self, case):
        # The op stays in PyTorch when a Turing target declines its FP32 GEMM, or when a
        # float64 input comes without truncate_double.
        skip_if_trt_rtx_turing(self, "aten._addmm_activation (an FP32 GEMM)")

        op = torch.ops.aten._addmm_activation.default
        model = AddmmActivation(use_gelu=True)
        dtype = torch.float64 if case.startswith("float64") else torch.float32
        inputs = [
            torch.randn(16, dtype=dtype).cuda(),
            torch.randn(8, 32, dtype=dtype).cuda(),
            torch.randn(32, 16, dtype=dtype).cuda(),
        ]
        # TensorRT-RTX with a Turing target sets this check, which plain TensorRT never does.
        with mock.patch.object(
            aten_ops_converters,
            "trt_rtx_targets_turing",
            return_value=case == "turing_target",
        ):
            compiled = torch_tensorrt.dynamo.compile(
                torch.export.export(model, tuple(inputs)),
                arg_inputs=inputs,
                min_block_size=1,
                truncate_double=case == "float64_truncated",
            )

        in_engine = case == "float64_truncated"
        self.assertEqual(
            sum("_run_on_acc" in name for name, _ in compiled.named_children()),
            int(in_engine),
        )
        self.assertEqual(
            sum(node.target == op for node in compiled.graph.nodes), int(not in_engine)
        )
        # TF32 is on by default, and puts the engine about 4e-3 from eager here.
        torch.testing.assert_close(
            compiled(*inputs), model(*inputs), rtol=1e-2, atol=1e-2
        )

    @parameterized.expand(
        [
            ("rows", (16,), (0, 32), (32, 16)),
            ("columns", (0,), (8, 32), (32, 0)),
            ("inner", (16,), (8, 0), (0, 16)),
        ]
    )
    def test_addmm_activation_empty_operand(
        self, _, bias_shape, mat1_shape, mat2_shape
    ):
        op = torch.ops.aten._addmm_activation.default
        model = AddmmActivation(use_gelu=False)
        inputs = [torch.randn(s).cuda() for s in (bias_shape, mat1_shape, mat2_shape)]
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, tuple(inputs)),
            arg_inputs=inputs,
            min_block_size=1,
        )
        self.assertEqual(sum(node.target == op for node in compiled.graph.nodes), 1)
        torch.testing.assert_close(compiled(*inputs), model(*inputs))

    def test_addmm_activation_symbolic_inner_dimension(self):
        # A mask makes the inner dimension symbolic. With an empty mask it is 0, and
        # PyTorch's CUDA op returns the bias without the ReLU, so the op stays in PyTorch.
        class Masked(nn.Module):
            def forward(self, bias, x, mask):
                selected = x[mask]
                return torch.ops.aten._addmm_activation.default(
                    bias, selected.T, selected
                )

        model = Masked()
        inputs = [
            torch.full((16,), -3.0).cuda(),
            torch.ones(32, 16).cuda(),
            torch.ones(32, dtype=torch.bool).cuda(),
        ]
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, tuple(inputs)),
            arg_inputs=inputs,
            min_block_size=1,
        )
        for present in (True, False):
            inputs[2].fill_(present)
            torch.testing.assert_close(compiled(*inputs), model(*inputs))


if __name__ == "__main__":
    run_tests()
