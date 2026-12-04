# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest.mock import patch

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input, _enums
from torch_tensorrt.dynamo.conversion import TRTInterpreter
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    gemm_capability_validator,
)
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

from .harness import DispatchTestCase, skip_if_trt_rtx_turing


class TestMatMulConverter(DispatchTestCase):
    @parameterized.expand(
        [
            (
                "1_1",
                (1,),
                (1,),
            ),
            (
                "1_1",
                (2,),
                (2,),
            ),
            (
                "1_1",
                (3,),
                (3,),
            ),
        ]
    )
    def test_matmul_dot(self, _, input_shape, other_shape):
        skip_if_trt_rtx_turing(self, "FP32 GEMM")

        class MatMul(nn.Module):
            def __init__(self):
                super().__init__()
                self.other = nn.Parameter(torch.randn(*other_shape))

            def forward(self, input):
                return torch.ops.aten.dot.default(input, self.other)

        inputs = [torch.randn(*input_shape)]

        self.run_test(
            MatMul(),
            inputs,
        )

    @parameterized.expand(
        [
            (
                "2_2",
                (2, 3),
                (3, 2),
            ),
            (
                "4_6",
                (4, 5),
                (5, 6),
            ),
            (
                "2_1",
                (2, 3),
                (3, 1),
            ),
            (
                "4_1",
                (4, 1),
                (1, 1),
            ),
            (
                "1_2",
                (1, 3),
                (3, 2),
            ),
            (
                "1_3",
                (1, 2),
                (2, 3),
            ),
            # Following cases use torch.ops.aten.bmm.default
            # ("4_3", (3,1,3,2), (2,2,3)),
            # ("3_4", (3,1,3,2), (2,2,3)),
            # ("3_4", (2, 2, 3), (3, 1, 3, 3)),
            # ("4_2", (1, 2, 2, 3), (3, 2)),
        ]
    )
    def test_matmul_mm(self, _, input_shape, other_shape):
        skip_if_trt_rtx_turing(self, "FP32 GEMM")

        class MatMul(nn.Module):
            def __init__(self):
                super().__init__()
                self.other = nn.Parameter(torch.randn(*other_shape))

            def forward(self, input):
                return torch.ops.aten.mm.default(input, self.other)

        inputs = [torch.randn(*input_shape)]

        self.run_test(
            MatMul(),
            inputs,
        )

    @parameterized.expand(
        [
            (
                "1_1",
                (1, 1),
                (1,),
            ),
            (
                "1_1",
                (1, 2),
                (2,),
            ),
            (
                "2_1",
                (2, 1),
                (1,),
            ),
            (
                "3_1",
                (3, 4),
                (4,),
            ),
        ]
    )
    def test_matmul_mv(self, _, input_shape, other_shape):
        skip_if_trt_rtx_turing(self, "FP32 GEMM")

        class MatMul(nn.Module):
            def __init__(self):
                super().__init__()
                self.other = nn.Parameter(torch.randn(*other_shape))

            def forward(self, input):
                return torch.ops.aten.mv.default(input, self.other)

        inputs = [torch.randn(*input_shape)]

        self.run_test(
            MatMul(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2_2", (2, 3), (3, 2)),
            ("2_3", (2, 3), (2, 3, 4)),
            ("4_4", (2, 2, 2, 3), (2, 1, 3, 2)),
            ("4_2", (2, 1, 2, 3), (3, 2)),
            ("2_1", (2, 3), (3,)),
            ("1_2", (3,), (3, 2)),
            ("1_1", (3,), (3,)),
        ]
    )
    def test_matmul_matmul(self, _, input_shape, other_shape):
        skip_if_trt_rtx_turing(self, "FP32 GEMM")

        class MatMul(nn.Module):
            def forward(self, input, other):
                return torch.ops.aten.matmul(input, other)

        inputs = [torch.randn(*input_shape), torch.randn(*other_shape)]

        self.run_test(
            MatMul(),
            inputs,
        )

    @parameterized.expand(
        [
            ("2_2", (2, 3), (3, 3), (4, 3), (3, 4), (3, 5), (3, 7)),
            ("3_2", (3, 2, 3), (5, 3, 3), (7, 4, 3), (3, 4), (3, 5), (3, 7)),
            ("3_2", (3, 2, 3), (5, 3, 5), (7, 4, 7), (3, 4), (5, 6), (7, 8)),
            (
                "3_4",
                (2, 4, 5),
                (3, 6, 7),
                (4, 7, 9),
                (2, 2, 5, 3),
                (4, 3, 7, 3),
                (5, 4, 9, 3),
            ),
            ("2_1", (2, 3), (3, 4), (5, 7), (3,), (4,), (7,)),
            ("1_2", (3,), (5,), (7,), (3, 2), (5, 4), (7, 6)),
            ("1_1", (3,), (5,), (7,), (3,), (5,), (7,)),
        ]
    )
    def test_matmul_matmul_dynamic_shape(self, *args):
        skip_if_trt_rtx_turing(self, "FP32 GEMM")

        class MatMul(nn.Module):
            def forward(self, input, other):
                return torch.ops.aten.matmul(input, other)

        input_specs = [
            Input(
                min_shape=args[1],
                opt_shape=args[2],
                max_shape=args[3],
            ),
            Input(
                min_shape=args[4],
                opt_shape=args[5],
                max_shape=args[6],
            ),
        ]
        self.run_test_with_dynamic_shape(
            MatMul(),
            input_specs,
        )

    @parameterized.expand(
        [
            (
                "int32_prod",
                lambda x: (lambda y: y @ y.T)(x.prod(-1)),
                (
                    torch.tensor(
                        [[[1, 2], [3, 4]], [[5, 1], [2, 3]]], dtype=torch.int32
                    ),
                ),
            ),
            (
                "int32_past_2_11",
                lambda x, y: x @ y,
                (
                    torch.arange(4096, dtype=torch.int32).view(64, 64) % 2046 + 2049,
                    torch.eye(64, dtype=torch.int32),
                ),
            ),
            (
                "int32_wraps_before_next_op",
                lambda x, y: (x @ y).float(),
                (
                    torch.full((1, 3), 2**30, dtype=torch.int32),
                    torch.ones(3, 1, dtype=torch.int32),
                ),
            ),
            (
                "int64_past_2_24",
                torch.mm,
                (torch.tensor([[2**33, 3], [5, -7]]), torch.tensor([[1, 2], [3, 4]])),
            ),
            (
                "int32_bmm",
                torch.bmm,
                (
                    torch.arange(12, dtype=torch.int32).view(2, 2, 3) * 1001 + 4097,
                    torch.arange(12, dtype=torch.int32).view(2, 3, 2) + 4092,
                ),
            ),
            (
                "int32_mv",
                torch.mv,
                (
                    torch.tensor([[4097, 4097, 1], [3, 5, 7]], dtype=torch.int32),
                    torch.tensor([4097, 1, 3], dtype=torch.int32),
                ),
            ),
            (
                "int32_vector_times_matrix",
                lambda x, y: x @ y,
                (
                    torch.tensor([3, 2049, -5], dtype=torch.int32),
                    torch.arange(6, dtype=torch.int32).view(3, 2) * 4097,
                ),
            ),
            (
                "int32_linear",
                torch.nn.functional.linear,
                (
                    torch.tensor([[16777217, 3], [5, -7]], dtype=torch.int32),
                    torch.tensor([[1, 2], [4097, 1], [3, -1]], dtype=torch.int32),
                ),
            ),
            (
                "int64_dot",
                torch.dot,
                (torch.tensor([2**31, 3, 5]), torch.tensor([2, -1, 4097])),
            ),
            (
                "argmax_times_int64_sum",
                lambda s, v: s.argmax(1) @ v.sum(1),
                (
                    torch.tensor([[5.0, 1.0], [0.0, 9.0]]),
                    torch.tensor([[0] * 4, [2**30] * 4], dtype=torch.int32),
                ),
            ),
            (
                "argmax_times_argmax",
                lambda x: (lambda y: (y @ y) * 300)(x.argmax(-1)),
                (torch.eye(2, 2001).flip(-1),),
            ),
            (
                "addmm_fractional_coefficients",
                lambda b, x, y: torch.addmm(b, x, y, beta=2.5, alpha=-1.5),
                (
                    torch.tensor([[2]], dtype=torch.int32),
                    torch.tensor([[3]], dtype=torch.int32),
                    torch.tensor([[5]], dtype=torch.int32),
                ),
            ),
            (
                "argmax_times_int64_constant",
                lambda x: x.argmax(-1).view(1, -1) @ torch.tensor([[2**33 + 1], [3]]),
                (torch.tensor([[0.0, 9.0], [5.0, 1.0]]),),
            ),
            (
                "rank_7",
                torch.matmul,
                (
                    torch.full([1] * 5 + [2, 2], 16777217),
                    torch.ones([1] * 5 + [2, 2], dtype=torch.int64),
                ),
            ),
        ]
    )
    def test_matmul_integer(self, _, matmul, inputs):
        # CUDA has no integer matmul, so the graph is exported and checked on the CPU.
        # TF32 rounds values past 2**11 and float32 rounds past 2**24, an int32 result
        # wraps, and an argmax is int64 although the engine holds it in int32, so it
        # must not cut an int64 constant to int32.
        class MatMul(nn.Module):
            def forward(self, *args):
                return matmul(*args)

        model = MatMul().eval()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs),
            arg_inputs=[x.cuda() for x in inputs],
            min_block_size=1,
            require_full_compilation=True,
        )
        torch.testing.assert_close(
            compiled(*[x.cuda() for x in inputs]).cpu(), model(*inputs), rtol=0, atol=0
        )

    def test_matmul_integer_dynamic_batch(self):
        # The int64 products broadcast the batch dims, which can be dynamic.
        class BatchMatMul(nn.Module):
            def forward(self, x, y):
                return torch.bmm(x, y)

        x = torch.full((3, 2, 2), 2**24 + 1, dtype=torch.int32)
        y = torch.ones((3, 2, 2), dtype=torch.int32)
        batch = torch.export.Dim("batch", min=2, max=4)
        spec = torch_tensorrt.Input(
            min_shape=(2, 2, 2),
            opt_shape=(3, 2, 2),
            max_shape=(4, 2, 2),
            dtype=torch.int32,
        )
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(
                BatchMatMul(), (x, y), dynamic_shapes=({0: batch}, {0: batch})
            ),
            arg_inputs=[spec, spec],
            min_block_size=1,
            require_full_compilation=True,
        )
        for size in (2, 4):
            xs, ys = x[:1].repeat(size, 1, 1), y[:1].repeat(size, 1, 1)
            torch.testing.assert_close(
                compiled(xs.cuda(), ys.cuda()).cpu(),
                BatchMatMul()(xs, ys),
                rtol=0,
                atol=0,
            )

    @parameterized.expand(
        [
            ("rank_8", torch.matmul, ([1] * 8, [1] * 8), 2**40),
            ("too_many_products", torch.matmul, ([2, 2], [2, 2]), 7),
            # K comes from the first matrix, not from the bias.
            ("addmm", torch.addmm, ([1], [1, 4], [4, 1]), 3),
        ]
    )
    def test_matmul_integer_runs_in_pytorch(self, _, matmul, shapes, limit):
        # The int64 products would take a 9th dim, past the TensorRT limit of 8, or more
        # elements than TensorRT builds. A float32 multiply is no way out, since it gives
        # 16777216 for 16777217 x 1.
        class MatMul(nn.Module):
            def forward(self, *args):
                return matmul(*args)

        inputs = (torch.full(shapes[0], 16777217),) + tuple(
            torch.ones(shape, dtype=torch.int64) for shape in shapes[1:]
        )
        with patch(
            "torch_tensorrt.dynamo.conversion.aten_ops_converters._MAX_INTEGER_GEMM_PRODUCTS",
            limit,
        ):
            compiled = torch_tensorrt.dynamo.compile(
                torch.export.export(MatMul(), inputs),
                arg_inputs=[x.cuda() for x in inputs],
                min_block_size=1,
            )
        names = [name for name, _ in compiled.named_children()]
        self.assertFalse(any("_run_on_acc" in name for name in names))

    @parameterized.expand(
        [
            ("int8", torch.int8, 4, 2**40, False),
            ("dynamic_past_limit", torch.int32, 4, 15, False),
            ("dynamic_within_limit", torch.int32, 4, 16, True),
            ("dynamic_unbounded", torch.int32, None, 2**40, True),
        ]
    )
    def test_matmul_integer_validator(self, _, dtype, max_rows, limit, accepted):
        # PyTorch wraps an int8 result, so 100 x 2 gives -56, where the exact int64
        # products give 200. The products limit holds up to the upper bound of each
        # dynamic size. TensorRT checks a size with no upper bound when it builds.
        class MatMul(nn.Module):
            def forward(self, x, y):
                return torch.mm(x, y)

        inputs = (torch.ones(3, 2, dtype=dtype), torch.ones(2, 2, dtype=dtype))
        rows = (
            torch.export.Dim("rows", min=2, max=max_rows)
            if max_rows
            else torch.export.Dim("rows", min=2)
        )
        exported = torch.export.export(
            MatMul(), inputs, dynamic_shapes=({0: rows}, None)
        )
        node = next(
            node
            for node in exported.graph.nodes
            if node.target is torch.ops.aten.mm.default
        )
        with patch(
            "torch_tensorrt.dynamo.conversion.aten_ops_converters._MAX_INTEGER_GEMM_PRODUCTS",
            limit,
        ):
            self.assertEqual(gemm_capability_validator(node), accepted)

    def test_matmul_integer_validator_reads_tensor_meta(self):
        # Shape propagation gives tensor_meta and no val, and an int8 GEMM still has to
        # be left to PyTorch.
        class MatMul(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.mm.default(x, y)

        graph = torch.fx.symbolic_trace(MatMul())
        ShapeProp(graph).propagate(
            torch.ones(3, 2, dtype=torch.int8), torch.ones(2, 2, dtype=torch.int8)
        )
        node = next(
            node
            for node in graph.graph.nodes
            if node.target is torch.ops.aten.mm.default
        )
        meta = dict(node.meta)
        with self.assertLogs(
            "torch_tensorrt.dynamo.conversion.aten_ops_converters", "WARNING"
        ) as logs:
            self.assertFalse(gemm_capability_validator(node))
            # Validators run on every registry lookup of a node, and warn once.
            self.assertFalse(gemm_capability_validator(node))
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(node.meta, meta)

    def test_matmul_integer_validator_needs_the_output_shape(self):
        # Without the output's metadata the number of products is unknown, so the
        # integer GEMM is left to PyTorch instead of skipping the limit.
        class MatMul(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.mm.default(x, y)

        graph = torch.fx.symbolic_trace(MatMul())
        ShapeProp(graph).propagate(
            torch.ones(3, 2, dtype=torch.int32), torch.ones(2, 2, dtype=torch.int32)
        )
        node = next(
            node
            for node in graph.graph.nodes
            if node.target is torch.ops.aten.mm.default
        )
        self.assertTrue(gemm_capability_validator(node))
        del node.meta["tensor_meta"]
        self.assertFalse(gemm_capability_validator(node))

    def test_matmul_integer_from_shape_propagation(self):
        # Shape propagation gives tensor_meta and no val. The dot of the argmax indices
        # is int64 there too, so the total times 300 does not wrap to int32. CUDA has no
        # integer matmul, so shapes propagate and the reference runs on the CPU.
        class MatMul(nn.Module):
            def forward(self, x):
                indices = torch.ops.aten.argmax.default(x, -1)
                total = torch.ops.aten.dot.default(indices, indices)
                return torch.ops.aten.mul.Tensor(total, 300)

        x = torch.eye(2, 2001).flip(-1)
        graph = torch.fx.symbolic_trace(MatMul())
        ShapeProp(graph).propagate(x)
        result = TRTInterpreter(
            graph, [Input.from_tensor(x)], [_enums.dtype.int64]
        ).run()
        engine = TorchTensorRTModule(
            serialized_engine=bytes(result.engine.serialize()),
            input_binding_names=list(result.input_names),
            output_binding_names=list(result.output_names),
        )
        torch.testing.assert_close(engine(x.cuda()).cpu(), MatMul()(x), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("addmm", lambda i, b: torch.ops.aten.addmm.default(i, i, i, beta=b)),
            ("linear", lambda i, b: torch.ops.aten.linear.default(i, i)),
        ]
    )
    def test_matmul_integer_of_argmax_keeps_int64(self, _, matmul):
        # The engine holds the int64 argmax in int32, and the products of 50000 are
        # past 2**31. CUDA has no integer matmul, so the reference runs on the CPU.
        class MatMul(nn.Module):
            def forward(self, x):
                indices = torch.ops.aten.argmax.default(x, -1, True)
                return matmul(indices.reshape(1, 1), 1)

        x = torch.eye(1, 50001).flip(-1)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(MatMul(), (x,)),
            arg_inputs=[x.cuda()],
            min_block_size=1,
        )
        torch.testing.assert_close(
            compiled(x.cuda()).cpu(), MatMul()(x), rtol=0, atol=0
        )

    def test_matmul_integer_products_take_no_memory(self):
        # The int64 products of this bmm would take 128 GiB. The engine needs little
        # memory only because TensorRT fuses the multiply into the sum.
        class BatchMatMul(nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.bmm.default(x, y)

        x = torch.ones(16, 1024, 1024, dtype=torch.int32)
        graph = torch.fx.symbolic_trace(BatchMatMul())
        ShapeProp(graph, fake_mode=FakeTensorMode()).propagate(x, x)
        result = TRTInterpreter(
            graph, [Input.from_tensor(x)] * 2, [_enums.dtype.int32]
        ).run()
        self.assertLess(result.engine.device_memory_size_v2, 2**30)


if __name__ == "__main__":
    run_tests()
