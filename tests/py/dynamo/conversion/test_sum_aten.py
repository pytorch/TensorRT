# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest.mock import patch

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import Input
from torch_tensorrt.dynamo.conversion import converter_utils
from torch_tensorrt.dynamo.conversion.aten_ops_converters import sum_prod_validator
from torch_tensorrt.dynamo.conversion.converter_utils import reads_int8_or_int16_sum

from .harness import DispatchTestCase


class TestSumConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((1, 2),),
            ((3, 2, 4),),
            ((2, 3, 4, 5),),
            ((6, 7, 5, 4, 5),),
        ]
    )
    def test_sum_dim_int_default(self, input_shape):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.default(x)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True),
            ((2, 3, 4, 5), 3, True),
            ((2, 3, 4, 5), None, False),
            ((6, 7, 5, 4, 5), 4, False),
            ((1, 5, 2, 1), -3, False),
            ((1, 5, 2, 3), -2, True),
            ((), 0, True),
        ]
    )
    def test_sum_dim_int(self, input_shape, dim, keep_dims):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randn(input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True),
            ((3, 2, 4), [1], True),
            ((2, 1, 4, 5), None, True),
            ((2, 3, 4, 5), [0, 1, 2, 3], False),
            ((6, 7, 5, 4, 5), [1, 3, 4], False),
            ((6, 7, 5, 4, 5), [-5, -4, -2], False),
        ]
    )
    def test_sum_dim_tuple(self, input_shape, dim, keep_dims):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((3, 2, 4), 1, True, torch.int32, 0, 5),
            ((2, 3, 4, 5), None, True, torch.int32, -10, 10),
            ((2, 3, 4, 5), 2, False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), 4, False, torch.int32, -5, 5),
        ]
    )
    def test_sum_dim_int_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ((1, 2, 4), [], True, torch.int32, 0, 5),
            ((3, 2, 4), [1], True, torch.int32, 0, 5),
            ((2, 1, 4, 5), [0, 3], True, torch.int32, -10, 10),
            ((2, 3, 4, 5), None, False, torch.int32, -5, 0),
            ((6, 7, 5, 4, 5), [1, 3, 4], False, torch.int32, -5, 5),
            ((6, 7, 5, 4, 5), [1, 3, 4], False, torch.bool, 0, 2),
            ((4, 7, 1, 5), None, True, torch.bool, 0, 2),
        ]
    )
    def test_sum_dim_tuple_int(self, input_shape, dim, keep_dims, dtype, low, high):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.randint(low, high, input_shape, dtype=dtype)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ("all", None, False),
            ("empty_dim", [], False),
            ("dim", [1], False),
        ]
    )
    def test_sum_int32_accumulates_in_int64(self, _, dim, keep_dims):
        # PyTorch sums integers in int64. This total is past 2**31, and its partial sums
        # are past 2**24, where float32 rounds.
        class Sum(nn.Module):
            def forward(self, x):
                if dim is None:
                    return torch.ops.aten.sum.default(x)
                return torch.ops.aten.sum.dim_IntList(x, dim, keep_dims)

        inputs = [torch.full((2, 4), 2**30 + 1, dtype=torch.int32)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    @parameterized.expand(
        [
            ("input", lambda x: torch.ops.aten.sum.default(x)),
            ("slice", lambda x: torch.ops.aten.sum.default(x[:, 1:])),
        ]
    )
    def test_sum_uint8_accumulates_in_int64(self, _, reduce):
        # Each total is past 2**31. After a slice the engine holds uint8 values as int32.
        class Sum(nn.Module):
            def forward(self, x):
                return reduce(x)

        inputs = [torch.full((2, 9_000_001), 255, dtype=torch.uint8)]
        self.run_test(Sum(), inputs, rtol=0, atol=0, use_dynamo_tracer=True)

    def test_sum_bool_accumulates_in_int64(self):
        # The count is int64 in the engine too, so its square does not wrap.
        class Sum(nn.Module):
            def forward(self, x):
                count = torch.ops.aten.sum.default(x)
                return count * count

        inputs = [torch.ones(70000, dtype=torch.bool)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    @parameterized.expand(
        [
            ("int32_wraps", torch.int32, torch.int32, 2**30 + 1, 4),
            ("float", torch.float32, torch.float16, 1000.0, 4096),
        ]
    )
    def test_sum_dtype(self, _, dtype, input_dtype, value, size):
        # The division shows that the total is in dtype before the next op reads it.
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.default(x, dtype=dtype) // 2

        inputs = [torch.full((2, size // 2), value, dtype=input_dtype)]
        self.run_test(Sum(), inputs, rtol=0, atol=0)

    @parameterized.expand(
        [
            ("bool_dtype", torch.sum, torch.int32, torch.bool, False, False),
            ("float64_from_int32", torch.sum, torch.int32, torch.float64, True, True),
            ("int8_dtype", torch.sum, torch.int32, torch.int8, False, False),
            ("int16_dtype", torch.prod, torch.int32, torch.int16, False, False),
        ]
    )
    def test_sum_validator(
        self, _, reduce, input_dtype, dtype, truncate_double, in_engine
    ):
        # The validator keeps a bool, int8 or int16 result in PyTorch. A float64 result
        # runs in TensorRT, also with truncate_double.
        class Sum(nn.Module):
            def forward(self, x):
                return reduce(x, dtype=dtype)

        model = Sum().eval().cuda()
        x = torch.full((300,), 100, dtype=input_dtype, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=[x],
            min_block_size=1,
            truncate_double=truncate_double,
        )
        self.assertEqual(
            any("_run_on_acc" in name for name, _ in compiled.named_children()),
            in_engine,
        )
        torch.testing.assert_close(compiled(x), model(x))

    @parameterized.expand(
        [
            ("int8_sum_to_float", torch.sum, torch.int8, lambda s: s.float(), True),
            (
                "int8_sum_to_float_global_partitioner",
                torch.sum,
                torch.int8,
                lambda s: s.float(),
                False,
            ),
            ("int16_sum_to_float", torch.sum, torch.int16, lambda s: s.float(), True),
            (
                "int16_prod_to_float",
                torch.prod,
                torch.int16,
                lambda s: s.float(),
                True,
            ),
            (
                "int16_sum_split",
                torch.sum,
                torch.int16,
                lambda s: s.split(1)[1].float(),
                True,
            ),
        ]
    )
    def test_int8_or_int16_result_read_by_next_op(
        self, _, reduce, dtype, consume, use_fast_partitioner
    ):
        # The ops that read the result stay in PyTorch with it, so they wrap like
        # PyTorch, and no engine takes an int8 or int16 input.
        class Reduce(nn.Module):
            def forward(self, x):
                return consume(reduce(x, -1, dtype=dtype)) * 2

        model = Reduce().eval().cuda()
        x = torch.tensor([[100] * 3, [20000] * 3], dtype=torch.int32, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=[x],
            min_block_size=1,
            use_fast_partitioner=use_fast_partitioner,
        )
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)

    def test_int8_sum_read_by_next_op_in_the_hierarchical_partitioner(self):
        # compile() does not use this partitioner, so the blocks are converted here.
        from torch_tensorrt.dynamo import partitioning
        from torch_tensorrt.dynamo._compiler import convert_module
        from torch_tensorrt.dynamo._settings import CompilationSettings
        from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
            DYNAMO_CONVERTERS,
        )
        from torch_tensorrt.dynamo.lowering import (
            get_decompositions,
            post_lowering,
            pre_export_lowering,
        )

        class Reduce(nn.Module):
            def forward(self, x):
                return torch.sum(x, -1, dtype=torch.int8).float() * 2

        x = torch.tensor([[100] * 3, [20000] * 3], dtype=torch.int32, device="cuda")
        settings = CompilationSettings()
        lowered = pre_export_lowering(torch.export.export(Reduce(), (x,)), settings)
        gm = post_lowering(
            lowered.run_decompositions(get_decompositions()).module(), settings
        )
        DYNAMO_CONVERTERS.set_compilation_settings(settings)
        partitioned, _ = partitioning.hierarchical_adjacency_partition(
            gm,
            min_block_size=1,
            backend_priority=["tensorrt"],
            backend_support_map={"tensorrt": DYNAMO_CONVERTERS.keys()},
        )
        for name, block in list(partitioned.named_children()):
            if "_run_on_acc_tensorrt" in name:
                inputs = partitioning.construct_submodule_inputs(block)
                setattr(partitioned, name, convert_module(block, inputs, name=name))
        torch.testing.assert_close(partitioned(x), Reduce()(x), rtol=0, atol=0)

    def test_int8_or_int16_guard_on_a_long_int8_chain(self):
        # The guard follows int8 values back to where they start, so a long chain of
        # int8 ops, as in a quantized model, must not hit the recursion limit. A
        # partitioner asks for every node, and the cache walks the chain once.
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        node.meta["val"] = torch.empty(4, dtype=torch.int8)
        for _ in range(3000):
            node = graph.call_function(torch.ops.aten.view.default, (node, [4]))
            node.meta["val"] = torch.empty(4, dtype=torch.int8)
        cache = {}
        with patch(
            "torch_tensorrt.dynamo.conversion.converter_utils._is_int8_or_int16",
            wraps=converter_utils._is_int8_or_int16,
        ) as checks:
            for each in graph.nodes:
                self.assertFalse(reads_int8_or_int16_sum(each, cache))
        self.assertLess(checks.call_count, 3 * len(graph.nodes))

    def test_int16_sums_returned_by_cond_read_by_next_op(self):
        # The cond returns int16 sums, so it stays in PyTorch, and so does the cast
        # that reads it: no engine takes an int16 input.
        class Cond(nn.Module):
            def forward(self, p, x):
                total = torch.cond(
                    p,
                    lambda x: x.sum(-1, dtype=torch.int16),
                    lambda x: (x * 2).sum(-1, dtype=torch.int16),
                    (x,),
                )
                return total.float()

        x = torch.full((3,), 20000, dtype=torch.int32, device="cuda")
        p = torch.tensor(True, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Cond(), (p, x)),
            arg_inputs=[p, x],
            min_block_size=1,
        )
        for flag in (True, False):
            p = torch.tensor(flag, device="cuda")
            torch.testing.assert_close(compiled(p, x), Cond()(p, x), rtol=0, atol=0)

    def test_int8_sum_guards_read_shape_propagation(self):
        # Shape propagation gives tensor_meta and no val, so the int8 sum and the op
        # that reads it stay in PyTorch there too.
        class Sum(nn.Module):
            def forward(self, x):
                total = torch.ops.aten.sum.dim_IntList(x, [-1], dtype=torch.int8)
                return torch.ops.aten.add.Tensor(total, 100)

        graph = torch.fx.symbolic_trace(Sum())
        ShapeProp(graph).propagate(torch.ones(2, 3, dtype=torch.int32))
        total, add = (n for n in graph.graph.nodes if n.op == "call_function")
        self.assertFalse(sum_prod_validator(total))
        self.assertTrue(reads_int8_or_int16_sum(add))

    def test_int8_sum_guard_reads_the_dtype_argument(self):
        # With no metadata, the dtype argument still keeps an int8 sum in PyTorch.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        total = graph.call_function(
            torch.ops.aten.sum.dim_IntList, (x, [-1]), {"dtype": torch.int8}
        )
        self.assertFalse(sum_prod_validator(total))
        # The op that reads it stays in PyTorch too.
        reader = graph.call_function(torch.ops.aten.add.Tensor, (total, 1))
        self.assertTrue(reads_int8_or_int16_sum(reader))

    @parameterized.expand(
        [
            ("argmax", lambda total: torch.ops.aten.argmax.default(total, -1)),
            ("argmin", lambda total: torch.ops.aten.argmin.default(total, -1)),
            ("topk", lambda total: torch.ops.aten.topk.default(total, 1, -1)),
        ]
    )
    def test_int32_sum_read_by_topk(self, _, read):
        # The int64 sum reaches TopK as int64. In float32, 2**25 + 1, 2**25 + 2 and
        # 2**25 are the same number.
        class Sum(nn.Module):
            def forward(self, x):
                return read(torch.ops.aten.sum.dim_IntList(x, [-1]))

        x = torch.tensor([[[2**25, 1], [2**25, 2], [2**25, 0]]], dtype=torch.int32)
        self.run_test(Sum(), [x], rtol=0, atol=0)

    @parameterized.expand(
        [
            # float16 would overflow past 65504.
            (
                "sum_float64_of_half",
                torch.sum,
                torch.float16,
                torch.float64,
                [1e3] * 70,
            ),
            # An int64 product would wrap 2**64 to 0.
            (
                "prod_float64_of_int64",
                torch.prod,
                torch.int64,
                torch.float64,
                [2**32, 2**32],
            ),
            # float32 would round 4097**3.
            (
                "prod_float64_of_int32",
                torch.prod,
                torch.int32,
                torch.float64,
                [4097] * 3,
            ),
            # float32 rounds each value first, to 2**62 + 2**39 here.
            (
                "sum_float64_of_int64",
                torch.sum,
                torch.int64,
                torch.float64,
                [2**62 + 2**38 + 1, -1],
            ),
        ]
    )
    def test_reduce_read_by_next_op_stays_in_tensorrt(
        self, _, reduce, input_dtype, dtype, values
    ):
        # No engine takes such a result as an input, so the reduction runs in a dtype the
        # engine holds and stays in the engine of the op that reads it.
        class Reduce(nn.Module):
            def forward(self, x):
                return reduce(x, -1, dtype=dtype).float() * 2

        model = Reduce().eval().cuda()
        x = torch.tensor([values, values[::-1]], dtype=input_dtype, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1
        )
        names = [name for name, _ in compiled.named_children()]
        self.assertFalse(any("_run_on_gpu" in name for name in names))
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)

    @parameterized.expand(
        [
            (
                "avg_pool_of_int64",
                torch.tensor([[[[[1, 0], [2, 0]], [[1, 1], [2, 0]]]]]),
                lambda s: torch.nn.functional.avg_pool2d(s, 2).float(),
            ),
            (
                "int32_total_past_2_31",
                torch.full((1, 3), 2**30 + 64, dtype=torch.int32),
                lambda s: s.float(),
            ),
        ]
    )
    def test_sum_float64_read_by_next_op(self, _, x, consume):
        # An integer total is a float, so the pooling averages it. 2**30 + 64 rounds to
        # 2**30 in float32 and the total is past the int32 range, so only a total
        # reduced in int64 is exact.
        class Sum(nn.Module):
            def forward(self, x):
                return consume(x.sum(-1, dtype=torch.float64))

        model = Sum().eval().cuda()
        x = x.cuda()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1
        )
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)


class TestPrimsSumConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ("int8", torch.int8, [5.0, 7.0]),
            ("bool", torch.bool, [2.0, 2.0]),
        ]
    )
    def test_sum_output_dtype(self, _, output_dtype, expected):
        # The engine casts the sum to output_dtype, so 260 wraps to 4. Eager prims.sum
        # cannot run with an output_dtype, so the expected values are fixed.
        class Sum(nn.Module):
            def forward(self, x):
                total = torch.ops.prims.sum.default(x, [1], output_dtype=output_dtype)
                return total.float() + 1

        x = torch.tensor([[100, 100, 60], [1, 2, 3]], dtype=torch.int32, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Sum(), (x,)), arg_inputs=[x], min_block_size=1
        )
        torch.testing.assert_close(
            compiled(x), torch.tensor(expected, device="cuda"), rtol=0, atol=0
        )

    def test_sum_float64_of_int32_is_exact(self):
        # As in aten.sum, an integer total to float64 is taken in int64 and rounds once,
        # so it is 16777218 and not 16777216. Eager prims.sum cannot run with an
        # output_dtype, so the expected value is fixed.
        class Sum(nn.Module):
            def forward(self, x):
                total = torch.ops.prims.sum.default(x, [1], output_dtype=torch.float64)
                return total.float()

        x = torch.tensor([[16777217, 1]], dtype=torch.int32, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Sum(), (x,)), arg_inputs=[x], min_block_size=1
        )
        torch.testing.assert_close(
            compiled(x), torch.tensor([16777218.0], device="cuda"), rtol=0, atol=0
        )

    def test_sum_int32_keeps_dtype(self):
        # prims.sum keeps the input dtype, as the exported graph says, so the total wraps
        # to 0 before the division. Eager prims.sum returns int64, so the expected value
        # is fixed.
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.prims.sum.default(x, [0]) // 2

        x = torch.full((4,), 2**30, dtype=torch.int32, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Sum(), (x,)), arg_inputs=[x], min_block_size=1
        )
        expected = torch.tensor(0, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)

    @parameterized.expand(
        [
            ((3, 2, 4), [1]),
            ((2, 1, 4, 5), [1, 2]),
            ((2, 3, 4, 5), [0, 1, 2, 3]),
            ((6, 7, 5, 4, 5), [1, 3, 4]),
        ]
    )
    def test_sum_dim_sequence(self, input_shape, dim):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.prims.sum.default(x, dim)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sum(),
            inputs,
        )

    @parameterized.expand(
        [
            ([0], (2, 3), (2, 4), (3, 5)),
            ([1], (2, 3), (2, 4), (3, 5)),
            (
                [
                    2,
                ],
                (2, 2, 4),
                (2, 3, 4),
                (3, 4, 5),
            ),
            ([0, 1], (2, 2, 4), (2, 3, 4), (3, 4, 5)),
        ]
    )
    def test_sum_dynamic_shape(self, dim, min_shape, opt_shape, max_shape):
        class Sum(nn.Module):
            def forward(self, x):
                return torch.ops.prims.sum.default(x, dim)

        input_specs = [
            Input(
                dtype=torch.float32,
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
            ),
        ]
        self.run_test_with_dynamic_shape(
            Sum(),
            input_specs,
        )


if __name__ == "__main__":
    run_tests()
