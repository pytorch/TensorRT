# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._settings import CompilationSettings, settings_are_compatible
from torch_tensorrt.dynamo.lowering import get_decompositions
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions import (
    _core,
    register_constant_fold_exclusion_rule,
    unregister_constant_fold_exclusion_rule,
)
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions._core import (
    LARGE_BROADCAST_META_KEY,
)
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions.broadcast import logger
from torch_tensorrt.dynamo.lowering.passes.constant_folding import (
    _repeated_source,
    constant_fold,
)
from torch_tensorrt.dynamo.lowering.passes.mark_constant_fold_exclusions import (
    mark_constant_fold_exclusions,
)
from torch_tensorrt.dynamo.lowering.passes.remove_assert_nodes import (
    apply_remove_assert_nodes,
)
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule


@torch.library.custom_op("large_broadcast_test::quantize", mutates_args=())
def _quantize(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_quantize.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("large_broadcast_test::dequantize", mutates_args=())
def _dequantize(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.float() * scale


@_dequantize.register_fake
def _(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


class AttentionBias(torch.nn.Module):
    def __init__(self, batch, heads=4, length=256, broadcast="expand", reader="mask"):
        super().__init__()
        self.batch, self.broadcast, self.reader = batch, broadcast, reader
        self.register_buffer("ref", torch.randn(heads, length))
        self.register_buffer("freq", torch.randn(length))
        self.register_buffer("table", torch.randn(length, length))

    def forward(self, query, key, value):
        bias = torch.sin(self.ref[:, :, None] * self.freq)[None]
        if self.reader == "float64_scores_bias":
            bias = bias.double()
        if self.reader == "complex128_scores_bias":
            bias = torch.complex(bias.double(), bias.double())
        if self.broadcast == "expand":
            bias = bias.expand(self.batch, -1, -1, -1)
        else:
            bias = bias.repeat(self.batch, 1, 1, 1)
        scores = query @ key.transpose(-1, -2)
        if self.reader == "returned":
            return bias
        if self.reader == "matmul":
            return bias @ value
        if self.reader == "scores_bias_and_matmul":
            return (scores + bias) @ value + bias @ value
        if self.reader == "bmm":
            return torch.bmm(self.table[None].expand(32, -1, -1), value.flatten(0, 1))
        if self.reader == "mv":
            return torch.mv(self.table[:1].expand(2048, -1), key[0, 0, :, 0])
        if self.reader == "dot":
            pairs = torch.cat([query, key, value, query]).flatten()
            return torch.dot(self.freq[:1].expand(pairs.numel()), pairs)
        if self.reader == "addmm":
            rows = torch.sin(self.ref[:1]).expand(2048, -1)
            return torch.addmm(value[0, 0, 0], rows, key.flatten(0, 2)[:256])
        if self.reader == "addmv":
            rows = torch.sin(self.ref[:1]).expand(2048, -1)
            return torch.addmv(value.flatten()[:2048], rows, key[0, 0, :, 0])
        if self.reader == "addbmm":
            tables = self.table[None].expand(32, -1, -1)
            return torch.addbmm(value[0, 0], tables, value.flatten(0, 1))
        if self.reader == "value":
            return F.scaled_dot_product_attention(query, key, bias)
        if self.reader == "transposed_key":
            return F.scaled_dot_product_attention(scores, bias.transpose(-1, -2), value)
        if self.reader == "plus_table":
            bias = bias + self.table
        if self.reader == "plus_quantized_table":
            bias = bias + _quantize(self.table)
        if self.reader == "scores_bias":
            return (scores + bias).softmax(-1) @ value
        if self.reader == "transposed_scores_bias":
            return (scores + bias.transpose(-1, -2)).softmax(-1) @ value
        if self.reader == "unsqueezed_scores_bias":
            scores = scores[:, None] + bias.contiguous()[:, None]
            return scores[:, 0].softmax(-1) @ value
        if self.reader == "cast_scores_bias":
            return (scores.half() + bias.half()).float().softmax(-1) @ value
        if self.reader == "cast_scores_bias_and_matmul":
            scores = (scores.half() + bias.half()).float().softmax(-1) @ value
            return scores + (bias.half() @ value.half()).float()
        if self.reader == "float64_scores_bias":
            return (scores.double() + bias).float().softmax(-1) @ value
        if self.reader == "complex128_scores_bias":
            return (scores.double() + bias).real.float().softmax(-1) @ value
        if self.reader == "reshaped_scores_bias":
            batch, heads, length, _ = query.shape
            scores = scores.reshape(-1, length, length) + bias.reshape(
                -1, length, length
            )
            return scores.softmax(-1).reshape(batch, heads, length, length) @ value
        if self.reader in ("mask", "plus_table", "plus_quantized_table"):
            return F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        raise ValueError(f"unknown reader {self.reader!r}")


class RepeatedQueries(torch.nn.Module):
    # Queries repeated for 8 prompts, then an attention bias built from them by math.
    def __init__(self, case=None):
        super().__init__()
        self.case = case
        self.register_buffer("queries", torch.randn(1, 15, 32))
        self.register_buffer("keys", torch.randn(1024, 32))
        self.register_buffer("head_scale", torch.randn(8, 1, 1))
        self.register_buffer(
            "sign", torch.tensor([1.0] * 7 + [-1.0])[:, None, None, None]
        )

    def forward(self, scores):
        queries = self.queries.repeat(8, 1, 1).sigmoid()
        bias = (queries[:, None, :, None] * self.keys[None, None, None]).sum(-1)
        bias = bias * self.head_scale
        if self.case == "negative_zero":
            bias = bias * 0 * self.sign
        if self.case == "transposed_bias":
            bias = bias.transpose(-1, -2).contiguous().transpose(-1, -2)
        if self.case == "reader_without_the_copies":
            scores = scores[:1]
        if self.case == "strides_read":
            # The add takes its layout from the bias, and as_strided reads it.
            return (bias + scores.transpose(0, 1)).as_strided((2,), (15 * 1024,))
        return (scores + bias).softmax(-1)


class SlicedWeight(torch.nn.Module):
    # The weight may repeat one row, but a refit can bring one whose rows differ.
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return self.weight[:, :512] + x


def _inputs(batch=8, heads=4, length=256, device="cpu"):
    return tuple(torch.randn(batch, heads, length, 16, device=device) for _ in range(3))


class TestLargeBroadcastConstantFoldExclusion(TestCase):
    def _fold(
        self,
        model,
        inputs,
        settings=None,
        mark=False,
        decompose_attention=False,
        dynamic_shapes=None,
    ):
        settings = settings or CompilationSettings(store_repeated_constants_once=True)
        # The lowering's decompositions and assert removal run first, as in a compile.
        gm = (
            torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
            .run_decompositions(
                get_decompositions(decompose_attention=decompose_attention)
            )
            .module()
        )
        apply_remove_assert_nodes(gm)
        for node in gm.graph.nodes:
            if mark and node.target == torch.ops.aten.expand.default:
                node.meta[LARGE_BROADCAST_META_KEY] = True
        mark_constant_fold_exclusions(gm, settings)
        return constant_fold(gm, settings)

    def _constant_sizes(self, gm):
        return sorted(
            operator.attrgetter(node.target)(gm).numel()
            for node in gm.graph.nodes
            if node.op == "get_attr"
        )

    @parameterized.expand(
        [
            ("expand", "mask"),
            ("repeat", "mask"),
            ("expand", "scores_bias"),
            ("expand", "transposed_scores_bias"),
            ("expand", "unsqueezed_scores_bias"),
            # Returning the broadcast does not count as reading it.
            ("repeat", "returned"),
            # 3 copies of a 1 MiB bias save 2 MiB, just over the limit.
            ("expand", "mask", 3),
            ("expand", "float64_scores_bias"),
            ("expand", "complex128_scores_bias"),
        ]
    )
    def test_large_broadcast_of_a_constant_stays_in_the_graph(
        self, broadcast, reader, batch=8
    ):
        model = AttentionBias(batch, broadcast=broadcast, reader=reader)
        inputs = _inputs(batch=batch)
        gm = self._fold(model, inputs)
        marks = [node.meta.get(LARGE_BROADCAST_META_KEY) for node in gm.graph.nodes]
        self.assertEqual(marks.count(True), 1)
        # One copy of the 4 x 256 x 256 bias is stored, not one per batch.
        self.assertEqual(self._constant_sizes(gm), [4 * 256 * 256])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @parameterized.expand(
        [
            ("matmul",),
            ("matmul", "repeat"),
            ("scores_bias_and_matmul",),
            ("addmm", "expand", 2048 * 256),
            ("addmv", "expand", 2048 * 256),
            ("addbmm", "expand", 32 * 256 * 256),
            ("bmm", "expand", 32 * 256 * 256),
            ("mv", "expand", 2048 * 256),
            ("dot", "expand", 8 * 4 * 256 * 16 * 4),
            ("value",),
            ("transposed_key",),
            ("plus_table",),
            ("reshaped_scores_bias",),
        ]
    )
    def test_broadcast_that_would_run_slower_or_break_is_still_folded(
        self, reader, broadcast="expand", folded=8 * 4 * 256 * 256
    ):
        # A matmul or attention runs slower on a broadcast; a cast, a reshape or math on
        # constants would run on every copy at run time.
        model = AttentionBias(8, broadcast=broadcast, reader=reader)
        inputs = _inputs()
        gm = self._fold(model, inputs)
        self.assertFalse(
            any(node.meta.get(LARGE_BROADCAST_META_KEY) for node in gm.graph.nodes)
        )
        self.assertEqual(self._constant_sizes(gm), [folded])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @parameterized.expand(
        [
            # The first broadcast stores 512 KiB, which alone would fold.
            ("expand_expand", [128 * 128]),
            ("expand_repeat", [128 * 128]),
            ("slice", [128 * 160]),
            # The slice keeps 256 KiB of copies, so folding it costs less.
            ("small_slice", [8 * 16 * 128 * 4]),
        ]
    )
    def test_broadcast_is_measured_past_broadcasts_and_slices(self, chain, sizes):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.randn(1, 1, 128, 160))

            def forward(self, scores):
                table = self.table[..., :128] if "expand" in chain else self.table
                bias = table.expand(8, 1, -1, -1)
                if chain == "expand_repeat":
                    bias = bias.repeat(1, 16, 1, 1)
                else:
                    bias = bias.expand(-1, 16, -1, -1)
                if chain == "slice":
                    bias = bias[..., :128]
                if chain == "small_slice":
                    return scores[..., :4] + bias[..., :4]
                return scores + bias

        model, inputs = Model(), (torch.randn(8, 16, 128, 128),)
        gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), sizes)
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @parameterized.expand([("convolution",), ("linear",)])
    def test_broadcast_weight_is_still_folded(self, layer):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(1, 1, 8, 8))

            def forward(self, x):
                if layer == "linear":
                    row = self.weight.flatten()[None]
                    return F.linear(x.flatten(1)[:, :64], row.expand(8192, -1))
                return F.conv2d(x, self.weight.expand(8192, -1, -1, -1), groups=8192)

        model, inputs = Model(), (torch.randn(1, 8192, 8, 8),)
        gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [8192 * 8 * 8])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_broadcast_read_by_a_dequantization_is_still_folded(self):
        # A kept int8 broadcast reaches the dequantization as int32, which TensorRT
        # does not dequantize.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "weight", torch.randint(-8, 8, (1, 1024), dtype=torch.int8)
                )

            def forward(self, scale):
                return _dequantize(self.weight.repeat(2048, 1), scale)

        dequantize = torch.ops.large_broadcast_test.dequantize.default
        model, inputs = Model(), (torch.rand(2048, 1),)
        with mock.patch.object(_core, "_quantization_ops", return_value={dequantize}):
            gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [2048 * 1024])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @parameterized.expand(
        [
            ("cast_reader",),
            # The decomposition adds zeros to the mask first, so the mask folds.
            ("decomposed_attention_mask", "expand"),
            ("decomposed_attention_mask", "repeat"),
            ("bias_from_repeated_queries",),
            # The folded bias is laid out transposed, the stored slice is not.
            ("transposed_bias",),
        ]
    )
    def test_folded_constant_whose_values_repeat_is_stored_once(
        self, case, broadcast="expand"
    ):
        if case in ("bias_from_repeated_queries", "transposed_bias"):
            model = RepeatedQueries(case if case == "transposed_bias" else None)
            inputs, stored = (torch.randn(8, 8, 15, 1024),), 8 * 15 * 1024
        else:
            reader = "cast_scores_bias" if case == "cast_reader" else "mask"
            model = AttentionBias(8, broadcast=broadcast, reader=reader)
            inputs, stored = _inputs(), 4 * 256 * 256
        decompose_attention = case == "decomposed_attention_mask"
        gm = self._fold(model, inputs, decompose_attention=decompose_attention)
        # Every reader is elementwise, so one slice is stored instead of 8 copies.
        self.assertEqual(max(self._constant_sizes(gm)), stored)
        # The stride check of a later reader reads the metadata of the stored slice.
        for node in gm.graph.nodes:
            if node.op == "get_attr":
                value = operator.attrgetter(node.target)(gm)
                self.assertEqual(node.meta["val"].stride(), value.stride())
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_repeated_cast_read_by_a_matmul_keeps_every_copy(self):
        # Both casts fold to one tensor; the add reads one slice and the matmul every copy.
        model = AttentionBias(8, reader="cast_scores_bias_and_matmul")
        inputs = _inputs()
        gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [4 * 256 * 256, 8 * 4 * 256 * 256])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_conjugate_constant_is_stored_whole(self):
        # PyTorch does not view a conjugate as integers to compare its bits.
        table = torch.randn(1, 512, dtype=torch.complex64).expand(512, -1)
        table = table.contiguous()
        self.assertEqual(_repeated_source(table).shape, (1, 512))
        self.assertIsNone(_repeated_source(table.conj()))

    @parameterized.expand(
        [
            # Only the bias has the 8 prompts, so the add needs all of them.
            ("reader_without_the_copies",),
            # The last copy differs from the others only by the sign of its zeros.
            ("negative_zero",),
            # With one slice, the add would lay out its output differently.
            ("strides_read",),
        ]
    )
    def test_folded_constant_that_needs_every_copy_keeps_them(self, case):
        model, inputs = RepeatedQueries(case), (torch.randn(8, 8, 15, 1024),)
        gm = self._fold(model, inputs)
        self.assertEqual(max(self._constant_sizes(gm)), 8 * 8 * 15 * 1024)
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_folded_constant_read_with_a_dynamic_size_keeps_every_copy(self):
        # Strides are compared only for static sizes, so the copies stay.
        model, inputs = RepeatedQueries(), (torch.randn(2, 8, 8, 15, 1024),)
        dynamic_shapes = ({0: torch.export.Dim("runs", min=2, max=4)},)
        gm = self._fold(model, inputs, dynamic_shapes=dynamic_shapes)
        self.assertEqual(max(self._constant_sizes(gm)), 8 * 8 * 15 * 1024)
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @parameterized.expand([("refittable", False), ("immutable", True)])
    def test_refittable_engine_keeps_every_copy(self, _, immutable_weights):
        model = SlicedWeight(torch.randn(1, 1024).expand(1024, 1024))
        inputs = (torch.randn(1024, 512),)
        settings = CompilationSettings(
            store_repeated_constants_once=True, immutable_weights=immutable_weights
        )
        gm = self._fold(model, inputs, settings)
        self.assertEqual(
            self._constant_sizes(gm), [512 if immutable_weights else 1024 * 512]
        )
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_refittable_engine_takes_a_weight_whose_rows_differ(self):
        inputs = (torch.randn(1024, 512, device="cuda"),)
        row = torch.randn(1, 1024, device="cuda")
        program = torch.export.export(SlicedWeight(row.expand(1024, 1024)), inputs)
        trt_model = torch_tensorrt.dynamo.compile(
            program,
            inputs,
            min_block_size=1,
            immutable_weights=False,
            store_repeated_constants_once=True,
        )
        model = SlicedWeight(torch.randn(1024, 1024, device="cuda"))
        refitted = torch_tensorrt.dynamo.refit_module_weights(
            trt_model, torch.export.export(model, inputs), arg_inputs=inputs
        )
        torch.testing.assert_close(refitted(*inputs), model(*inputs))

    @parameterized.expand([("fold",), ("compile",)])
    def test_broadcast_read_as_a_pt2e_scale_is_still_folded(self, stage):
        # The PT2E quantize and dequantize converters need a constant scale.
        try:
            import torch.ao.quantization.fx._decomposed  # noqa: F401
        except ImportError:
            self.skipTest("PT2E quantize ops are not available")
        if stage == "compile" and not torch.cuda.is_available():
            self.skipTest("CUDA required")
        qd = torch.ops.quantized_decomposed

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.tensor([0.02]))
                self.register_buffer("zero_point", torch.zeros(300000).long())

            def forward(self, x):
                scale = self.scale.expand(300000)
                args = (scale, self.zero_point, 1, -128, 127, torch.int8)
                quantized = qd.quantize_per_channel(x, *args)
                return qd.dequantize_per_channel(quantized, *args)

        model, inputs = Model(), (torch.randn(2, 300000),)
        if stage == "fold":
            gm = self._fold(model, inputs)
            self.assertEqual(self._constant_sizes(gm), [300000, 300000])
            torch.testing.assert_close(gm(*inputs), model(*inputs))
            return
        model, inputs = model.cuda(), (inputs[0].cuda(),)
        trt_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs),
            inputs,
            min_block_size=1,
            require_full_compilation=True,
            store_repeated_constants_once=True,
        )
        torch.testing.assert_close(trt_model(*inputs), model(*inputs))

    def test_broadcast_read_with_a_quantized_constant_stays_in_the_graph(self):
        # The folder keeps quantization ops, so the add runs at run time anyway.
        quantize = torch.ops.large_broadcast_test.quantize.default
        with mock.patch.object(_core, "_quantization_ops", return_value={quantize}):
            model = AttentionBias(8, reader="plus_quantized_table")
            inputs = _inputs()
            gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [256 * 256, 4 * 256 * 256])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_broadcast_read_by_another_matmul_overload_is_still_folded(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("row", torch.randn(1, 256, dtype=torch.half))

            def forward(self, x):
                return torch.mm(self.row.expand(4096, -1), x, out_dtype=torch.float32)

        model = Model().cuda()
        inputs = (torch.randn(256, 16, dtype=torch.half, device="cuda"),)
        gm = self._fold(model, inputs)
        self.assertIn(torch.ops.aten.mm.dtype, [node.target for node in gm.graph.nodes])
        self.assertEqual(self._constant_sizes(gm), [4096 * 256])

    def test_broadcast_to_a_data_dependent_size_is_left_alone(self):
        # Its size is known only at run time, so the saving cannot be compared.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("bias", torch.randn(1, 4, 256, 256))

            def forward(self, x, index):
                copies = index.nonzero().shape[0]
                torch._check(copies >= 2)
                return (x + self.bias.expand(copies, -1, -1, -1)).sum(0)

        model = Model()
        inputs = (torch.randn(4, 256, 256), torch.tensor([1, 1, 0, 1]))
        gm = self._fold(model, inputs)
        self.assertFalse(
            any(node.meta.get(LARGE_BROADCAST_META_KEY) for node in gm.graph.nodes)
        )
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_broadcast_sliced_to_a_dynamic_size_stays_in_the_graph(self):
        # The slice to the sequence length does not fold, so it reads the broadcast.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.randn(1, 4, 256, 256))

            def forward(self, scores):
                length = scores.shape[-1]
                return scores + self.table.expand(8, -1, -1, -1)[..., :length, :length]

        model, inputs = Model(), (torch.randn(8, 4, 128, 128),)
        length = torch.export.Dim("length", max=255)
        gm = self._fold(model, inputs, dynamic_shapes=({2: length, 3: length},))
        self.assertEqual(self._constant_sizes(gm), [4 * 256 * 256])
        for inputs in (inputs, (torch.randn(8, 4, 200, 200),)):
            torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_broadcast_of_an_input_is_not_marked(self):
        # It never folds, so keeping it saves nothing, and the log says so.
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x.expand(8, -1, -1, -1) + y

        inputs = (torch.randn(1, 4, 256, 256), torch.randn(8, 4, 256, 256))
        with self.assertLogs(logger, "DEBUG") as logs:
            gm = self._fold(Model(), inputs)
        self.assertFalse(
            any(node.meta.get(LARGE_BROADCAST_META_KEY) for node in gm.graph.nodes)
        )
        self.assertIn("found no broadcast to keep", "\n".join(logs.output))

    def test_broadcast_saving_exactly_1_mib_is_still_folded(self):
        # 2 copies of a 1 MiB bias save exactly 1 MiB, and the setting needs more.
        model, inputs = AttentionBias(2), _inputs(batch=2)
        gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [2 * 4 * 256 * 256])

    def test_broadcast_is_folded_by_default(self):
        # A mark left by an earlier run with the setting on is dropped.
        model, inputs = AttentionBias(8), _inputs()
        gm = self._fold(model, inputs, CompilationSettings(), mark=True)
        self.assertEqual(self._constant_sizes(gm), [8 * 4 * 256 * 256])

    def test_marks_of_a_rule_registered_later_are_read(self):
        quantize = torch.ops.large_broadcast_test.quantize.default
        rule_id = f"test_later_rule:{self.id()}"
        register_constant_fold_exclusion_rule(rule_id)(
            lambda node: (node,) if node.target == quantize else ()
        )
        self.addCleanup(unregister_constant_fold_exclusion_rule, rule_id)
        model, inputs = AttentionBias(8, reader="plus_quantized_table"), _inputs()
        gm = self._fold(model, inputs)
        self.assertEqual(self._constant_sizes(gm), [256 * 256, 4 * 256 * 256])
        torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_an_earlier_mark_is_recomputed(self):
        # A matmul reads the broadcast, so the setting no longer keeps it.
        model, inputs = AttentionBias(8, reader="matmul"), _inputs()
        gm = self._fold(model, inputs, mark=True)
        self.assertEqual(self._constant_sizes(gm), [8 * 4 * 256 * 256])

    def test_setting_changes_engine_compatibility(self):
        compatible, incompatible_settings = settings_are_compatible(
            CompilationSettings(),
            CompilationSettings(store_repeated_constants_once=True),
        )
        self.assertFalse(compatible)
        self.assertIn("store_repeated_constants_once", incompatible_settings)

    @parameterized.expand(
        [
            ("expand", "mask"),
            ("repeat", "mask"),
            ("expand", "transposed_scores_bias"),
            ("repeat", "transposed_scores_bias"),
            # The cast folds the broadcast, and one slice of the result is stored.
            ("expand", "cast_scores_bias"),
        ]
    )
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_setting_shrinks_the_compiled_engine(self, broadcast, reader):
        model = AttentionBias(8, broadcast=broadcast, reader=reader).cuda().eval()
        query, key, value = _inputs(device="cuda")
        # Scale the dot product as in SDPA. Unscaled logits amplify TF32
        # differences, especially when cast_scores_bias then rounds to FP16.
        inputs = (query / query.shape[-1] ** 0.5, key, value)
        program = torch.export.export(model, inputs)
        engine_bytes = {}
        # TensorRT-RTX can use TF32 despite disable_tf32=True.
        tol = 1e-2 if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx else 1e-3
        for keep in (False, True):
            trt_model = torch_tensorrt.dynamo.compile(
                program,
                inputs,
                min_block_size=1,
                disable_tf32=True,
                require_full_compilation=True,
                store_repeated_constants_once=keep,
            )
            torch.testing.assert_close(
                trt_model(*inputs), model(*inputs), rtol=tol, atol=tol
            )
            engine_bytes[keep] = sum(
                len(module.serialized_engine)
                for module in trt_model.modules()
                if isinstance(module, TorchTensorRTModule)
            )
        # The folded bias holds 8 MiB, or 4 MiB in half, and what is stored instead is
        # an eighth of that.
        self.assertLess(engine_bytes[True] + 3 * 2**20, engine_bytes[False])


if __name__ == "__main__":
    run_tests()
