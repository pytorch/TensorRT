# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import copy
import logging
import operator
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch_tensorrt
from parameterized import parameterized
from torch.fx.passes.operator_support import OperatorSupportBase
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt import ENABLED_FEATURES, Input
from torch_tensorrt._utils import is_tensorrt_version_supported
from torch_tensorrt.dynamo import partitioning
from torch_tensorrt.dynamo._meta_keys import NUM_SORT_KEY_VALUES, key_chain
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_ATEN_CONVERTERS,
    DYNAMO_CONVERTERS,
    ConverterSupport,
)
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    sort_stable_validator,
    sort_validator,
)
from torch_tensorrt.dynamo.conversion.impl.topk import counting_sort
from torch_tensorrt.dynamo.lowering import get_decompositions, post_lowering
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import (
    _aten_lowering_pass,
    _remove_lowering_pass,
)
from torch_tensorrt.dynamo.lowering.passes.annotate_sort_num_keys import (
    _num_index_values,
    annotate_sort_num_keys,
)
from torch_tensorrt.dynamo.partitioning._adjacency_partitioner import (
    OpSupportTester,
    TRTPartitioner,
)
from torch_tensorrt.dynamo.partitioning._hierarchical_partitioner import (
    BackendOpSupportTester,
    HierarchicalAdjacencyPartitioner,
)
from torch_tensorrt.dynamo.partitioning._resource_partitioner import (
    resource_partition,
)

from .harness import DispatchTestCase

_NEEDS_STABLE_SORT_CONVERTER = unittest.skipIf(
    ENABLED_FEATURES.tensorrt_rtx or not is_tensorrt_version_supported("10.8.0"),
    "the stable sort converter needs TensorRT 10.8 or newer, and not TensorRT-RTX",
)


class TestSortConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ((3, 2, 4), 0, True),
            ((2, 3, 4, 5), 1, True),
            ((2, 3, 4, 5), 2, False),
            ((6, 7, 5, 4, 5), 4, False),
            ((1, 5, 2, 1), -1, True),
            ((1, 2, 5, 3), -2, False),
            ((6, 2, 1, 3), -4, True),
            # ITopKLayer requires rank >= 2; converter broadcasts rank-1
            ((64,), 0, False),
            ((64,), 0, True),
            ((16,), -1, True),
        ]
    )
    def test_sort(self, input_shape, dim, descending):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.default(x, dim, descending)

        inputs = [torch.randn(*input_shape)]
        self.run_test(
            Sort(),
            inputs,
            enable_passes=True,
            use_dynamo_tracer=True,
        )

    def test_sort_bool(self):
        # TensorRT's TopK rejects bool, so the sort runs in int32. Equal values can come
        # in any order, so only the sorted values are compared. Adding a bool to them
        # gives 1 for True + True, and 2 if they stayed int32.
        class Sort(nn.Module):
            def forward(self, x):
                values = torch.ops.aten.sort.default(x, -1, True)[0]
                return torch.ops.aten._to_copy.default(values + x, dtype=torch.float32)

        inputs = [torch.tensor([[True, False, True], [False, False, True]])]
        self.run_test(Sort(), inputs, enable_passes=True, use_dynamo_tracer=True)


class TestSortConverterDynamic(DispatchTestCase):
    @parameterized.expand(
        [
            (
                "3d_dynamic_descending",
                (2, 1, 4),
                (3, 2, 4),
                (3, 3, 4),
                2,
                True,
            ),
            (
                "4d_dynamic_ascending",
                (2, 2, 1, 4),
                (2, 2, 2, 4),
                (3, 3, 2, 4),
                3,
                False,
            ),
            (
                "4d_dynamic_descending_neg_dim",
                (1, 3, 1, 1),
                (2, 3, 2, 2),
                (3, 3, 2, 4),
                -3,
                True,
            ),
        ]
    )
    def test_sort_dynamic(self, _, min_shape, opt_shape, max_shape, dim, descending):
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.default(x, dim, descending)

        input_specs = [
            Input(
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                dtype=torch.float,
            ),
        ]
        self.run_test_with_dynamic_shape(
            Sort(),
            input_specs,
            output_dtypes=[torch.float, torch.int64],
            use_dynamo_tracer=True,
        )


@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestSortValidatorDefaultDim(TestCase):
    """Regression test for https://github.com/pytorch/TensorRT/issues/3777.

    sort_validator is only consulted by the partitioner, which
    DispatchTestCase bypasses (it interprets the traced graph directly), so
    the cases above don't exercise it. torch.sort(x) with no explicit dim
    omits dim from the FX node's args entirely (relying on the schema
    default of -1), so this goes through the full compile() pipeline, where
    sort_validator used to crash with `IndexError: tuple index out of
    range` from indexing node.args[1] unconditionally.
    """

    def test_sort_default_dim_compiles(self):
        class Sort(nn.Module):
            def forward(self, x):
                values, _ = torch.sort(x)
                return values

        mod = Sort().eval().cuda()
        inputs = [torch.randn(4, 8).cuda()]
        trt_mod = torch_tensorrt.compile(
            mod, ir="dynamo", inputs=inputs, min_block_size=1
        )
        acc_count = sum(
            1 for name, _ in trt_mod.named_children() if "_run_on_acc" in name
        )
        self.assertEqual(acc_count, 1)
        torch.testing.assert_close(trt_mod(*inputs), mod(*inputs))

    def test_sort_scalar_input_falls_back(self):
        """A 0-D (scalar) input has no dim to normalize: get_positive_dim
        computes dim % rank, and rank=0 for a scalar raises ZeroDivisionError.
        sort_validator must reject scalar inputs before reaching that call so
        the node falls back to PyTorch instead of crashing the partitioner."""

        class Sort(nn.Module):
            def forward(self, x):
                values, _ = torch.sort(x)
                return values

        mod = Sort().eval().cuda()
        inputs = [torch.tensor(5.0).cuda()]
        trt_mod = torch_tensorrt.compile(
            mod, ir="dynamo", inputs=inputs, min_block_size=1
        )
        acc_count = sum(
            1 for name, _ in trt_mod.named_children() if "_run_on_acc" in name
        )
        self.assertEqual(acc_count, 0)
        torch.testing.assert_close(trt_mod(*inputs), mod(*inputs))


class TestSortValidator(unittest.TestCase):
    def _sort_node(self, fn):
        class Mod(nn.Module):
            def forward(self, x):
                return fn(x)

        gm = torch.export.export(Mod(), (torch.randn(4, 8),)).module()
        return next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.sort.default
        )

    def test_defaulted_dim_does_not_raise(self):
        # export drops dim=-1, so args is (x,) only; indexing args[1] used to IndexError
        node = self._sort_node(lambda x: torch.sort(x))
        self.assertEqual(len(node.args), 1)
        self.assertTrue(sort_validator(node))

    def test_explicit_dim_still_works(self):
        node = self._sort_node(lambda x: torch.sort(x, 0))
        self.assertGreaterEqual(len(node.args), 2)
        self.assertTrue(sort_validator(node))


@_NEEDS_STABLE_SORT_CONVERTER
class TestSortStableConverter(DispatchTestCase):
    """Stable sort of the indices that topk or argmax return, as mixture-of-experts routing does."""

    @parameterized.expand(
        [
            # 8000 keys, above the 3840 elements a TopK layer can sort, in 62.5 tiles
            ("partial_tile", (1000, 16), 8, None, False, False),
            ("whole_tiles_descending_int32", (512, 16), 8, None, True, True),
            ("dim_not_last", (300, 1, 32), 1, 0, False, False),
            # The largest sorts the validator accepts: 2**24 counts, and 2**13 key values.
            ("most_counts", (16384, 128), 8, None, False, False),
            ("most_key_values", (16, 8192), 8, None, False, False),
            ("one_key_value", (500, 1), 1, None, False, False),
        ]
    )
    def test_sort_stable(self, _, shape, k, dim, descending, int32):
        class Sort(nn.Module):
            def forward(self, x):
                ids = torch.topk(x, k, dim=-1)[1]
                if dim is None:
                    ids = ids.reshape(-1)
                if int32:
                    ids = ids.to(torch.int32)
                return torch.ops.aten.sort.stable(
                    ids,
                    stable=True,
                    dim=-1 if dim is None else dim,
                    descending=descending,
                )

        self.run_test(
            Sort(),
            [torch.randn(shape)],
            rtol=0,
            atol=0,
            enable_passes=True,
            use_dynamo_tracer=True,
        )

    def test_tiles_of_one_key(self):
        # Nearly every key is 0, so most tiles hold one key and its count reaches the tile size.
        class Sort(nn.Module):
            def forward(self, x):
                return torch.ops.aten.sort.stable(x.argmax(-1), stable=True)

        self.run_test(
            Sort(),
            [torch.randn(3000, 4) + torch.tensor([8.0, 0.0, 0.0, 0.0])],
            rtol=0,
            atol=0,
            enable_passes=True,
            use_dynamo_tracer=True,
        )


_CONVERTERS_LOGGER = "torch_tensorrt.dynamo.conversion.aten_ops_converters"


def _stable_sort_node(fn, x, dynamic_shapes=None):
    class Mod(nn.Module):
        def forward(self, x):
            return fn(x)

    # Partitioning sees the graph after decompositions and lowering passes.
    ep = torch.export.export(Mod(), (x,), dynamic_shapes=dynamic_shapes)
    gm = post_lowering(
        ep.run_decompositions(get_decompositions(False)).module(),
        CompilationSettings(),
    )
    return next(
        n
        for n in reversed(gm.graph.nodes)
        if n.op == "call_function" and n.target is torch.ops.aten.sort.stable
    )


def _topk_ids(x):
    return torch.topk(x, 2)[1].reshape(-1)


def _rotate(x):
    pairs = torch.view_as_complex(x.reshape(4, 4, 2))
    return torch.view_as_real(pairs * pairs).reshape(4, 8)


def _add_experts(gm, settings):
    # Gives a router of 8 experts 8 more that never win. It swaps the weights in place, so the
    # refresh after the passes leaves the old shapes in the meta of the nodes that read them.
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        *path, name = node.target.split(".")
        owner = gm.get_submodule(".".join(path))
        value = getattr(owner, name)
        if value.shape == (8,):
            wide = torch.cat([torch.full_like(value, -1e4), value])
        elif value.shape == (8, 32):
            wide = torch.cat([torch.zeros_like(value), value])
        elif value.shape == (32, 8):
            wide = torch.cat([torch.zeros_like(value), value], 1)
        else:
            continue
        setattr(owner, name, nn.Parameter(wide, requires_grad=False))
    gm.recompile()
    return gm


class TestSortStableAnyTensorRT(unittest.TestCase):
    """These tests build no engine. They make the build checks pass, so they run on any TensorRT."""

    def setUp(self):
        gates = "torch_tensorrt.dynamo.conversion.aten_ops_converters"
        for patcher in (
            mock.patch(
                f"{gates}.ENABLED_FEATURES",
                ENABLED_FEATURES._replace(tensorrt_rtx=False),
            ),
            mock.patch(f"{gates}.is_tensorrt_version_supported", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_old_tensorrt(self):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        with (
            mock.patch(
                "torch_tensorrt.dynamo.conversion.aten_ops_converters.is_tensorrt_version_supported",
                return_value=False,
            ),
            self.assertLogs(_CONVERTERS_LOGGER, level="DEBUG") as logs,
        ):
            self.assertFalse(sort_stable_validator(node))
        self.assertIn("needs TensorRT 10.8", logs.output[0])

    def test_tensorrt_rtx(self):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        with (
            mock.patch(
                "torch_tensorrt.dynamo.conversion.aten_ops_converters.ENABLED_FEATURES",
                ENABLED_FEATURES._replace(tensorrt_rtx=True),
            ),
            self.assertLogs(_CONVERTERS_LOGGER, level="DEBUG") as logs,
        ):
            self.assertFalse(sort_stable_validator(node))
        self.assertIn("TensorRT-RTX", logs.output[0])

    def test_topk_dim_keyword(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        topk = graph.call_function(torch.ops.aten.topk.default, (x, 2), {"dim": 0})
        self.assertEqual(_num_index_values(topk, torch.empty(4, 8)), 4)

    def test_getitem_of_tuple(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        ids = graph.call_function(operator.getitem, ((x, x), 1))
        self.assertIsNone(key_chain(ids))

    def test_stale_range_cleared(self):
        node = _stable_sort_node(
            lambda x: torch.sort(x.int().reshape(-1), stable=True), torch.randn(4, 8)
        )
        node.meta[NUM_SORT_KEY_VALUES] = 8
        annotate_sort_num_keys(node.graph.owning_module, CompilationSettings())
        self.assertNotIn(NUM_SORT_KEY_VALUES, node.meta)

    @parameterized.expand(
        [
            ("opt_out", {"torch_executed_ops": {torch.ops.aten.sort.stable}}, {}),
            (
                "opt_out_name",
                {"torch_executed_ops": {"torch.ops.aten.sort.stable"}},
                {},
            ),
            ("getitem_in_pytorch", {"torch_executed_ops": {operator.getitem}}, {}),
            (
                "getitem_in_pytorch_name",
                {"torch_executed_ops": {"_operator.getitem"}},
                {},
            ),
            ("tensorrt_rtx", {}, {"ENABLED_FEATURES": True}),
            ("old_tensorrt", {}, {"is_tensorrt_version_supported": False}),
        ]
    )
    def test_no_range_without_the_converter(self, _, settings, patches):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        gates = "torch_tensorrt.dynamo.conversion.aten_ops_converters"
        with contextlib.ExitStack() as stack:
            if "ENABLED_FEATURES" in patches:
                stack.enter_context(
                    mock.patch(
                        f"{gates}.ENABLED_FEATURES",
                        ENABLED_FEATURES._replace(tensorrt_rtx=True),
                    )
                )
            if "is_tensorrt_version_supported" in patches:
                stack.enter_context(
                    mock.patch(
                        f"{gates}.is_tensorrt_version_supported", return_value=False
                    )
                )
            annotate_sort_num_keys(
                node.graph.owning_module, CompilationSettings(**settings)
            )
        self.assertNotIn(NUM_SORT_KEY_VALUES, node.meta)

    def test_user_sort_converter(self):
        # A sort converter that the user registered converted the sort before this one existed,
        # also when an op that makes its keys runs in PyTorch. Like a dataclass, it need not be
        # hashable.
        class Converter:
            __hash__ = None

            def __call__(self, *args):
                raise AssertionError("partitioning does not convert")

        converters = DYNAMO_ATEN_CONVERTERS[torch.ops.aten.sort.stable]
        user = ConverterSupport(converter_implementation=Converter())
        converters.insert(0, user)
        self.addCleanup(converters.remove, user)
        DYNAMO_CONVERTERS.set_compilation_settings(CompilationSettings())
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        partitioned, _ = partitioning.fast_partition(
            node.graph.owning_module,
            min_block_size=1,
            torch_executed_ops={torch.ops.aten.topk.default},
        )
        converted = [
            "_run_on_acc_" in name
            for name, sub in partitioned.named_children()
            for n in sub.graph.nodes
            if n.target is torch.ops.aten.sort.stable
        ]
        self.assertEqual(converted, [True])

    @parameterized.expand(
        [
            ("topk", torch.ops.aten.topk.default, _topk_ids),
            ("argmax", torch.ops.aten.argmax.default, lambda x: x.argmax(-1)),
            (
                "expand",
                torch.ops.aten.expand.default,
                lambda x: x.argmax(-1, keepdim=True).expand(4, 2).reshape(-1),
            ),
            (
                "to_copy",
                torch.ops.aten._to_copy.default,
                lambda x: _topk_ids(x).to(torch.int32),
            ),
            ("getitem", operator.getitem, _topk_ids),
        ]
    )
    def test_user_key_op_converter(self, _, target, keys):
        # A converter that the user registered for an op that makes or moves the keys may add
        # layers that do not lead to the TopK layer, where the sort converter finds the range,
        # so the sort runs in PyTorch.
        converters = DYNAMO_ATEN_CONVERTERS[target]
        user = ConverterSupport(converter_implementation=mock.Mock())
        converters.insert(0, user)
        self.addCleanup(converters.remove, user)
        node = _stable_sort_node(
            lambda x: torch.sort(keys(x), stable=True), torch.randn(4, 8)
        )
        self.assertNotIn(NUM_SORT_KEY_VALUES, node.meta)

    def test_converter_of_this_package_registered_later(self):
        # Converters from this package count as built in whenever they are registered.
        def converter(*args):
            raise AssertionError("lowering does not convert")

        converter.__module__ = "torch_tensorrt.dynamo.conversion.registered_later"
        converters = DYNAMO_ATEN_CONVERTERS[torch.ops.aten._reshape_copy.default]
        later = ConverterSupport(converter_implementation=converter)
        converters.insert(0, later)
        self.addCleanup(converters.remove, later)
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        self.assertEqual(node.meta.get(NUM_SORT_KEY_VALUES), 8)

    # The sort, its reshape and its topk; the getitem between them takes no keywords.
    @parameterized.expand([("sort", 0), ("reshape", 1), ("topk", 3)])
    def test_tensor_by_keyword(self, _, index):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        by_keyword = [node, *key_chain(node.args[0])][index]
        names = [a.name for a in by_keyword.target._schema.arguments]
        by_keyword.kwargs = {**dict(zip(names, by_keyword.args)), **by_keyword.kwargs}
        by_keyword.args = ()
        annotate_sort_num_keys(node.graph.owning_module, CompilationSettings())
        self.assertNotIn(NUM_SORT_KEY_VALUES, node.meta)
        self.assertFalse(sort_stable_validator(node))

    def test_keys_from_placeholder(self):
        # How the validator sees a sort in a TensorRT subgraph that partitioning cut from its keys.
        graph = torch.fx.Graph()
        ids = graph.placeholder("ids")
        ids.meta["val"] = torch.empty(16, dtype=torch.int64)
        sort = graph.call_function(torch.ops.aten.sort.stable, (ids,), {"stable": True})
        sort.meta[NUM_SORT_KEY_VALUES] = 8
        with self.assertLogs(_CONVERTERS_LOGGER, level="DEBUG") as logs:
            self.assertFalse(sort_stable_validator(sort))
        self.assertIn("not made by a topk", logs.output[0])

    @parameterized.expand(
        [
            ("in_place", False),
            # The cond node then keeps the lowered copy of each branch.
            ("new_module", True),
        ]
    )
    def test_no_range_across_cond(self, _, copy_module):
        # A pass that edits a branch leaves the old shapes in the meta of the cond and of the
        # branch inputs, so neither a sort in a branch nor one of keys made after the cond
        # trusts its range. A sort of keys made before the cond keeps it.
        class Mod(nn.Module):
            def forward(self, x):
                def double(x):
                    return torch.sort(_topk_ids(x), stable=True)[1], x * 2

                def shift(x):
                    return torch.sort(_topk_ids(x), stable=True)[1], x - 1

                ids = _topk_ids(x)
                order, scores = torch.cond(x.sum() > 0, double, shift, (x,))
                return (
                    order,
                    torch.sort(_topk_ids(scores), stable=True)[1],
                    torch.sort(ids, stable=True)[1],
                )

        ep = torch.export.export(Mod(), (torch.randn(4, 8),))
        if copy_module:
            _aten_lowering_pass(lambda gm, settings: copy.deepcopy(gm))
        try:
            gm = post_lowering(
                ep.run_decompositions(get_decompositions(False)).module(),
                CompilationSettings(),
            )
        finally:
            if copy_module:
                _remove_lowering_pass(index=-1)

        def ranges(module):
            return [
                n.meta.get(NUM_SORT_KEY_VALUES)
                for n in module.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.sort.stable
                )
            ]

        # The sort of keys made after the cond, then the one of keys made before it.
        self.assertEqual(ranges(gm), [None, 8])
        branches = [m for m in gm.children() if isinstance(m, torch.fx.GraphModule)]
        self.assertEqual([ranges(b) for b in branches], [[None], [None]])

    def test_no_range_for_a_length_made_after_cond(self):
        # The keys are made before the cond, and a cond output gives the sorted tensor its length,
        # which a pass that edits a branch can leave out of date in the meta.
        class Mod(nn.Module):
            def forward(self, x):
                def double(x):
                    return x * 2

                def shift(x):
                    return x - 1

                scores = torch.cond(x.sum() > 0, double, shift, (x,))
                return torch.sort(_topk_ids(x), stable=True)[1], scores

        ep = torch.export.export(Mod(), (torch.randn(4, 8),))
        gm = post_lowering(
            ep.run_decompositions(get_decompositions(False)).module(),
            CompilationSettings(),
        )
        (sort,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.sort.stable
        )
        self.assertEqual(sort.meta.get(NUM_SORT_KEY_VALUES), 8)
        (cond,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.cond
        )
        keys = sort.args[0]
        with gm.graph.inserting_before(sort):
            length = gm.graph.call_function(
                torch.ops.aten.sym_size.int, (next(iter(cond.users)), 0)
            )
            sliced = gm.graph.call_function(
                torch.ops.aten.slice.Tensor, (keys, 0, 0, length)
            )
        sliced.meta = dict(keys.meta)
        sort.replace_input_with(keys, sliced)
        annotate_sort_num_keys(gm, CompilationSettings())
        self.assertNotIn(NUM_SORT_KEY_VALUES, sort.meta)

    def test_range_after_pass_widens_scores(self):
        # A registered pass that widens the topk input. The refresh fixes its meta, so the range
        # is the one after the registered passes.
        @_aten_lowering_pass
        def widen_scores(gm, settings):
            topk = next(
                n for n in gm.graph.nodes if n.target is torch.ops.aten.topk.default
            )
            scores = topk.args[0]
            with gm.graph.inserting_before(topk):
                doubled = gm.graph.call_function(torch.ops.aten.mul.Tensor, (scores, 2))
                wide = gm.graph.call_function(
                    torch.ops.aten.cat.default, ([scores, doubled], 1)
                )
            doubled.meta["val"] = wide.meta["val"] = scores.meta["val"]
            topk.replace_input_with(scores, wide)
            gm.recompile()
            return gm

        try:
            node = _stable_sort_node(
                lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
            )
        finally:
            _remove_lowering_pass(index=-1)
        self.assertEqual(node.meta.get(NUM_SORT_KEY_VALUES), 16)


@_NEEDS_STABLE_SORT_CONVERTER
class TestSortStableValidator(unittest.TestCase):
    def setUp(self):
        # Partitioning asks the converter registry, which keeps the settings of the last compile
        # in this process.
        DYNAMO_CONVERTERS.set_compilation_settings(CompilationSettings())

    @parameterized.expand(
        [
            ("topk", _topk_ids, 8),
            # torch.export passes the dim of topk by position.
            ("topk_dim_0", lambda x: torch.topk(x, 2, dim=0)[1].reshape(-1), 4),
            ("argmax_int32", lambda x: x.argmax(-1).to(torch.int32), 8),
            ("argmax_flat", lambda x: x.argmax().reshape(1), 32),
            ("argmax_scalar", lambda x: x.sum().argmax(0).reshape(1), 1),
            ("argmin", lambda x: x.argmin(-1), 8),
            ("permute", lambda x: torch.topk(x, 2)[1].permute(1, 0).reshape(-1), 8),
            ("select", lambda x: torch.topk(x, 2)[1][1], 8),
            # The complex lowering returns a new module.
            ("after_complex", lambda x: _topk_ids(_rotate(x)), 8),
        ]
    )
    def test_known_range(self, _, keys, num_key_values):
        node = _stable_sort_node(
            lambda x: torch.sort(keys(x), stable=True), torch.randn(4, 8)
        )
        self.assertEqual(node.meta[NUM_SORT_KEY_VALUES], num_key_values)
        self.assertTrue(sort_stable_validator(node))

    def test_long_dynamic_length(self):
        # Top-8 of 8 experts: at most 24000 elements, under the counts cap.
        node = _stable_sort_node(
            lambda x: torch.sort(torch.topk(x, 8)[1].reshape(-1), stable=True),
            torch.randn(4, 8),
            {"x": {0: torch.export.Dim("tokens", min=2, max=3000)}},
        )
        self.assertTrue(sort_stable_validator(node))

    def test_resource_partitioning(self):
        # The weights of big come between the topk and the sort, so a split by size falls there.
        class Routing(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Linear(32, 8)
                self.big = nn.Linear(32, 64)

            def forward(self, x):
                experts = torch.topk(self.router(x), 2)[1].reshape(-1)
                y = self.big(x)
                return experts.argsort(stable=True), y

        ep = torch.export.export(Routing().eval(), (torch.randn(4, 32),))
        gm = post_lowering(
            ep.run_decompositions(get_decompositions(False)).module(),
            CompilationSettings(),
        )
        partitioned, _ = partitioning.fast_partition(gm, min_block_size=1)
        partitioned = resource_partition(
            partitioned, cpu_memory_budget=None, max_partition_size=4096
        )
        engines = [
            sub for name, sub in partitioned.named_children() if "_run_on_acc" in name
        ]
        self.assertGreater(len(engines), 1)
        sort = next(
            n
            for sub in engines
            for n in sub.graph.nodes
            if n.target is torch.ops.aten.sort.stable
        )
        self.assertTrue(
            sort_stable_validator(sort, CompilationSettings(max_partition_size=4096))
        )

    @parameterized.expand(
        [
            # topk goes to Inductor, which also takes the sort, so the sort follows it there.
            ("split", {torch.ops.aten.topk.default}, "inductor"),
            ("kept", set(), "tensorrt"),
        ]
    )
    def test_hierarchical_partitioner(self, _, not_tensorrt, sort_backend):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        partitioned, _ = partitioning.hierarchical_adjacency_partition(
            node.graph.owning_module,
            min_block_size=1,
            backend_support_map={
                "tensorrt": set(DYNAMO_CONVERTERS.keys()) - not_tensorrt,
                "inductor": {torch.ops.aten.topk.default, torch.ops.aten.sort.stable},
            },
            backend_priority=["tensorrt", "inductor"],
        )
        backends = {"tensorrt", "inductor"}
        placed = {
            next((b for b in backends if b in name), None)
            for name, sub in partitioned.named_children()
            for n in sub.graph.nodes
            if n.target is torch.ops.aten.sort.stable
        }
        if any(n.target is torch.ops.aten.sort.stable for n in partitioned.graph.nodes):
            placed.add(None)
        self.assertEqual(placed, {sort_backend})

    def test_sort_and_its_keys_fuse(self):
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        gm = node.graph.owning_module
        group = {node, *key_chain(node.args[0])}
        # Even without the fusion groups the splitter finds on its own.
        fast = TRTPartitioner(gm, OpSupportTester(), skip_fusion=True)
        self.assertLessEqual(group, fast.fusions[node])
        hierarchical = HierarchicalAdjacencyPartitioner(
            gm,
            BackendOpSupportTester(
                backend_support_map={"tensorrt": DYNAMO_CONVERTERS.keys()},
                backend_priority=["tensorrt"],
            ),
            backend_support_map={"tensorrt": DYNAMO_CONVERTERS.keys()},
            backend_priority=["tensorrt"],
            skip_fusion=True,
        )
        self.assertLessEqual(group, hierarchical.fusions[node])

    def test_own_operator_support_refuses_a_sort(self):
        # The partitioners take any OperatorSupportBase. One that runs topk in PyTorch and lets
        # the sort through has the sort refused by its fusion group, with no counts to update.
        class NoTopk(OperatorSupportBase):
            def is_node_supported(self, submodules, node):
                return node.target is not torch.ops.aten.topk.default

        class NoTopkBackends(NoTopk):
            def is_node_supported(self, submodules, node):
                supported = super().is_node_supported(submodules, node)
                return supported, "tensorrt" if supported else "None"

        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True), torch.randn(4, 8)
        )
        gm = node.graph.owning_module
        fast = TRTPartitioner(gm, NoTopk(), min_block_size=1)
        self.assertNotIn(node, fast.acc_nodes)
        tensorrt = {"tensorrt": DYNAMO_CONVERTERS.keys()}
        hierarchical = HierarchicalAdjacencyPartitioner(
            gm,
            NoTopkBackends(),
            backend_support_map=tensorrt,
            backend_priority=["tensorrt"],
            min_block_size=1,
        )
        self.assertNotIn(node, hierarchical.acc_nodes)

    def _partition_with_fusions(self, mod, args, dynamic_shapes, excluded):
        """Whether each of the fast and hierarchical partitioners converts each stable sort, and
        whether it records a sort as refused, with ``excluded`` ops outside TensorRT."""
        results = []
        for fast in (True, False):
            ep = torch.export.export(mod, args, dynamic_shapes=dynamic_shapes)
            gm = post_lowering(
                ep.run_decompositions(get_decompositions(False)).module(),
                CompilationSettings(),
            )
            if fast:
                partitioned, support = partitioning.fast_partition(
                    gm, min_block_size=1, torch_executed_ops=excluded
                )
            else:
                partitioned, support = partitioning.hierarchical_adjacency_partition(
                    gm,
                    min_block_size=1,
                    backend_support_map={
                        "inductor": excluded,
                        "tensorrt": DYNAMO_CONVERTERS.keys(),
                    },
                    backend_priority=["inductor", "tensorrt"],
                )
            converted = [
                "_run_on_acc_" in name
                for name, sub in partitioned.named_children()
                for n in sub.graph.nodes
                if n.target is torch.ops.aten.sort.stable
            ]
            refused = "torch.ops.aten.sort.stable" in support.unsupported_operators
            results.append((converted, refused))
        return results

    @parameterized.expand(
        [
            # The softmax outside TensorRT reads the topk and feeds a reshape of the group, so
            # the group would wait for itself. The sort runs in PyTorch, and is recorded so.
            ("softmax_in_pytorch", {torch.ops.aten._softmax.default}, False),
            # In TensorRT the softmax joins the group, as in the splitter's own fusion groups.
            ("all_in_tensorrt", set(), True),
        ]
    )
    def test_sort_whose_group_reads_itself(self, _, excluded, converted):
        # The size tokens * 2 puts both reshapes in one fusion group of the splitter, with the
        # sort's group.
        class Routing(nn.Module):
            def forward(self, scores):
                weights, experts = torch.topk(scores, 2)
                tokens = scores.shape[0]
                weights = torch.softmax(weights, -1).reshape(tokens * 2)
                return experts.reshape(tokens * 2).argsort(stable=True), weights

        results = self._partition_with_fusions(
            Routing(),
            (torch.randn(4, 8),),
            {"scores": {0: torch.export.Dim("tokens", min=2, max=64)}},
            excluded,
        )
        self.assertEqual(results, [([converted], not converted)] * 2)

    @parameterized.expand(
        [
            ("softmax_in_pytorch", {torch.ops.aten._softmax.default}, False),
            ("all_in_tensorrt", set(), True),
        ]
    )
    def test_sort_whose_group_reads_itself_through_another_group(
        self, _, excluded, converted
    ):
        # The sort's group reads the reshape of other, in the splitter's group of rows * 2. The
        # slice of the softmax in that group reads the topk, so the sort's group would wait for
        # itself through the whole group, with no path through its reshape.
        class Routing(nn.Module):
            def forward(self, scores, other):
                weights, experts = torch.topk(scores, 2)
                tokens, rows = scores.shape[0], other.shape[0]
                padded = other.reshape(rows * 2)[:tokens]
                weights = torch.softmax(weights, -1)[:rows]
                return experts.reshape(tokens * 2).argsort(stable=True), padded, weights

        results = self._partition_with_fusions(
            Routing(),
            (torch.randn(4, 8), torch.randn(3, 2)),
            {
                "scores": {0: torch.export.Dim("tokens", min=2, max=64)},
                "other": {0: torch.export.Dim("rows", min=2, max=64)},
            },
            excluded,
        )
        self.assertEqual(results, [([converted], not converted)] * 2)

    @parameterized.expand(
        [
            ("sigmoid_in_pytorch", {torch.ops.aten.sigmoid.default}, [True, False]),
            ("all_in_tensorrt", set(), [True, True]),
        ]
    )
    def test_refused_sort_in_a_fusion_group(self, _, excluded, converted):
        # Both sorts share the splitter's group of tokens * 2. The sigmoid outside TensorRT reads
        # the argmax and feeds a reshape of that group, so the second sort is refused. The
        # groups are then found again without it, so the splitter does not place it twice.
        class Routing(nn.Module):
            def forward(self, scores, z):
                ids = z.argmax(-1)
                tokens = scores.shape[0]
                experts = torch.topk(scores, 2)[1].reshape(tokens * 2)
                return (
                    experts.argsort(stable=True),
                    ids.reshape(tokens * 2).argsort(stable=True).reshape(tokens, 2),
                    torch.sigmoid(ids.float()).reshape(tokens * 2),
                )

        tokens = torch.export.Dim("tokens", min=2, max=64)
        results = self._partition_with_fusions(
            Routing(),
            (torch.randn(4, 8), torch.randn(4, 2, 8)),
            {"scores": {0: tokens}, "z": {0: tokens}},
            excluded,
        )
        self.assertEqual(results, [(converted, not all(converted))] * 2)

    # Without the Torch-TensorRT runtime and its ScatterAdd plugin, index_add runs in PyTorch,
    # which changes the groups.
    @unittest.skipIf(
        not ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    def test_sort_waits_for_a_refused_sort_of_its_group(self):
        # Both layers share the splitter's group of tokens * 2, so the joined group of the second
        # sort holds the first one, which the softmax on another backend refuses. The second sort
        # is checked again once the groups are found without the first, and fits. The fast
        # partitioner, with the softmax in PyTorch, converts both.
        class MoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Parameter(torch.randn(2, 16, 8))

            def forward(self, h):
                tokens = h.shape[0]
                for router in self.router:
                    weights, experts = torch.topk(h @ router, 2)
                    weights = torch.softmax(weights, -1).reshape(tokens * 2)
                    order = experts.reshape(tokens * 2).argsort(stable=True)
                    picked = h[order // 2] * weights[order].unsqueeze(-1)
                    h = h + torch.zeros_like(h).index_add(0, order // 2, picked)
                return h

        results = self._partition_with_fusions(
            MoE(),
            (torch.randn(4, 16),),
            {"h": {0: torch.export.Dim("tokens", min=2, max=64)}},
            {torch.ops.aten._softmax.default},
        )
        self.assertEqual(results, [([True, True], False), ([False, True], True)])

    @parameterized.expand(
        [
            ("own_topk", 1, set(), [True]),
            ("each_others_topk", 2, set(), [True, True]),
            # With the size in PyTorch, a group that would wait for itself is refused: the only
            # sort, or the later of two sorts whose groups wait for each other.
            (
                "own_topk_size_in_pytorch",
                1,
                {torch.ops.aten.sym_numel.default},
                [False],
            ),
            (
                "each_others_topk_size_in_pytorch",
                2,
                {torch.ops.aten.sym_numel.default},
                [True, False],
            ),
        ]
    )
    def test_size_computed_from_a_topk(self, _, num_sorts, excluded, converted):
        # The reshape of the keys reads the size of the values of its own topk, or of the other
        # sort's. A group that reads that size takes the nodes that compute it, so no engine
        # waits for itself or for another.
        class Mod(nn.Module):
            def forward(self, x, y):
                ids = [torch.topk(t, 2)[1] for t in (x, y)[:num_sorts]]
                return tuple(torch.sort(i.reshape(-1), stable=True)[1] for i in ids)

        def lowered():
            ep = torch.export.export(Mod(), (torch.randn(4, 8), torch.randn(4, 8)))
            gm = post_lowering(
                ep.run_decompositions(get_decompositions(False)).module(),
                CompilationSettings(),
            )
            sorts = gm.graph.find_nodes(
                op="call_function", target=torch.ops.aten.sort.stable
            )
            chains = [key_chain(s.args[0]) for s in sorts]
            for chain, other in zip(chains, reversed(chains)):
                reshape, topk = chain[0], other[-1]
                with gm.graph.inserting_before(reshape):
                    values = gm.graph.call_function(operator.getitem, (topk, 0))
                    size = gm.graph.call_function(
                        torch.ops.aten.sym_numel.default, (values,)
                    )
                values.meta["val"] = topk.meta["val"][0]
                size.meta["val"] = values.meta["val"].numel()
                reshape.update_arg(1, [size])
            gm.recompile()
            annotate_sort_num_keys(gm, CompilationSettings())
            self.assertEqual(
                [s.meta.get(NUM_SORT_KEY_VALUES) for s in sorts], [8] * num_sorts
            )
            return gm

        tensorrt = {"tensorrt": DYNAMO_CONVERTERS.keys()}
        for partition in (
            partitioning.fast_partition,
            lambda gm, **kwargs: partitioning.hierarchical_adjacency_partition(
                gm,
                backend_support_map=tensorrt,
                backend_priority=["tensorrt"],
                **kwargs,
            ),
        ):
            # Partitioning edits the graph, so each partitioner gets its own.
            partitioned, _ = partition(
                lowered(), min_block_size=1, torch_executed_ops=excluded
            )
            placed = [
                "_run_on_acc" in name
                for name, sub in partitioned.named_children()
                for n in sub.graph.nodes
                if n.target is torch.ops.aten.sort.stable
            ]
            self.assertEqual(sorted(placed), sorted(converted))

    def test_two_sorts_of_the_same_keys(self):
        # Both groups hold the topk, so they are joined into one.
        def keys(x):
            ids = _topk_ids(x)
            return (
                torch.sort(ids, stable=True)[1],
                torch.sort(ids, stable=True, descending=True)[0],
            )

        node = _stable_sort_node(keys, torch.randn(4, 8))
        partitioned, _ = partitioning.fast_partition(
            node.graph.owning_module, min_block_size=1
        )
        placed = [
            "_run_on_acc_" in name
            for name, sub in partitioned.named_children()
            for n in sub.graph.nodes
            if n.target is torch.ops.aten.sort.stable
        ]
        self.assertEqual(placed, [True, True])

    def test_sort_refused_with_its_keys(self):
        # A rank-9 topk runs in PyTorch, so the fast partitioner refuses the sort and the getitem
        # that reads it. The range stays on the sort, because compile() partitions the same graph
        # again when the fast partitioner fails.
        node = _stable_sort_node(
            lambda x: torch.sort(_topk_ids(x), stable=True)[1],
            torch.randn((1,) * 7 + (4, 8)),
        )
        gm = node.graph.owning_module
        (order,) = node.users
        partitioned, support = partitioning.fast_partition(gm, min_block_size=1)
        self.assertEqual(
            support.node_reasons[node.name],
            {"a key op of the stable sort runs in PyTorch"},
        )
        self.assertFalse(support.node_support[order.name])
        self.assertFalse(
            any(
                n.target is torch.ops.aten.sort.stable
                for name, sub in partitioned.named_children()
                if "_run_on_acc" in name
                for n in sub.graph.nodes
            )
        )
        self.assertEqual(node.meta.get(NUM_SORT_KEY_VALUES), 8)
        partitioned, _ = partitioning.global_partition(gm, min_block_size=1)
        self.assertIn(
            torch.ops.aten.sort.stable, [n.target for n in partitioned.graph.nodes]
        )
        self.assertEqual(node.meta.get(NUM_SORT_KEY_VALUES), 8)

    def test_getitem_of_a_sort_its_converter_refuses(self):
        # Over the key values cap, with its topk in TensorRT: the getitem keeps the reason its
        # own validator gives, not one about the key ops.
        node = _stable_sort_node(
            lambda x: torch.sort(torch.topk(x, 2)[1].reshape(-1), stable=True)[1],
            torch.randn(4, 16384),
        )
        (order,) = node.users
        _, support = partitioning.fast_partition(
            node.graph.owning_module, min_block_size=1
        )
        self.assertFalse(support.node_support[order.name])
        self.assertNotIn(
            "a key op of the stable sort runs in PyTorch",
            support.node_reasons.get(order.name, set()),
        )

    @parameterized.expand(
        [
            ("float_keys", "int32 or", lambda x: _topk_ids(x).float()),
            ("scalar", "int32 or", lambda x: x.argmax()),
            ("empty_row", "empty row", _topk_ids, (0, 8)),
            ("many_rows", "one row", lambda x: torch.topk(x, 8)[1], (4, 300)),
            ("unbacked_rows", "one row", lambda x: torch.topk(x[x[:, 0] > 0], 2)[1]),
            (
                "unbacked_length",
                "empty row",
                lambda x: torch.topk(x[x[:, 0] > 0], 2)[1].reshape(-1),
            ),
            # A sort's own positions are not taken: sorting a row of them again would need counts
            # that grow with the square of its length.
            ("sort_indices", "Cannot tell", lambda x: torch.sort(x)[1].reshape(-1)),
            ("shifted", "Cannot tell", lambda x: _topk_ids(x) + 1),
            # int8 wraps the 300 positions around.
            (
                "int8_cast",
                "Cannot tell",
                lambda x: _topk_ids(x).to(torch.int8).to(torch.int32),
                (4, 300),
            ),
            (
                "topk_values",
                "Cannot tell",
                lambda x: torch.topk(x, 2)[0].long().reshape(-1),
            ),
            (
                "dynamic_key_range",
                "Cannot tell",
                _topk_ids,
                (4, 8),
                {"x": {1: torch.export.Dim("keys", min=2, max=64)}},
            ),
            (
                "unbounded_length",
                "no upper bound",
                _topk_ids,
                (4, 8),
                {"x": {0: torch.export.Dim("tokens", min=2)}},
            ),
            (
                "large_dynamic_max",
                "counts, where",
                _topk_ids,
                (4, 8),
                {"x": {0: torch.export.Dim("tokens", min=2, max=2_200_000)}},
            ),
            # 16,386 elements pad to 16,512, times 1024 key values: just past 2**24 counts.
            ("too_many_counts", "counts, where", _topk_ids, (8193, 1024)),
            (
                "too_many_key_values",
                "more than 8192",
                lambda x: x.argmax(-1),
                (4, 16384),
            ),
        ]
    )
    def test_refused(self, _, message, keys, shape=(4, 8), dynamic_shapes=None):
        node = _stable_sort_node(
            lambda x: torch.sort(keys(x), stable=True),
            torch.randn(shape),
            dynamic_shapes,
        )
        with self.assertLogs(_CONVERTERS_LOGGER, level="DEBUG") as logs:
            self.assertFalse(sort_stable_validator(node))
        self.assertIn(message, logs.output[0])
        self.assertEqual(logs.records[0].levelname, "DEBUG")


@_NEEDS_STABLE_SORT_CONVERTER
@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestSortStableCompile(TestCase):
    def _compile(self, mod, inputs, **kwargs):
        trt_mod = torch_tensorrt.compile(
            mod, ir="dynamo", inputs=inputs, min_block_size=1, **kwargs
        )
        # The global partitioner leaves PyTorch ops in the top graph, the fast one in submodules.
        in_pytorch = [
            node.target
            for sub in trt_mod.modules()
            if isinstance(sub, torch.fx.GraphModule)
            for node in sub.graph.nodes
            if node.op == "call_function" and node.target is not operator.getitem
        ]
        return trt_mod, in_pytorch

    @parameterized.expand(
        [
            # The multiply that runs in PyTorch reads the keys and feeds the add that reads the
            # order, so the global partitioner cannot put the keys in the engine of the sort.
            (
                "global_partitioner",
                (64, 8),
                {
                    "use_fast_partitioner": False,
                    "torch_executed_ops": {"torch.ops.aten.mul.Tensor"},
                },
                "stable sort split from the ops that make its keys",
            ),
            # TensorRT takes at most 8 dims, so the fast partitioner runs topk in PyTorch, and
            # refuses the sort before it partitions.
            (
                "rank_9_scores",
                (1,) * 7 + (64, 8),
                {},
                "a key op of the stable sort runs in PyTorch",
            ),
        ]
    )
    def test_sort_split_from_keys(self, _, shape, settings, reason):
        class Routing(nn.Module):
            def forward(self, scores):
                experts = torch.topk(scores, 2, dim=-1)[1].reshape(-1)
                return experts.argsort(stable=True) + experts * 3

        mod = Routing().eval().cuda()
        scores = torch.randn(shape).cuda()
        with self.assertLogs("torch_tensorrt.dynamo._compiler", logging.INFO) as logs:
            trt_mod, in_pytorch = self._compile(mod, [scores], **settings)
        self.assertIn(torch.ops.aten.sort.stable, in_pytorch)
        self.assertIn(reason, "\n".join(logs.output))
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    def test_sort_outputs_keep_int64(self):
        # TensorRT holds topk indices and the order in int32, and these products need int64.
        class Routing(nn.Module):
            def forward(self, scores):
                experts = torch.topk(scores, 2, dim=-1)[1].reshape(-1)
                values, order = torch.sort(experts, stable=True)
                return values * 2**30, order * 2**30

        mod = Routing().eval().cuda()
        scores = torch.randn(64, 8).cuda()
        trt_mod, in_pytorch = self._compile(mod, [scores])
        self.assertEqual(in_pytorch, [])
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("key_values", 16384, {}, r"16384 values, more than 8192"),
            # 128 * 4096 counts need up to 8 MiB of workspace.
            ("workspace", 4096, {"workspace_size": 2**22}, r"workspace_size=4194304"),
        ]
    )
    def test_engine_past_a_cap(self, _, num_key_values, settings, error):
        # The validator checked the 4 key values in the meta. The engine's argmax gives more, so
        # the converter checks the caps again with them.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.argmax(-1).argsort(stable=True)

        scores = torch.randn(64, num_key_values).cuda()
        with mock.patch(
            "torch_tensorrt.dynamo.lowering.passes.annotate_sort_num_keys._num_index_values",
            return_value=4,
        ):
            with self.assertRaisesRegex(
                Exception, error + r".*torch\.ops\.aten\.sort\.stable"
            ):
                self._compile(Routing().eval().cuda(), [scores], **settings)

    def test_counts_past_the_workspace(self):
        # Top-8 of 256 experts for 8192 tokens gives 2**24 counts, for which the sort needed
        # about 96 MiB of workspace on H100. Past a workspace_size of 64 MiB, it runs in PyTorch,
        # so the engine still builds, and it leaves the workspace to the small sort next to it.
        class Routing(nn.Module):
            def forward(self, scores, small):
                return (
                    torch.topk(scores, 8)[1].reshape(-1).argsort(stable=True),
                    torch.topk(small, 2)[1].reshape(-1).argsort(stable=True),
                )

        mod = Routing().eval().cuda()
        # Distinct scores in each row, so topk picks the same experts as eager.
        inputs = [
            torch.rand(t, e).argsort(-1).float().cuda()
            for t, e in ((8192, 256), (64, 8))
        ]
        trt_mod, in_pytorch = self._compile(mod, inputs, workspace_size=2**26)
        self.assertEqual(in_pytorch.count(torch.ops.aten.sort.stable), 1)
        torch.testing.assert_close(trt_mod(*inputs), mod(*inputs), rtol=0, atol=0)

    def test_two_sorts_past_the_workspace(self):
        # TensorRT adds up the workspace of sorts that do not depend on each other: each of
        # these sorts of 2**21 counts needed 16 MiB on H100, and the 2 together just over 32 MiB.
        # So with 32 MiB both run in PyTorch. Sorts in sequence, as in mixture-of-experts
        # layers, count together too, so a small workspace_size keeps them in PyTorch as well.
        class Routing(nn.Module):
            def forward(self, scores):
                return tuple(
                    torch.topk(scores * i, 8)[1].reshape(-1).argsort(stable=True)
                    for i in (1, 2)
                )

        mod = Routing().eval().cuda()
        scores = torch.rand(1024, 256).argsort(-1).float().cuda()
        trt_mod, in_pytorch = self._compile(mod, [scores], workspace_size=2**25)
        self.assertEqual(in_pytorch.count(torch.ops.aten.sort.stable), 2)
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    def test_range_the_engine_cannot_confirm(self):
        # The keys are counted with the size of the TopK layer that makes them, so the build
        # fails when that layer cannot be found.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.argmax(-1).argsort(stable=True)

        with mock.patch(
            "torch_tensorrt.dynamo.conversion.impl.topk.index_source_size",
            return_value=None,
        ):
            with self.assertRaisesRegex(
                Exception,
                r"cannot be found, so the range.*torch\.ops\.aten\.sort\.stable",
            ):
                self._compile(Routing().eval().cuda(), [torch.randn(64, 8).cuda()])

    def test_input_wider_along_the_reduced_dim(self):
        # The keys are positions along the dim that argmax reduces, so their range is its
        # exported size. A wider Input is refused before the converter looks for that size.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.argmax(-1).argsort(stable=True)

        scores = torch.randn(4, 8).cuda()
        program = torch.export.export(Routing().eval().cuda(), (scores,))
        with self.assertRaisesRegex(
            Exception,
            r"range \[8, 16\], and the program allows \[8, 8\]\. Keep the Input shapes in "
            r"that range\.",
        ):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program,
                arg_inputs=[
                    Input(min_shape=(4, 8), opt_shape=(4, 8), max_shape=(4, 16))
                ],
                min_block_size=1,
            )

    def test_stale_shape_of_the_sorted_tensor(self):
        # A registered pass that gives the sort 3 rows, in a new module that the refresh does
        # not update, so the meta the validator reads still shows one row.
        @_aten_lowering_pass
        def more_rows(gm, settings):
            gm = copy.deepcopy(gm)
            sort = next(
                n for n in gm.graph.nodes if n.target is torch.ops.aten.sort.stable
            )
            data = sort.args[0]
            with gm.graph.inserting_before(sort):
                rows = gm.graph.call_function(
                    torch.ops.aten.expand.default,
                    (data, [3, data.meta["val"].shape[1]]),
                )
            rows.meta = dict(data.meta)
            sort.replace_input_with(data, rows)
            gm.recompile()
            return gm

        class Routing(nn.Module):
            def forward(self, scores):
                return torch.topk(scores, 4)[1].sort(stable=True)[1]

        scores = torch.randn(1, 8).cuda()
        try:
            with self.assertRaisesRegex(
                Exception,
                r"checked for the shape \(1, 4\) in its meta, but the engine gives it "
                r"\(3, 4\)\. To run the sort in PyTorch",
            ):
                self._compile(Routing().eval().cuda(), [scores])
        finally:
            _remove_lowering_pass(index=-1)

    @parameterized.expand(
        [
            (
                "wider_max_shape",
                Input(min_shape=(2, 8192), opt_shape=(4, 8192), max_shape=(2176, 8192)),
            ),
            ("wider_static_shape", Input(shape=(2176, 8192))),
        ]
    )
    def test_row_past_the_count_cap(self, _, spec):
        # The count cap was checked for the exported program's 2048 rows of 8192 key values.
        # The Input gives the engine 2176, past the cap.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.argmax(-1).argsort(stable=True)

        program = torch.export.export(
            Routing().eval().cuda(),
            (torch.randn(4, 8192).cuda(),),
            dynamic_shapes={"scores": {0: torch.export.Dim("tokens", min=2, max=2048)}},
        )
        with self.assertRaisesRegex(
            Exception, r"range \[\d+, 2176\], and the program allows \[1, 2048\]"
        ):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program, arg_inputs=[spec], min_block_size=1
            )

    def test_row_in_a_derived_dim_past_the_count_cap(self):
        # The row has b keys and the input has 2*b rows, so the Input shapes give no size for
        # b itself. Their 4352 rows give the engine rows of 2176 keys, past the cap.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.reshape(2, -1, 8192)[0].argmax(-1).argsort(stable=True)

        b = torch.export.Dim("b", min=2, max=2048)
        program = torch.export.export(
            Routing().eval().cuda(),
            (torch.randn(8, 8192).cuda(),),
            dynamic_shapes={"scores": {0: 2 * b}},
        )
        spec = Input(min_shape=(4, 8192), opt_shape=(8, 8192), max_shape=(4352, 8192))
        with self.assertRaisesRegex(
            Exception, r"range \[4, 4352\], and the program allows \[4, 4096\]"
        ):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program, arg_inputs=[spec], min_block_size=1
            )

    @parameterized.expand(
        [
            # The row has n - c keys, at most 2048 in the exported program. The Input shapes
            # give c up to 5000 and n up to 7000, so rows of up to 4952 keys.
            (
                "row_that_shortens_as_a_dim_grows",
                lambda x, s: s[x.shape[0] :].argmax(-1).argsort(stable=True),
                (2048, 3000),
                (3001, 4096),
                [(2048,), (2050,), (5000,)],
                [(3001, 8192), (3500, 8192), (7000, 8192)],
                r"range \[2048, 5000\], and the program allows \[2048, 3000\]",
            ),
            # An Input min of 1000 for c, below its exported min, gives rows of up to
            # 4096 - 1000 keys.
            (
                "row_that_grows_as_a_dim_shrinks",
                lambda x, s: s[x.shape[0] :].argmax(-1).argsort(stable=True),
                (2048, 3000),
                (3001, 4096),
                [(1000,), (2050,), (3000,)],
                [(3001, 8192), (3500, 8192), (4096, 8192)],
                r"dim 0 of x the range \[1000, 3000\], and the program allows \[2048, 3000\]",
            ),
            # A static dim of 2 widened to 4 doubles the row of 2*b keys.
            (
                "wider_static_dim",
                lambda x, s: s.argmax(-1).reshape(-1).sort(stable=True)[1],
                (2, 1024),
                1,
                [(2,), (8,), (1024,)],
                [(2, 2, 8192), (8, 2, 8192), (1024, 4, 8192)],
                r"range \[2, 4\], and the program allows \[2, 2\]",
            ),
        ]
    )
    def test_input_outside_the_export(
        self, _, keys, x_range, s_dim, x_shapes, s_shapes, error
    ):
        # s_dim is the range of its own dim, or the factor of x's dim.
        class Routing(nn.Module):
            def forward(self, x, s):
                return keys(x, s), x + 1

        x_dim = torch.export.Dim("x_dim", min=x_range[0], max=x_range[1])
        if isinstance(s_dim, int):
            s_dim = s_dim * x_dim
        else:
            s_dim = torch.export.Dim("s_dim", min=s_dim[0], max=s_dim[1])
        program = torch.export.export(
            Routing().eval().cuda(),
            (torch.randn(*x_shapes[1]).cuda(), torch.randn(*s_shapes[1]).cuda()),
            dynamic_shapes={"x": {0: x_dim}, "s": {0: s_dim}},
        )
        specs = [
            Input(min_shape=low, opt_shape=opt, max_shape=high)
            for low, opt, high in (x_shapes, s_shapes)
        ]
        with self.assertRaisesRegex(Exception, error):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program, arg_inputs=specs, min_block_size=1
            )

    def test_input_of_another_rank(self):
        # A third dim of 64 makes the row 8192 times longer than the validator checked. The
        # range check compares the dims one by one, so it compares the ranks first.
        class Routing(nn.Module):
            def forward(self, s):
                return s.argmax(-1).reshape(-1).sort(stable=True)[1]

        program = torch.export.export(
            Routing().eval().cuda(),
            (torch.randn(8, 8192).cuda(),),
            dynamic_shapes={"s": {0: torch.export.Dim("rows", min=2, max=1024)}},
        )
        spec = Input(
            min_shape=(2, 8192, 64), opt_shape=(8, 8192, 64), max_shape=(1024, 8192, 64)
        )
        with self.assertRaisesRegex(
            Exception, r"Input shape of s has 3 dims where the program has 2"
        ):
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program, arg_inputs=[spec], min_block_size=1
            )

    @parameterized.expand(
        [
            ("argmin", lambda s: s.argmin(-1)),
            ("select", lambda s: torch.topk(s, 2)[1][:, 1]),
            ("slice", lambda s: torch.topk(s, 2)[1].reshape(-1)[:100]),
            ("expand", lambda s: s.argmax(-1, keepdim=True).expand(64, 2).reshape(-1)),
            ("squeeze", lambda s: torch.topk(s, 1)[1].squeeze(-1)),
        ]
    )
    def test_key_chain(self, _, keys):
        # The converter follows the layers of these ops back to the TopK layer of the keys.
        class Routing(nn.Module):
            def forward(self, scores):
                return keys(scores).argsort(stable=True)

        mod = Routing().eval().cuda()
        scores = torch.randn(64, 8).cuda()
        trt_mod, in_pytorch = self._compile(mod, [scores])
        self.assertEqual(in_pytorch, [])
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("fast_partitioner", True),
            ("global_partitioner", False),
        ]
    )
    def test_order_read_by_a_later_engine(self, _, use_fast_partitioner):
        # The keys come from the graph input alone, so the add's engine would recompute the order
        # if it could, with a sort whose keys it does not make.
        class Routing(nn.Module):
            def forward(self, scores):
                experts = torch.topk(scores, 2, dim=-1)[1].reshape(-1)
                order = experts.argsort(stable=True)
                return order + order * 3

        mod = Routing().eval().cuda()
        scores = torch.randn(64, 8).cuda()
        trt_mod, in_pytorch = self._compile(
            mod,
            [scores],
            use_fast_partitioner=use_fast_partitioner,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )
        self.assertEqual(in_pytorch, [torch.ops.aten.mul.Tensor])
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    def test_two_sorts_one_split_from_its_keys(self):
        # Each sort is judged on its own: the argmax runs in PyTorch, so only its sort does too.
        class Routing(nn.Module):
            def forward(self, scores):
                experts = torch.topk(scores, 2, dim=-1)[1].reshape(-1)
                best = scores.argmax(-1)
                return experts.argsort(stable=True), best.argsort(stable=True)

        mod = Routing().eval().cuda()
        scores = torch.randn(64, 8).cuda()
        trt_mod, in_pytorch = self._compile(
            mod,
            [scores],
            use_fast_partitioner=False,
            torch_executed_ops={"torch.ops.aten.argmax.default"},
        )
        self.assertEqual(
            sorted(map(str, in_pytorch)),
            ["aten.argmax.default", "aten.sort.stable"],
        )
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    def test_torch_compile(self):
        # torch.compile lowers the graph on its own path, which must record the key range too.
        class Routing(nn.Module):
            def forward(self, scores):
                return torch.topk(scores, 2, dim=-1)[1].reshape(-1).argsort(stable=True)

        mod = Routing().eval().cuda()
        scores = torch.randn(64, 8).cuda()
        torch._dynamo.reset()
        with mock.patch(
            "torch_tensorrt.dynamo.conversion.impl.topk.counting_sort",
            wraps=counting_sort,
        ) as converted:
            trt_mod = torch_tensorrt.compile(
                mod,
                ir="torch_compile",
                inputs=[scores],
                min_block_size=1,
                # Otherwise a failed conversion runs the graph in PyTorch.
                pass_through_build_failures=True,
            )
            torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)
        self.assertEqual(converted.call_count, 1)
        torch._dynamo.reset()

    def test_weight_replaced_by_a_pass(self):
        # The new experts shift every expert id by 8 and keep the order. The meta still shows 8
        # experts, so the sort must count the 16 key values of the engine's TopK layer.
        class Routing(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Linear(32, 8)

            def forward(self, x):
                experts = torch.topk(self.router(x), 2, dim=-1)[1].reshape(-1)
                return experts.argsort(stable=True)

        mod = Routing().eval()
        with torch.no_grad():
            mod.router.weight.copy_(torch.eye(8, 32))
            mod.router.bias.zero_()
        mod = mod.cuda()
        # Distinct whole-number scores stay exact in TF32, so topk picks the same experts as eager.
        x = torch.zeros(64, 32)
        x[:, :8] = torch.stack([torch.randperm(8) for _ in range(64)])
        x = x.cuda()
        _aten_lowering_pass(_add_experts)
        try:
            trt_mod, in_pytorch = self._compile(mod, [x])
        finally:
            _remove_lowering_pass(index=-1)
        self.assertEqual(in_pytorch, [])
        torch.testing.assert_close(trt_mod(x), mod(x), rtol=0, atol=0)

    def test_weight_replaced_by_a_pass_with_a_dynamic_topk_size(self):
        # After view(b * s, -1) the TopK size is dynamic in the engine, so the converter takes the
        # 8 key values of the meta, and the engine refuses the 16 the router has after the pass.
        class Routing(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Linear(32, 8)

            def forward(self, x):
                scores = self.router(x)
                scores = scores.view(scores.shape[0] * scores.shape[1], -1)
                return torch.topk(scores, 2)[1].reshape(-1).argsort(stable=True)

        spec = Input(min_shape=(1, 1, 32), opt_shape=(2, 16, 32), max_shape=(4, 32, 32))
        _aten_lowering_pass(_add_experts)
        try:
            with self.assertRaisesRegex(Exception, r"/sort: the TopK size is over 8"):
                self._compile(Routing().eval().cuda(), [spec])
        finally:
            _remove_lowering_pass(index=-1)

    def test_range_of_a_dynamic_topk_size_checked_at_run_time(self):
        # A recorded range of 8 for a TopK size that follows the input: an input with 8 experts
        # sorts exactly, and one with 9 is refused when the engine runs.
        class Routing(nn.Module):
            def forward(self, scores):
                return torch.topk(scores, 2)[1].reshape(-1).argsort(stable=True)

        mod = Routing().eval().cuda()
        spec = Input(min_shape=(1, 2), opt_shape=(4, 8), max_shape=(8, 32))
        with mock.patch(
            "torch_tensorrt.dynamo.lowering.passes.annotate_sort_num_keys._num_index_values",
            return_value=8,
        ):
            trt_mod, in_pytorch = self._compile(mod, [spec])
        self.assertEqual(in_pytorch, [])
        scores = torch.rand(4, 8).argsort(-1).float().cuda()
        torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)
        with self.assertRaises(Exception):
            trt_mod(torch.rand(3, 9).argsort(-1).float().cuda())

    def test_dynamic_length_at_tile_edges(self):
        # Argmax gives one key per token, so these lengths end just before, on and just after
        # the first tile boundary.
        class Routing(nn.Module):
            def forward(self, scores):
                return scores.argmax(-1).argsort(stable=True)

        mod = Routing().eval().cuda()
        inputs = [
            torch_tensorrt.Input(
                min_shape=(1, 8), opt_shape=(128, 8), max_shape=(300, 8)
            )
        ]
        trt_mod, in_pytorch = self._compile(mod, inputs)
        self.assertEqual(in_pytorch, [])
        for tokens in (127, 128, 129):
            scores = torch.randn(tokens, 8).cuda()
            torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("fast_partitioner", {}, False, False),
            ("global_partitioner", {"use_fast_partitioner": False}, False, False),
            # The keys flip for a descending sort, and the order goes back to rank 2.
            ("descending_column", {}, True, True),
        ]
    )
    def test_dynamic_length_at_every_size(self, _, settings, descending, column):
        class Routing(nn.Module):
            def forward(self, scores):
                experts = torch.topk(scores, 8, dim=-1)[1]
                if column:
                    return experts.reshape(-1, 1).argsort(
                        dim=0, stable=True, descending=descending
                    )
                return experts.reshape(-1).argsort(stable=True, descending=descending)

        mod = Routing().eval().cuda()
        inputs = [
            torch_tensorrt.Input(
                min_shape=(1, 128), opt_shape=(500, 128), max_shape=(1000, 128)
            )
        ]
        trt_mod, in_pytorch = self._compile(mod, inputs, **settings)
        self.assertEqual(in_pytorch, [])
        # One partial tile, whole tiles (4096 keys) and the largest size.
        for tokens in (1, 512, 1000):
            scores = torch.randn(tokens, 128).cuda()
            torch.testing.assert_close(trt_mod(scores), mod(scores), rtol=0, atol=0)

    @parameterized.expand(
        [
            # TensorRT cannot tell the size of the last dim after this reshape, so the converter
            # takes the range the lowering pass recorded.
            ("view", lambda x: x.view(x.shape[0] * x.shape[1], -1)),
            # The same model with that size static, which the converter reads from the TopK layer.
            ("flatten", lambda x: x.flatten(0, 1)),
        ]
    )
    def test_scores_of_dynamic_batch_and_sequence(self, _, rows):
        class Routing(nn.Module):
            def forward(self, x):
                return torch.topk(rows(x), 2)[1].reshape(-1).argsort(stable=True)

        mod = Routing().eval().cuda()
        spec = Input(min_shape=(1, 1, 16), opt_shape=(2, 32, 16), max_shape=(4, 64, 16))
        trt_mod, in_pytorch = self._compile(mod, [spec])
        self.assertEqual(in_pytorch, [])
        for batch, sequence in ((1, 1), (2, 32), (3, 17), (4, 64)):
            # Distinct scores in each row, so topk picks the same experts as eager.
            x = torch.rand(batch * sequence, 16).argsort(-1).float()
            x = x.reshape(batch, sequence, 16).cuda()
            torch.testing.assert_close(trt_mod(x), mod(x), rtol=0, atol=0)


if __name__ == "__main__":
    run_tests()
