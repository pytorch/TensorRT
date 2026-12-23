# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
import tempfile
import unittest

import tensorrt as trt
import torch
import torch_tensorrt
from parameterized import parameterized
from torch._higher_order_ops.scan import scan
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
)
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering import (
    get_decompositions,
    remove_alias_from_exported_program,
)
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import post_lowering
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.dynamo.utils import ATOL, RTOL

from ..testing_utilities import DECIMALS_OF_AGREEMENT, lower_graph_testing

# Ways code reaches aten.alias: called directly, from indexing, from a decomposition.
ALIASES = [
    ("alias", lambda t: torch.ops.aten.alias.default(t)),
    ("ellipsis", lambda t: t[...]),
    ("no_op_transpose", lambda t: t.transpose(1, 1)),
    ("detach", lambda t: t.detach()),
]


class TestLowering(TestCase):
    def test_lowering_inplace_op(self):
        class InPlace(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, y):
                x += 1
                x = torch.ops.aten.add_.Tensor(x, y)
                x = torch.ops.aten.relu_.default(x)
                return x

        # Operations expected to be included in the traced graph after decompositions
        expected_ops = {torch.ops.aten.add.Tensor, torch.ops.aten.relu.default}

        inputs = [
            torch.rand(
                5,
            ),
            torch.rand(
                5,
            ),
        ]

        fx_graph = torch.fx.symbolic_trace(InPlace())
        _, expected_ops_unseen = lower_graph_testing(
            fx_graph, inputs, expected_ops=expected_ops, min_block_size=2
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

    def test_lowering_alias_removed(self):
        class Alias(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                y = torch.ops.aten.alias.default(x) + 1
                return y

        # The remove_alias pass in post_lowering is expected to drop the alias
        unexpected_ops = {torch.ops.aten.alias.default}

        inputs = [
            torch.rand(
                5,
            ),
        ]

        fx_graph = torch.fx.symbolic_trace(Alias())
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph, inputs, unexpected_ops=unexpected_ops, min_block_size=1
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

    @parameterized.expand(ALIASES)
    def test_lowering_alias_written_in_place_torch_compile(self, _, make_alias):
        class AliasWrittenInPlace(torch.nn.Module):
            def forward(self, x):
                y = make_alias(x + 1)
                y[:, 0] = 0
                return y

        model = AliasWrittenInPlace().cuda()
        x = torch.rand(2, 3, device="cuda")
        # Selects the backend's aot_autograd path, where this write used to fail.
        compiled = torch.compile(
            model,
            backend="torch_tensorrt",
            options={
                "min_block_size": 1,
                "pass_through_build_failures": True,
                "use_distributed_mode_trace": True,
            },
        )

        torch.testing.assert_close(compiled(x), model(x))
        torch._dynamo.reset()

    @parameterized.expand(ALIASES)
    def test_lowering_alias_written_in_place(self, _, make_alias):
        class AliasWrittenInPlace(torch.nn.Module):
            def forward(self, x):
                y = make_alias(x + 1)
                y[:, 0] = 0
                return y

        class WrittenInPlace(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                y[:, 0] = 0
                return y

        def lower(model, x):
            exported = torch.export.export(model, (x,))
            decomposed = exported.run_decompositions(get_decompositions(False))
            lowered = remove_alias_from_exported_program(decomposed)
            # The output specs have to follow the edited graph.
            lowered.validate()
            return lowered.module()

        def targets(gm):
            return [
                node.target for node in gm.graph.nodes if node.op == "call_function"
            ]

        x = torch.rand(2, 3)
        lowered = lower(AliasWrittenInPlace(), x)

        self.assertEqual(targets(lowered), targets(lower(WrittenInPlace(), x)))
        torch.testing.assert_close(lowered(x), AliasWrittenInPlace()(x), rtol=0, atol=0)

    @parameterized.expand(ALIASES)
    def test_lowering_input_written_through_returned_alias(self, _, make_alias):
        class InputWrittenThroughAlias(torch.nn.Module):
            def forward(self, x):
                return make_alias(x).add_(1)

        x = torch.rand(2, 3, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(InputWrittenThroughAlias(), (x.clone(),)),
            inputs=[x.clone()],
            min_block_size=1,
        )
        x_eager, x_trt = x.clone(), x.clone()

        torch.testing.assert_close(compiled(x_trt), InputWrittenThroughAlias()(x_eager))
        torch.testing.assert_close(x_trt, x_eager)

    @parameterized.expand(ALIASES)
    def test_lowering_alias_in_cond_branch(self, _, make_alias):
        class AliasInCondBranch(torch.nn.Module):
            def forward(self, x):
                return torch.cond(
                    x.sum() > 0, lambda t: make_alias(t) + 1, lambda t: t - 1, (x,)
                )

        x = torch.rand(2, 3, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(AliasInCondBranch(), (x,)),
            inputs=[x],
            min_block_size=1,
        )
        segments = [name for name, _ in compiled.named_children()]

        # An alias left in a branch has no converter, so the cond would run in PyTorch.
        self.assertFalse(
            any("_run_on_gpu" in segment for segment in segments),
            msg=f"segments: {segments}",
        )
        for value in (x, -x):
            torch.testing.assert_close(compiled(value), AliasInCondBranch()(value))

    def test_lowering_rsqrt(self):
        class Rsqrt(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                y = torch.ops.aten.rsqrt.default(x)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.sqrt.default, torch.ops.aten.div.Tensor}
        unexpected_ops = {
            torch.ops.aten.rsqrt.default,
            torch.ops.aten.reciprocal.default,
        }

        inputs = [
            torch.randint(1, 10, (5,), dtype=torch.int32),
        ]

        fx_graph = torch.fx.symbolic_trace(Rsqrt())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

    def test_lowering_reciprocal(self):
        class Reciprocal(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                y = torch.ops.aten.reciprocal.default(x)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.div.Tensor}
        unexpected_ops = {torch.ops.aten.reciprocal.default}

        inputs = [
            torch.randn(
                5,
            ).cuda()
        ]

        fx_graph = torch.fx.symbolic_trace(Reciprocal())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Reciprocal TRT outputs don't match with the original model.",
        )

    def test_lowering_prims_var(self):
        class Var(torch.nn.Module):
            def forward(self, x):
                y = torch.var(x)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {
            torch.ops.aten.mean.dim,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.sum.dim_IntList,
            torch.ops.aten.div.Tensor,
        }
        unexpected_ops = {torch.ops.aten.var.default, torch.ops.prims.div.default}

        inputs = [
            torch.randn(
                5,
                10,
                1,
            ).cuda()
        ]

        fx_graph = torch.fx.symbolic_trace(Var())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Var TRT outputs don't match with the original model.",
        )

    def test_lowering_maxpool1d_functional(self):
        class MaxPool1d(torch.nn.Module):
            def forward(self, x):
                y = torch.nn.functional.max_pool1d(x, 3)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.max_pool2d.default}
        unexpected_ops = {
            torch.ops.aten.max_pool1d_with_indices.default,
            torch.ops.aten.max_pool2d_with_indices.default,
        }

        inputs = [torch.randn(4, 8, 27).cuda()]

        fx_graph = torch.fx.symbolic_trace(MaxPool1d())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"MaxPool1d TRT outputs don't match with the original model.",
        )

    def test_lowering_maxpool_2d_module(self):
        class MaxPool2d(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.maxpool = torch.nn.MaxPool2d((5, 3), stride=(2, 1))

            def forward(self, x):
                y = self.maxpool(x)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.max_pool2d.default}
        unexpected_ops = {torch.ops.aten.max_pool2d_with_indices.default}

        inputs = [torch.randn(1, 3, 25, 30).cuda()]

        fx_graph = torch.fx.symbolic_trace(MaxPool2d())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"MaxPool2d TRT outputs don't match with the original model.",
        )

    def test_lowering_maxpool_3d_module(self):
        class MaxPool3d(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.maxpool = torch.nn.MaxPool3d(3)

            def forward(self, x):
                y = self.maxpool(x)
                return y

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.max_pool3d.default}
        unexpected_ops = {torch.ops.aten.max_pool3d_with_indices.default}

        inputs = [torch.randn(4, 8, 27, 72, 96).cuda()]

        fx_graph = torch.fx.symbolic_trace(MaxPool3d())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"MaxPool3d TRT outputs don't match with the original model.",
        )

    def test_lowering_full_like_module(self):
        class FullLike(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                c = torch.ops.aten.add(x, x)
                y = torch.ops.aten.full_like.default(c, 2)
                d = y + c
                return d

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.add.Tensor}
        unexpected_ops = {torch.ops.aten.full_like.default}

        inputs = [torch.randn(3, 3, dtype=torch.float32).cuda()]

        fx_graph = torch.fx.symbolic_trace(FullLike())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"FullLike TRT outputs don't match with the original model.",
        )

    def test_lowering_full_like_to_full_dynamic_module(self):
        class FullLike(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                c = torch.ops.aten.add(x, x)
                y = torch.ops.aten.full_like.default(c, 2)
                d = y + c
                return d

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.add.Tensor}
        unexpected_ops = {torch.ops.aten.full_like.default}

        inputs = [torch.randn(3, 3, dtype=torch.float32).cuda()]
        torch._dynamo.mark_dynamic(inputs[0], 0, min=1, max=3)
        fx_graph = torch.fx.symbolic_trace(FullLike())

        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"FullLike TRT outputs don't match with the original model.",
        )

    def test_lowering_empty_like_module(self):
        class emptyLike(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                c = torch.ops.aten.add(x, x)
                y = torch.ops.aten.empty_like.default(c)
                d = y + c
                return d

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.add.Tensor}
        unexpected_ops = {
            torch.ops.aten.empty_like.default,
            torch.ops.aten.empty_permuted.default,
        }

        inputs = [torch.zeros(3, 2).cuda()]

        fx_graph = torch.fx.symbolic_trace(emptyLike())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        optimized_model_results_shape = optimized_model_results.size()
        torch_model_results_shape = torch_model_results.size()

        self.assertEqual(
            optimized_model_results_shape,
            torch_model_results_shape,
            f"The optimized model results shape and torch model results shape should be equal in empty_like",
        )

    def test_lowering_slice_scatter_dimOne_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, start=None, end=None, step=1):
                y = torch.ops.aten.slice_scatter(x, src, dim, start, end, step)
                return y

        # slice_scatter is no longer decomposed — the converter handles it
        # directly (emits IKVCacheUpdateLayer when KV-eligible, a concatenation
        # or a scatter otherwise). select_scatter is still decomposed via
        # slice_scatter.
        expected_ops = {torch.ops.aten.slice_scatter.default}
        unexpected_ops = {torch.ops.aten.select_scatter}

        inputs = [torch.zeros(8, 8).cuda(), torch.ones(8, 2).cuda(), 1, 6, None, 1]

        fx_graph = torch.fx.symbolic_trace(sliceScatter())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Slice_scatter TRT outputs don't match with the original model.",
        )

    def test_lowering_slice_scatter_dimZero_StepTwo_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, start, end, step):
                y = torch.ops.aten.slice_scatter.default(x, src, dim, start, end, step)
                return y

        # slice_scatter is no longer decomposed — survives to the converter.
        expected_ops = {torch.ops.aten.slice_scatter.default}
        unexpected_ops: set = set()

        inputs = [torch.zeros(8, 8).cuda(), torch.ones(2, 8).cuda(), 0, 2, 6, 2]

        fx_graph = torch.fx.symbolic_trace(sliceScatter())

        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Slice_scatter TRT outputs don't match with the original model.",
        )

    def test_lowering_slice_scatter_dimOne_3d_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, start, end, step):
                y = torch.ops.aten.slice_scatter.default(x, src, dim, start, end, step)
                return y

        # slice_scatter is no longer decomposed — survives to the converter.
        expected_ops = {torch.ops.aten.slice_scatter.default}
        unexpected_ops: set = set()

        inputs = [
            torch.zeros(8, 8, 8).cuda(),
            torch.ones(8, 2, 8).cuda(),
            1,
            6,
            None,
            1,
        ]

        fx_graph = torch.fx.symbolic_trace(sliceScatter())

        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Slice_scatter TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            # PatchTST trims its context to whole patches, then unfolds
            ("patches_of_a_slice", lambda x: x[:, 8:, :].unfold(-2, 12, 12)),
            ("overlapping_windows", lambda x: x.unfold(1, 16, 8)),
        ]
    )
    def test_lowering_unfold_dynamic_batch(self, _, unfold):
        class Unfold(torch.nn.Module):
            def forward(self, x):
                return unfold(x)

        batch = torch.export.Dim("batch", min=1, max=4)
        exported_program = torch.export.export(
            Unfold(), (torch.randn(2, 512, 7).cuda(),), dynamic_shapes=({0: batch},)
        )
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            [
                torch_tensorrt.Input(
                    min_shape=(1, 512, 7), opt_shape=(2, 512, 7), max_shape=(4, 512, 7)
                )
            ],
            min_block_size=1,
        )
        x = torch.randn(3, 512, 7).cuda()
        torch.testing.assert_close(trt_model(x), Unfold()(x), rtol=RTOL, atol=ATOL)

    def test_lowering_unfold_gathers_with_int32_index(self):
        class Unfold(torch.nn.Module):
            def forward(self, x):
                return x.unfold(0, 400, 160)

        x = torch.randn(16000).cuda()
        exported_program = torch.export.export(Unfold(), (x,))
        lowered = exported_program.run_decompositions(get_decompositions(False))
        index_dtypes = [
            node.args[2].meta["val"].dtype
            for node in lowered.graph.nodes
            if node.target == torch.ops.aten.index_select.default
        ]
        self.assertEqual(index_dtypes, [torch.int32])

        trt_model = torch_tensorrt.dynamo.compile(
            exported_program, [x], min_block_size=1
        )
        torch.testing.assert_close(trt_model(x), Unfold()(x), rtol=RTOL, atol=ATOL)

    def test_lowering_slice_scatter_dynamic_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src):
                y = torch.ops.aten.slice_scatter(x, src, 1, 6, None, 1)
                return y

        dim1 = torch.export.Dim("dim1", min=8, max=10)
        dynamic_shapes = {
            "x": [torch.export.Dim.STATIC, dim1],
            "src": [torch.export.Dim.STATIC, None],
        }
        inputs = (torch.zeros(8, 8).cuda(), torch.ones(8, 2).cuda())
        exported_program = torch.export.export(
            sliceScatter(), tuple(inputs), dynamic_shapes=dynamic_shapes
        )
        fx_graph = exported_program.module()
        inputs = [
            torch_tensorrt.Input(
                min_shape=[8, 8], opt_shape=[8, 10], max_shape=[8, 10]
            ),
            torch_tensorrt.Input(min_shape=[8, 2], opt_shape=[8, 2], max_shape=[8, 2]),
        ]
        torch._dynamo.reset()
        trt_model = torch_tensorrt.dynamo.compile(exported_program, inputs)
        inputs = (torch.zeros(8, 8).cuda(), torch.ones(8, 2).cuda())
        torch.testing.assert_close(
            trt_model(*inputs), fx_graph(*inputs), rtol=RTOL, atol=ATOL
        )

    def test_lowering_slice_scatter_dynamic_symint_start_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src):
                # `start` is symbolic under torch.export dynamic shape tracing.
                start = x.shape[1] - src.shape[1]
                return torch.ops.aten.slice_scatter.default(x, src, 1, start, None, 1)

        dim1 = torch.export.Dim("dim1", min=8, max=10)
        dynamic_shapes = {
            "x": [torch.export.Dim.STATIC, dim1],
            "src": [torch.export.Dim.STATIC, torch.export.Dim.STATIC],
        }
        example_inputs = (torch.zeros(8, 8).cuda(), torch.ones(8, 2).cuda())
        exported_program = torch.export.export(
            sliceScatter(), tuple(example_inputs), dynamic_shapes=dynamic_shapes
        )
        fx_graph = exported_program.module()

        lowered_graph = post_lowering(fx_graph, CompilationSettings())
        lowered_ops = {
            node.target
            for node in lowered_graph.graph.nodes
            if node.op == "call_function"
        }
        self.assertNotIn(
            torch.ops.aten.slice_scatter.default,
            lowered_ops,
        )
        self.assertIn(
            torch.ops.aten.scatter.src,
            lowered_ops,
        )

        torch._dynamo.reset()

        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            [
                torch_tensorrt.Input(
                    min_shape=[8, 8], opt_shape=[8, 9], max_shape=[8, 10]
                ),
                torch_tensorrt.Input(
                    min_shape=[8, 2], opt_shape=[8, 2], max_shape=[8, 2]
                ),
            ],
        )
        inputs = (torch.zeros(8, 10).cuda(), torch.ones(8, 2).cuda())
        torch.testing.assert_close(
            trt_model(*inputs), fx_graph(*inputs), rtol=RTOL, atol=ATOL
        )

    def test_lowering_slice_scatter_dynamic_symint_end_module(self):
        class sliceScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x):
                # `end` is symbolic under torch.export dynamic shape tracing.
                end = x.shape[1] - 1
                src = torch.zeros_like(x[:, 1:-1])
                return torch.ops.aten.slice_scatter.default(x, src, 1, 1, end, 1)

        dim1 = torch.export.Dim("dim1", min=8, max=10)
        dynamic_shapes = {
            "x": [torch.export.Dim.STATIC, dim1],
        }
        example_inputs = (torch.zeros(8, 8).cuda(),)
        exported_program = torch.export.export(
            sliceScatter(), tuple(example_inputs), dynamic_shapes=dynamic_shapes
        )
        fx_graph = exported_program.module()

        lowered_graph = post_lowering(fx_graph, CompilationSettings())
        lowered_ops = {
            node.target
            for node in lowered_graph.graph.nodes
            if node.op == "call_function"
        }
        self.assertNotIn(
            torch.ops.aten.slice_scatter.default,
            lowered_ops,
        )
        self.assertIn(
            torch.ops.aten.scatter.src,
            lowered_ops,
        )

        torch._dynamo.reset()

        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            [
                torch_tensorrt.Input(
                    min_shape=[8, 8], opt_shape=[8, 9], max_shape=[8, 10]
                )
            ],
        )
        inputs = (torch.rand(8, 10).cuda(),)
        torch.testing.assert_close(
            trt_model(*inputs), fx_graph(*inputs), rtol=RTOL, atol=ATOL
        )

    def test_lowering_select_scatter_dimZero_module(self):
        class selectScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, index):
                y = torch.ops.aten.select_scatter.default(x, src, dim, index)
                return y

        # select_scatter is still decomposed (to slice_scatter via the
        # Torch-TRT decomposition); slice_scatter is no longer decomposed
        # further and survives to the converter.
        expected_ops = {
            torch.ops.aten.slice_scatter.default,
            torch.ops.aten.unsqueeze.default,
        }
        unexpected_ops = {torch.ops.aten.select_scatter.default}

        inputs = [torch.zeros(2, 2).cuda(), torch.ones(2).cuda(), 0, 0]

        fx_graph = torch.fx.symbolic_trace(selectScatter())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Select_scatter TRT outputs don't match with the original model.",
        )

    def test_lowering_select_scatter_dimOne_module(self):
        class selectScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, index):
                y = torch.ops.aten.select_scatter.default(x, src, dim, index)
                return y

        # select_scatter is still decomposed (to slice_scatter via the
        # Torch-TRT decomposition); slice_scatter is no longer decomposed
        # further and survives to the converter.
        expected_ops = {
            torch.ops.aten.slice_scatter.default,
            torch.ops.aten.unsqueeze.default,
        }
        unexpected_ops = {torch.ops.aten.select_scatter.default}

        inputs = [torch.zeros(2, 2).cuda(), torch.ones(2).cuda(), 1, 0]

        fx_graph = torch.fx.symbolic_trace(selectScatter())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Select_scatter TRT outputs don't match with the original model.",
        )

    def test_lowering_select_scatter_multidimension_module(self):
        class selectScatter(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)

            def forward(self, x, src, dim, index):
                y = torch.ops.aten.select_scatter.default(x, src, dim, index)
                return y

        # select_scatter is still decomposed (to slice_scatter via the
        # Torch-TRT decomposition); slice_scatter is no longer decomposed
        # further and survives to the converter.
        expected_ops = {
            torch.ops.aten.slice_scatter.default,
            torch.ops.aten.unsqueeze.default,
        }
        unexpected_ops = {torch.ops.aten.select_scatter.default}

        inputs = [torch.zeros(2, 3, 4).cuda(), torch.ones(2, 4).cuda(), 1, 0]

        fx_graph = torch.fx.symbolic_trace(selectScatter())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Select_scatter TRT outputs don't match with the original model.",
        )

    empty_ops = [
        (
            "empty_stride_one_dimension_firstcase",
            [5, 5],
            [1, 2],
            None,
        ),
        (
            "empty_stride_two_dimension_secondcase",
            [5, 5],
            [2, 2],
            None,
        ),
        (
            "empty_three_dimension",
            [8, 8, 8],
            [1, 2, 3],
            torch.int32,
        ),
    ]

    @parameterized.expand(
        [(empty_op[0], empty_op[1], empty_op[2], empty_op[3]) for empty_op in empty_ops]
    )
    def test_empty_stride(self, _, shape_or_input, stride, data_type):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                # The add operation is added otherwise it returns an empty graph post lowering passes
                add_tensor = torch.ops.aten.add(input[0], input[0])
                shape_or_input[0] = input[0].shape[0]
                empty_strided = torch.ops.aten.empty_strided.default(
                    shape_or_input, stride, dtype=data_type
                )
                add_tensor = empty_strided.cuda() + add_tensor
                return add_tensor

        # Operations expected to be included in the traced graph after decompositions
        unexpected_ops = {
            torch.ops.aten.empty_strided.default,
            torch.ops.aten.empty_permuted.default,
        }
        expected_ops = {torch.ops.aten.add.Tensor}

        input = [torch.randint(1, 3, shape_or_input, dtype=torch.int32).cuda()]
        inputs = [input]

        fx_graph = torch.fx.symbolic_trace(TestModule())

        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=2,
        )

        torch._dynamo.reset()

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        self.assertEqual(
            optimized_model_results.shape,
            torch_model_results.shape,
            f"The optimized model results shape and torch model results shape should be equal in empty_stride",
        )

    def test_empty_strided_keeps_device(self):
        class Scan(torch.nn.Module):
            """Functionalizing a scan makes its outputs with empty_strided on the inputs' device."""

            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 4)

            def forward(self, x, xs):
                def step(carry, row):
                    return carry + self.proj(carry) * row, ()

                return scan(step, x, xs)[0]

        exported = torch.export.export(
            Scan().eval(), (torch.randn(2, 4), torch.randn(3, 2, 4))
        )
        lowered = exported.run_decompositions(get_decompositions(False))
        self.assertEqual(
            lowered.module()(torch.randn(2, 4), torch.randn(3, 2, 4)).device.type,
            "cpu",
        )

    def test_scatter_add_symbolic_extent_is_declined(self):
        scatter_add = torch.ops.aten.scatter_add.default

        class ScatterAdd(torch.nn.Module):
            def forward(self, base, index, src):
                return scatter_add(base, 0, index, src)

        class MixedScatterAdd(torch.nn.Module):
            def forward(self, base, index, src, static_index):
                return scatter_add(base, 0, index, src), scatter_add(
                    base, 0, static_index, src
                )

        def count_scatter_add(program):
            return sum(
                node.target == scatter_add for node in program.graph_module.graph.nodes
            )

        base = torch.zeros((16, 8))
        index = torch.zeros((4, 8), dtype=torch.int64)
        src = torch.ones((16, 8))
        index_rows = torch.export.Dim("index_rows", min=1, max=16)
        decompositions = get_decompositions()
        self.assertIn(scatter_add, decompositions)

        # The decomposition loops over index, so only its extent matters. A
        # symbolic extent declines, leaving the op for partitioning to fall back
        # to Torch, with the table passed through unfiltered.
        dynamic_export = torch.export.export(
            ScatterAdd().eval(),
            (base, index, src),
            dynamic_shapes={"base": {}, "index": {0: index_rows}, "src": {}},
        )
        self.assertEqual(
            count_scatter_add(dynamic_export.run_decompositions(decompositions)), 1
        )

        # A static extent still decomposes.
        static_export = torch.export.export(ScatterAdd().eval(), (base, index, src))
        self.assertEqual(
            count_scatter_add(static_export.run_decompositions(decompositions)), 0
        )

        # The decline is per call, so a static scatter_add in the same graph
        # as a dynamic one is still decomposed.
        mixed_export = torch.export.export(
            MixedScatterAdd().eval(),
            (base, index, src, index.clone()),
            dynamic_shapes={
                "base": {},
                "index": {0: index_rows},
                "src": {},
                "static_index": {},
            },
        )
        self.assertEqual(count_scatter_add(mixed_export), 2)
        self.assertEqual(
            count_scatter_add(mixed_export.run_decompositions(decompositions)), 1
        )

    @parameterized.expand(
        [
            ("rule_enabled", (), 1, "input", True),
            ("rule_disabled", {"scatter_add_positions"}, 1, "input", False),
            ("decomposed_twice", (), 2, "input", True),
            ("constant_src_folds", (), 1, "ones", False),
            ("random_src", (), 1, "randint", True),
            # Constant src that constant folding still leaves in the graph.
            ("attention_mask_src", (), 1, "attention_mask_arange", True),
            ("returned_src_view", (), 1, "returned_view", True),
        ]
    )
    def test_scatter_add_constant_index_positions_not_folded(
        self,
        _,
        disabled_constant_fold_exclusions,
        decompositions_runs,
        src_kind,
        positions_kept,
    ):
        class ConstantIndexScatterAdd(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("index", torch.randint(0, 64, (16, 8)))

            def forward(self, input, src):
                if src_kind == "ones":
                    src = torch.ones_like(self.index)
                elif src_kind == "randint":
                    src = torch.randint_like(self.index, 5)
                elif src_kind == "attention_mask_arange":
                    sequence = torch.arange(8, device=input.device)
                    src = sequence.expand_as(self.index)
                elif src_kind == "returned_view":
                    src = self.index.t().t()
                result = input.scatter_add(0, self.index, src)
                if src_kind == "attention_mask_arange":
                    # The attention comes after the scatter_add positions in the graph.
                    mask = sequence.unsqueeze(0) <= sequence.unsqueeze(1)
                    query = input[:8].float().view(1, 1, 8, 8)
                    attention = torch.ops.aten.scaled_dot_product_attention.default(
                        query, query, query, mask
                    )
                    return result, attention
                if src_kind == "returned_view":
                    return result, src
                return result

        exported = torch.export.export(
            ConstantIndexScatterAdd().cuda(),
            (
                torch.zeros(64, 8, dtype=torch.int64).cuda(),
                torch.ones(16, 8, dtype=torch.int64).cuda(),
            ),
        )
        for _ in range(decompositions_runs):
            exported = exported.run_decompositions(get_decompositions())
        gm = post_lowering(
            exported.module(),
            CompilationSettings(
                disabled_constant_fold_exclusions=disabled_constant_fold_exclusions
            ),
        )
        has_positions = any(
            getattr(node.target, "overloadpacket", None) is torch.ops.aten.arange
            and node.meta["val"].shape == (64,)
            for node in gm.graph.nodes
        )
        self.assertEqual(has_positions, positions_kept)

    def test_scatter_add_large_comparison_keeps_loop(self):
        class ScatterAdd(torch.nn.Module):
            def forward(self, input, index, src):
                return input.scatter_add(0, index, src)

        def lowered_targets(updates):
            inputs = (
                torch.zeros(2**20, dtype=torch.int64),
                torch.zeros(updates, dtype=torch.int64),
                # src longer than index also exercises the loop above the bound.
                torch.ones(updates + 1, dtype=torch.int64),
            )
            exported = torch.export.export(ScatterAdd(), inputs)
            lowered = exported.run_decompositions(get_decompositions())
            return {node.target for node in lowered.graph.nodes}

        self.assertNotIn(torch.ops.aten.scatter.src, lowered_targets(64))
        self.assertIn(torch.ops.aten.scatter.src, lowered_targets(128))

    @parameterized.expand(
        [
            (
                "scatter_add_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {torch.ops.aten.add.Tensor},
            ),
            (
                "scatter_add_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {torch.ops.aten.add.Tensor},
            ),
            (
                "scatter_add_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                },
            ),
            (
                "scatter_add_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                },
            ),
            (
                "scatter_add_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1], [3, 2, 1, 2]]).cuda(),
                torch.tensor(
                    [[1, 2, 3, 1], [5, 6, 5, 5], [2, 4, 3, 2]], dtype=torch.float32
                ).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                },
            ),
            (
                "scatter_add_zero_dim_src_larger_than_index",
                0,
                torch.tensor([[0, 1, 2, 0], [2, 2, 0, 1]]).cuda(),
                torch.tensor(
                    [[1, 2, 3, 4, 5], [6, 2**40, 8, 9, 10], [11, 12, 13, 14, 15]],
                    dtype=torch.int64,
                ).cuda(),
                {torch.ops.aten.add.Tensor},
            ),
        ]
    )
    def test_scatter_add(self, _, dim, index, src, expected_ops_param):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                return torch.ops.aten.scatter_add.default(input, dim, index, src)

        # Operations expected to be included in the traced graph after decompositions
        expected_ops = expected_ops_param
        unexpected_ops = {torch.ops.aten.scatter_add.default}
        if not src.is_floating_point():
            unexpected_ops.add(torch.ops.aten.scatter.src)

        # Nonzero, so cells without updates must keep their values.
        input = torch.arange(15).reshape(3, 5).to(src.dtype).cuda()
        inputs = [input]

        fx_graph = torch.fx.symbolic_trace(TestModule())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=2,
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following expected ops were not encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Scatter_add TRT outputs don't match with the original model.",
        )

    @parameterized.expand([("sum",), ("prod",), ("mean",), ("amax",), ("amin",)])
    def test_scatter_reduce_exclude_self(self, reduce):
        # Positions that receive values reduce over src only; the rest keep self
        from torch_tensorrt.dynamo.lowering._decompositions import (
            scatter_reduce_decomposition,
        )

        input = torch.randn(3, 5)
        index = torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]])
        src = torch.randn(2, 4)
        torch.testing.assert_close(
            scatter_reduce_decomposition(input, 1, index, src, reduce, False),
            torch.scatter_reduce(input, 1, index, src, reduce, include_self=False),
        )

    @parameterized.expand(
        [
            ("int64", torch.int64, [-(2**35), -(2**36), 123]),
            ("nan", torch.float32, [float("nan"), 8.0, 123.0]),
        ]
    )
    def test_scatter_reduce_exclude_self_repeated_index_and_extra_src(
        self, _, dtype, src
    ):
        class Model(torch.nn.Module):
            def forward(self, x, index, src):
                return torch.scatter_reduce(
                    x, 0, index, src, "amax", include_self=False
                )

        inputs = (
            torch.ones(3, device="cuda", dtype=dtype),
            torch.tensor([0, 0], device="cuda"),
            torch.tensor(src, device="cuda", dtype=dtype),
        )
        model = Model()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs), inputs, min_block_size=1
        )
        torch.testing.assert_close(compiled(*inputs), model(*inputs), equal_nan=True)

    @parameterized.expand([("amax",), ("amin",)])
    def test_scatter_reduce_exclude_self_propagates_first_nan(self, reduce):
        class Model(torch.nn.Module):
            def forward(self, x, index, src):
                return torch.scatter_reduce(
                    x, 0, index, src, reduce, include_self=False
                )

        model = Model()
        args = (
            torch.tensor([1.0, 2.0, 3.0], device="cuda"),
            torch.tensor([0, 1, 1], device="cuda"),
            torch.tensor([float("nan"), 5.0, float("nan")], device="cuda"),
        )
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(model, args),
            args,
            min_block_size=1,
            require_full_compilation=True,
        )
        torch.testing.assert_close(compiled(*args), model(*args), equal_nan=True)

    @parameterized.expand([("amax", float("-inf")), ("amin", float("inf"))])
    def test_scatter_reduce_exclude_self_with_infinity(self, reduce, infinity):
        class Model(torch.nn.Module):
            def forward(self, x, index, src):
                return torch.scatter_reduce(
                    x, 0, index, src, reduce, include_self=False
                )

        model = Model()
        # Row 0 gets only infinities, row 1 gets a finite value and an infinity,
        # and row 2 has no updates.
        args = (
            torch.tensor([1.0, 2.0, 3.0], device="cuda"),
            torch.tensor([0, 1, 0, 1], device="cuda"),
            torch.tensor([infinity, 7.0, infinity, infinity], device="cuda"),
        )
        ep = torch.export.export(model, args)
        compiled = torch_tensorrt.dynamo.compile(
            ep, args, min_block_size=1, require_full_compilation=True
        )
        torch.testing.assert_close(compiled(*args), model(*args))

    @parameterized.expand(
        [
            ############################sum###########################
            (
                "scatter_reduce_add_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {torch.ops.aten.add.Tensor},
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "sum",
            ),
            (
                "scatter_reduce_add_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {torch.ops.aten.add.Tensor, torch.ops.aten.scatter.src},
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "sum",
            ),
            (
                "scatter_reduce_add_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "sum",
            ),
            (
                "scatter_reduce_add_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "sum",
            ),
            (
                "scatter_reduce_add_one_dim_indexOne_constant_3D",
                1,
                torch.tensor(
                    [[[0, 1, 2, 0], [1, 2, 1, 1]], [[3, 2, 1, 2], [0, 1, 2, 0]]]
                ).cuda(),
                torch.tensor(
                    [[[1, 2, 3, 1], [5, 6, 5, 5]], [[2, 4, 3, 2], [1, 2, 3, 1]]],
                    dtype=torch.int32,
                ).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, 6, dtype=torch.int32).cuda(),
                "sum",
            ),
            ###########################prod###########################
            (
                "scatter_reduce_prod_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.ones(3, 5, dtype=torch.int32).cuda(),
                "prod",
            ),
            (
                "scatter_reduce_prod_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.ones(3, 5, dtype=torch.int32).cuda(),
                "prod",
            ),
            (
                "scatter_reduce_prod_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.ones(3, 5, dtype=torch.int32).cuda(),
                "prod",
            ),
            (
                "scatter_reduce_prod_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.ones(3, 5, dtype=torch.int32).cuda(),
                "prod",
            ),
            (
                "scatter_reduce_prod_one_dim_indexTwo_constant_3D",
                1,
                torch.tensor(
                    [[[0, 1, 2, 0], [1, 2, 1, 1]], [[3, 2, 1, 2], [0, 1, 2, 0]]]
                ).cuda(),
                torch.tensor(
                    [[[1, 2, 3, 1], [5, 6, 5, 5]], [[2, 4, 3, 2], [1, 2, 3, 1]]],
                    dtype=torch.int32,
                ).cuda(),
                {
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.scatter.src,
                },
                torch.ones(3, 5, 6, dtype=torch.int32).cuda(),
                "prod",
            ),
            # #############################mean###########################
            (
                "scatter_reduce_mean_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.div.Tensor_mode,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "mean",
            ),
            (
                "scatter_reduce_mean_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.div.Tensor_mode,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "mean",
            ),
            (
                "scatter_reduce_mean_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.div.Tensor_mode,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "mean",
            ),
            (
                "scatter_reduce_mean_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.div.Tensor_mode,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "mean",
            ),
            (
                "scatter_reduce_mean_one_dim_indexTwo_constant_3D",
                1,
                torch.tensor(
                    [[[0, 1, 2, 0], [1, 2, 1, 1]], [[3, 2, 1, 2], [0, 1, 2, 0]]]
                ).cuda(),
                torch.tensor(
                    [[[1, 2, 3, 1], [5, 6, 5, 5]], [[2, 4, 3, 2], [1, 2, 3, 1]]],
                    dtype=torch.int32,
                ).cuda(),
                {
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.div.Tensor_mode,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, 6, dtype=torch.int32).cuda(),
                "mean",
            ),
            # #############################amax###########################
            (
                "scatter_reduce_amax_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.maximum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amax",
            ),
            (
                "scatter_reduce_amax_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.maximum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amax",
            ),
            (
                "scatter_reduce_amax_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.maximum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amax",
            ),
            (
                "scatter_reduce_amax_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.maximum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amax",
            ),
            (
                "scatter_reduce_amax_one_dim_indexTwo_constant_3D",
                1,
                torch.tensor(
                    [[[0, 1, 2, 0], [1, 2, 1, 1]], [[3, 2, 1, 2], [0, 1, 2, 0]]]
                ).cuda(),
                torch.tensor(
                    [[[1, 2, 3, 1], [5, 6, 5, 5]], [[2, 4, 3, 2], [1, 2, 3, 1]]],
                    dtype=torch.int32,
                ).cuda(),
                {
                    torch.ops.aten.maximum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, 6, dtype=torch.int32).cuda(),
                "amax",
            ),
            # #############################amin###########################
            (
                "scatter_reduce_amin_zero_dim_indexOne_constant",
                0,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.minimum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amin",
            ),
            (
                "scatter_reduce_amin_zero_dim_indexTwo_constant",
                0,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.minimum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amin",
            ),
            (
                "scatter_reduce_amin_one_dim_indexOne_constant",
                1,
                torch.tensor([[0, 1, 2, 0]]).cuda(),
                torch.tensor([[1, 2, 3, 1]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.minimum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amin",
            ),
            (
                "scatter_reduce_amin_one_dim_indexTwo_constant",
                1,
                torch.tensor([[0, 1, 2, 0], [1, 2, 1, 1]]).cuda(),
                torch.tensor([[1, 2, 3, 1], [5, 6, 5, 5]], dtype=torch.int32).cuda(),
                {
                    torch.ops.aten.minimum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, dtype=torch.int32).cuda(),
                "amin",
            ),
            (
                "scatter_reduce_amin_one_dim_indexTwo_constant_3D",
                1,
                torch.tensor(
                    [[[0, 1, 2, 0], [1, 2, 1, 1]], [[3, 2, 1, 2], [0, 1, 2, 0]]]
                ).cuda(),
                torch.tensor(
                    [[[1, 2, 3, 1], [5, 6, 5, 5]], [[2, 4, 3, 2], [1, 2, 3, 1]]],
                    dtype=torch.int32,
                ).cuda(),
                {
                    torch.ops.aten.minimum.default,
                    torch.ops.aten.scatter.src,
                },
                torch.zeros(3, 5, 6, dtype=torch.int32).cuda(),
                "amin",
            ),
        ]
    )
    def test_scatter_reduce(
        self, _, dim, index, src, expected_ops_param, input_reduce_op, reduce_op_str
    ):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):
                return torch.ops.aten.scatter_reduce_.two(
                    input, dim, index, src, reduce=reduce_op_str
                )

        # Operations expected to be included in the traced graph after decompositions
        expected_ops = expected_ops_param
        unexpected_ops = {torch.ops.aten.scatter_reduce_.two}

        input = torch.zeros(3, 5, dtype=torch.int32).cuda()
        inputs = [input_reduce_op]

        fx_graph = torch.fx.symbolic_trace(TestModule())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following expected ops were not encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=3,
            truncate_double=True,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Scatter_reduce TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            (torch.float, False),
            (torch.half, False),
            (torch.half, True),
        ]
    )
    def test_lowering_log_softmax(self, dtype, half_to_float):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._log_softmax.default(x, 1, half_to_float)

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten._softmax.default, torch.ops.aten.log.default}
        unexpected_ops = {torch.ops.aten._log_softmax.default}

        inputs = [torch.randn(1, 3, 5, 7, dtype=dtype, device="cuda")]

        fx_graph = torch.fx.symbolic_trace(TestModule())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()
        assert torch.allclose(
            optimized_model_results, torch_model_results, atol=1e-3, rtol=1e-3
        )

    @parameterized.expand(
        [
            ((1, 3, 5), True),
            ((1, 3, 5), False),
            ((2, 4, 6, 8), True),
            ((2, 4, 6, 8), False),
            ((3, 6, 9, 12, 15), True),
            ((3, 6, 9, 12, 15), False),
        ]
    )
    def test_lowering_instance_norm(self, shape, use_input_stats):
        class TestModule(torch.nn.Module):
            def forward(self, input, weight, bias, running_mean=None, running_var=None):
                return torch.ops.aten.instance_norm.default(
                    input,
                    weight,
                    bias,
                    running_mean,
                    running_var,
                    use_input_stats,
                    0.1,
                    1e-05,
                    True,
                )

        # Operations expected to be removed in the traced graph after decompositions
        unexpected_ops = {torch.ops.aten.instance_norm.default}

        inputs = [
            torch.randn(shape, device="cuda"),
            torch.randn(shape[1], device="cuda"),
            torch.randn(shape[1], device="cuda"),
        ]
        if not use_input_stats:
            inputs += [
                torch.randn(shape[1], device="cuda"),
                torch.rand(shape[1], device="cuda"),
            ]

        fx_graph = torch.fx.symbolic_trace(TestModule())
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph, inputs, unexpected_ops=unexpected_ops, min_block_size=1
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph, "dynamo", inputs, min_block_size=1
        )
        optimized_model_results = optimized_model(*inputs).detach().cpu()
        torch_model_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(
            torch.max(torch.abs(optimized_model_results - torch_model_results))
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            "Instance_norm TRT outputs don't match with the original model.",
        )

    def test_lowering_view(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.view.default(x, [1, 3, -1])

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten._reshape_copy.default}
        unexpected_ops = {torch.ops.aten.view.default}

        inputs = [torch.randn(1, 3, 5, 7, device="cuda")]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program, inputs, min_block_size=1
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="View TRT outputs don't match with the original model.",
        )

    def test_lowering_scaled_dot_product_attention_fp32_acc(self):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    None,
                    0.0,
                    True,
                    enable_gqa=True,
                )

        inputs = (
            torch.randn(1, 14, 8, 64, dtype=torch.half, device="cuda"),
            torch.randn(1, 2, 8, 64, dtype=torch.half, device="cuda"),
            torch.randn(1, 2, 8, 64, dtype=torch.half, device="cuda"),
        )
        exported_program = torch.export.export(TestModule(), inputs)

        for use_fp32_acc, expected_matmul_dtype in (
            (False, torch.float16),
            (True, torch.float32),
        ):
            lowered = exported_program.run_decompositions(
                get_decompositions(
                    decompose_attention=True,
                    use_fp32_acc=use_fp32_acc,
                )
            )
            matmuls = [
                node
                for node in lowered.graph.nodes
                if node.op == "call_function"
                and node.target
                in {
                    torch.ops.aten.matmul.default,
                    torch.ops.aten.bmm.default,
                    torch.ops.aten.mm.default,
                }
            ]
            self.assertEqual(len(matmuls), 2)
            self.assertTrue(
                all(node.meta["val"].dtype == expected_matmul_dtype for node in matmuls)
            )
            self.assertEqual(lowered.module()(*inputs).dtype, torch.float16)

    def test_lowering_scaled_dot_product_attention_bool_mask_bias(self):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, attn_mask):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query, key, value, attn_mask
                )

        inputs = (
            torch.randn(1, 2, 8, 16, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 2, 8, 16, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 2, 8, 16, dtype=torch.bfloat16, device="cuda"),
            torch.ones(1, 1, 8, 8, dtype=torch.bool, device="cuda").tril(),
        )
        exported_program = torch.export.export(TestModule(), inputs)
        lowered = exported_program.run_decompositions(
            get_decompositions(decompose_attention=True)
        )

        full_nodes = [
            node
            for node in lowered.graph.nodes
            if node.op == "call_function" and node.target == torch.ops.aten.full.default
        ]
        self.assertEqual(len(full_nodes), 2)
        self.assertTrue(all(node.args[0] == [] for node in full_nodes))
        self.assertEqual(
            {node.args[1] for node in full_nodes},
            {0.0, float("-inf")},
        )
        self.assertTrue(
            all(node.meta["val"].dtype == torch.bfloat16 for node in full_nodes)
        )

        where_nodes = [
            node
            for node in lowered.graph.nodes
            if node.op == "call_function" and node.target == torch.ops.aten.where.self
        ]
        self.assertEqual(len(where_nodes), 1)
        self.assertEqual(where_nodes[0].meta["val"].dtype, torch.bfloat16)
        logical_not_nodes = [
            node
            for node in lowered.graph.nodes
            if node.op == "call_function"
            and node.target == torch.ops.aten.logical_not.default
        ]
        self.assertEqual(len(logical_not_nodes), 1)
        self.assertIs(where_nodes[0].args[0], logical_not_nodes[0])
        torch.testing.assert_close(
            lowered.module()(*inputs),
            exported_program.module()(*inputs),
            rtol=RTOL,
            atol=ATOL,
        )

    @parameterized.expand(
        [(32, 32, "broadcast"), (16, 32, "flat"), (32, 16, "broadcast")]
    )
    def test_lowering_scaled_dot_product_attention_shared_bool_mask(
        self, query_length, key_length, mask_layout
    ):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, padding_mask):
                row = torch.arange(query.shape[-2], device=query.device)[:, None]
                col = torch.arange(key.shape[-2], device=key.device)[None, :]
                mask = (row >= col) & padding_mask
                first = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, mask
                )
                return torch.nn.functional.scaled_dot_product_attention(
                    first, key, value, mask
                )

        torch.manual_seed(0)
        inputs = [
            torch.randn(2, 2, query_length, 64, dtype=torch.float16, device="cuda"),
            torch.randn(2, 2, key_length, 64, dtype=torch.float16, device="cuda"),
            torch.randn(2, 2, key_length, 64, dtype=torch.float16, device="cuda"),
        ]
        padding = torch.ones(key_length, dtype=torch.bool, device="cuda")
        padding[1::3] = False  # Keep the first key visible in every causal row.
        if mask_layout == "broadcast":
            padding = padding.view(1, 1, 1, -1).repeat(2, 1, 1, 1)
            padding[1, :, :, 2::3] = False
        inputs.append(padding)
        query_dim = torch.export.Dim("query_length", min=2, max=64)
        key_dim = torch.export.Dim("key_length", min=2, max=64)
        dynamic_shapes = (
            {2: query_dim},
            {2: key_dim},
            {2: key_dim},
            {padding.ndim - 1: key_dim},
        )
        model = TestModule().eval()
        exported = torch.export.export(
            model, tuple(inputs), dynamic_shapes=dynamic_shapes
        )
        lowered = exported.run_decompositions(
            get_decompositions(decompose_attention=True)
        )
        gm = post_lowering(lowered.module(), CompilationSettings())
        # Dynamic lengths exercise Fill without depending on the separate
        # static attention-mask constant-fold exclusion rule.
        self.assertEqual(
            sum(
                getattr(node.target, "overloadpacket", None) is torch.ops.aten.arange
                for node in gm.graph.nodes
            ),
            2,
        )
        where_nodes = [
            node for node in gm.graph.nodes if node.target == torch.ops.aten.where.self
        ]
        self.assertEqual(len(where_nodes), 2)
        self.assertIs(where_nodes[0].args[0].args[0], where_nodes[1].args[0].args[0])

        specs = []
        for tensor, dimensions in zip(inputs, dynamic_shapes):
            minimum, maximum = list(tensor.shape), list(tensor.shape)
            for dimension in dimensions:
                minimum[dimension], maximum[dimension] = 2, 64
            specs.append(
                torch_tensorrt.Input(
                    min_shape=tuple(minimum),
                    opt_shape=tuple(tensor.shape),
                    max_shape=tuple(maximum),
                    dtype=tensor.dtype,
                )
            )
        with tempfile.TemporaryDirectory() as directory:
            with torch_tensorrt.dynamo.Debugger(
                log_level="warning", logging_dir=directory
            ):
                compiled = torch_tensorrt.dynamo.compile(
                    exported,
                    inputs=specs,
                    min_block_size=1,
                    require_full_compilation=True,
                    decompose_attention=True,
                    cache_built_engines=False,
                    reuse_cached_engines=False,
                )
        with torch.inference_mode():
            torch.testing.assert_close(
                compiled(*inputs), model(*inputs), rtol=RTOL, atol=ATOL
            )
            # Reuse the engine at different lengths and with different padding.
            runtime_inputs = [
                inputs[0][:, :, :8].contiguous(),
                inputs[1][:, :, :12].contiguous(),
                inputs[2][:, :, :12].contiguous(),
                padding[..., :12].clone(),
            ]
            runtime_inputs[-1][..., 1:] = ~runtime_inputs[-1][..., 1:]
            torch.testing.assert_close(
                compiled(*runtime_inputs), model(*runtime_inputs), rtol=RTOL, atol=ATOL
            )

        # The detailed Myelin mask representation is specific to standard TRT
        # 11.5+ on GPUs with fused-attention support. Numerical checks run above
        # for every supported backend regardless of its selected tactics.
        if (
            not torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx
            and tuple(int(part) for part in trt.__version__.split(".")[:2]) >= (11, 5)
            and torch.cuda.get_device_capability()[0] >= 8
        ):
            engines = [
                module
                for module in compiled.modules()
                if isinstance(module, TorchTensorRTModule)
            ]
            self.assertEqual(len(engines), 1)
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(
                bytes(engines[0].serialized_engine)
            )
            context = engine.create_execution_context()
            for name, tensor in zip(engines[0].input_binding_names, inputs):
                self.assertTrue(context.set_input_shape(name, tuple(tensor.shape)))
            self.assertEqual(context.infer_shapes(), [])
            inspector = engine.create_engine_inspector()
            inspector.execution_context = context
            layers = json.loads(
                inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            )["Layers"]
            masks = {engines[0].input_binding_names[-1]}
            attention_masks = []
            for layer in layers:
                mask_inputs = [
                    tensor
                    for tensor in layer.get("Inputs", [])
                    if tensor["Name"] in masks
                ]
                if "_gemm_mha_v2" in layer.get("Name", "").lower():
                    self.assertEqual(len(mask_inputs), 1)
                    attention_masks.append(mask_inputs[0])
                elif mask_inputs:
                    masks.update(tensor["Name"] for tensor in layer.get("Outputs", []))
            self.assertEqual(len(attention_masks), 2)
            for mask in attention_masks:
                self.assertEqual(mask["Datatype"], "Bool")
                # A flat [S] mask broadcasts without an explicit query axis;
                # the [B, 1, 1, S] layout keeps its singleton query dimension.
                # Neither should become a dense L-by-S mask. Internal Myelin
                # dimensions may stay symbolic in the inspector.
                dimensions = mask["Dimensions"]
                self.assertEqual(len(dimensions), padding.ndim)
                self.assertEqual(dimensions[:-1], list(padding.shape[:-1]))
                self.assertIn(dimensions[-1], (-1, key_length))
            self.assertEqual(attention_masks[0]["Name"], attention_masks[1]["Name"])

    def test_lowering_scaled_dot_product_attention_causal_bias(self):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query, key, value, None, 0.0, True
                )

        inputs = (
            torch.randn(1, 2, 32, 64, dtype=torch.float16, device="cuda"),
            torch.randn(1, 2, 32, 64, dtype=torch.float16, device="cuda"),
            torch.randn(1, 2, 32, 64, dtype=torch.float16, device="cuda"),
        )
        exported_program = torch.export.export(TestModule(), inputs)
        serialized_engine = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                exported_program,
                inputs=inputs,
                min_block_size=1,
                decompose_attention=True,
            )
        )
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        inspector = engine.create_engine_inspector()
        engine_info = json.loads(
            inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        )
        layers = engine_info.get("Layers", [])
        layer_names = [
            layer if isinstance(layer, str) else layer.get("Name", "")
            for layer in layers
        ]
        self.assertTrue(
            any("mha" in name.lower() for name in layer_names),
            "No fused MHA layer found in the compiled causal-attention engine. "
            f"Layer names present: {layer_names}",
        )

        compiled = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs=inputs,
            min_block_size=1,
            decompose_attention=True,
        )
        torch.testing.assert_close(
            compiled(*inputs),
            exported_program.module()(*inputs),
            rtol=RTOL,
            atol=ATOL,
        )

    @parameterized.expand(
        [
            (True, False, None, False),
            (False, True, 0.123, True),
        ]
    )
    def test_lowering_scaled_dot_product_attention(
        self, attn, is_causal, scale, enable_gqa
    ):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, attn_mask=None):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    attn_mask,
                    0.0,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        # Operations expected to be removed in the traced graph after decompositions
        unexpected_ops = {torch.ops.aten.scaled_dot_product_attention.default}

        inputs = [
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
        ]
        if attn:
            inputs += [torch.rand(1, 3, 8, 8, dtype=torch.half, device="cuda")]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph,
            inputs,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
            decompose_attention=True,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs,
            min_block_size=1,
            decompose_attention=True,
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Scaled_dot_product_attention TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            (True, False, None, False),
            (False, True, 0.123, True),
        ]
    )
    def test_lowering_scaled_dot_product_attention_with_dynamic_shape(
        self, attn, is_causal, scale, enable_gqa
    ):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, attn_mask=None):
                return torch.ops.aten.scaled_dot_product_attention.default(
                    query,
                    key,
                    value,
                    attn_mask,
                    0.0,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        example_inputs = [
            torch.zeros(2, 2, 16, 32, dtype=torch.half, device="cuda"),
            torch.zeros(2, 2, 16, 32, dtype=torch.half, device="cuda"),
            torch.zeros(2, 2, 16, 32, dtype=torch.half, device="cuda"),
        ]
        if attn:
            example_inputs += [
                torch.zeros(2, 2, 16, 16, dtype=torch.half, device="cuda")
            ]

        dim0 = torch.export.Dim("dim0", min=2, max=4)
        dim1 = torch.export.Dim("dim1", min=2, max=8)
        _dim2 = torch.export.Dim("dim2", min=16 // 8, max=64 // 8)
        _dim3 = torch.export.Dim("dim3", min=32 // 8, max=128 // 8)
        dim2 = _dim2 * 8
        dim3 = _dim3 * 8

        dynamic_shapes = {
            "query": {0: dim0, 1: dim1, 2: dim2, 3: dim3},
            "key": {0: dim0, 1: dim1, 2: dim2, 3: dim3},
            "value": {0: dim0, 1: dim1, 2: dim2, 3: dim3},
        }
        if attn:
            dynamic_shapes["attn_mask"] = {0: dim0, 1: dim1, 2: dim2, 3: dim2}

        exported_program = torch.export.export(
            TestModule(), tuple(example_inputs), dynamic_shapes=dynamic_shapes
        )
        fx_graph = exported_program.module()

        inputs = [
            torch_tensorrt.Input(
                min_shape=(2, 2, 16, 32),
                opt_shape=(3, 4, 32, 64),
                max_shape=(4, 8, 64, 128),
                dtype=torch.half,
            ),
            torch_tensorrt.Input(
                min_shape=(2, 2, 16, 32),
                opt_shape=(3, 4, 32, 64),
                max_shape=(4, 8, 64, 128),
                dtype=torch.half,
            ),
            torch_tensorrt.Input(
                min_shape=(2, 2, 16, 32),
                opt_shape=(3, 4, 32, 64),
                max_shape=(4, 8, 64, 128),
                dtype=torch.half,
            ),
        ]
        if attn:
            inputs += [
                torch_tensorrt.Input(
                    min_shape=(2, 2, 16, 16),
                    opt_shape=(3, 4, 32, 32),
                    max_shape=(4, 8, 64, 64),
                    dtype=torch.half,
                )
            ]

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs,
            min_block_size=1,
            decompose_attention=True,
        )

        inputs = [
            torch.rand(4, 8, 64, 128, dtype=torch.half, device="cuda"),
            torch.rand(4, 8, 64, 128, dtype=torch.half, device="cuda"),
            torch.rand(4, 8, 64, 128, dtype=torch.half, device="cuda"),
        ]
        if attn:
            inputs += [torch.rand(4, 8, 64, 64, dtype=torch.half, device="cuda")]

        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Scaled_dot_product_attention_with_dynamic_shape TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            (False, None),
            (True, 0.123),
        ]
    )
    @unittest.skipUnless(
        PLATFORM_SUPPORTS_FLASH_ATTENTION, "Platform doesn't support Flash attention"
    )
    def test_lowering_scaled_dot_product_flash_attention(self, is_causal, scale):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value):
                return torch.ops.aten._scaled_dot_product_flash_attention.default(
                    query,
                    key,
                    value,
                    0.0,
                    is_causal,
                    False,
                    scale=scale,
                )[0]

        # Operations expected to be removed in the traced graph after decompositions
        unexpected_ops = {torch.ops.aten._scaled_dot_product_flash_attention.default}

        inputs = [
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
        ]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph,
            inputs,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
            decompose_attention=True,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs,
            min_block_size=1,
            decompose_attention=True,
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Scaled_dot_product_flash_attention TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            (True, False, None),
            (False, True, 0.123),
        ]
    )
    def test_lowering_scaled_dot_product_efficient_attention(
        self, attn, is_causal, scale
    ):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, attn_bias=None):
                return torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    query,
                    key,
                    value,
                    attn_bias,
                    False,
                    0.0,
                    is_causal,
                    scale=scale,
                )[0]

        # Operations expected to be removed in the traced graph after decompositions
        unexpected_ops = {
            torch.ops.aten._scaled_dot_product_efficient_attention.default
        }

        inputs = [
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
        ]
        if attn:
            inputs += [torch.rand(1, 3, 8, 8, dtype=torch.half, device="cuda")]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph,
            inputs,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
            decompose_attention=True,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs,
            min_block_size=1,
            decompose_attention=True,
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Scaled_dot_product_efficient_attention TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            (True, False, None),
            (False, True, 0.123),
        ]
    )
    @unittest.skipUnless(
        PLATFORM_SUPPORTS_CUDNN_ATTENTION, "Platform doesn't support cuDNN attention"
    )
    def test_lowering_scaled_dot_product_cudnn_attention(self, attn, is_causal, scale):
        class TestModule(torch.nn.Module):
            def forward(self, query, key, value, attn_bias=None):
                return torch.ops.aten._scaled_dot_product_cudnn_attention.default(
                    query,
                    key,
                    value,
                    attn_bias,
                    False,
                    0.0,
                    is_causal,
                    False,
                    scale=scale,
                )[0]

        # Operations expected to be removed in the traced graph after decompositions
        unexpected_ops = {torch.ops.aten._scaled_dot_product_cudnn_attention.default}

        inputs = [
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
            torch.rand(1, 3, 8, 16, dtype=torch.half, device="cuda"),
        ]
        if attn:
            inputs += [torch.rand(1, 3, 8, 8, dtype=torch.half, device="cuda")]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, _ = lower_graph_testing(
            fx_graph,
            inputs,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
            decompose_attention=True,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program,
            inputs,
            min_block_size=1,
            decompose_attention=True,
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Scaled_dot_product_cudnn_attention TRT outputs don't match with the original model.",
        )

    def test_lowering_cudnn_grid_sampler(self):
        class TestModule(torch.nn.Module):
            def forward(self, x, grid):
                return torch.ops.aten.cudnn_grid_sampler.default(x, grid)

        # Operations expected to be removed in the traced graph after decompositions
        expected_ops = {torch.ops.aten.grid_sampler_2d.default}
        unexpected_ops = {torch.ops.aten.cudnn_grid_sampler.default}

        inputs = [
            torch.randn(1, 3, 5, 7, device="cuda"),
            torch.randn(1, 5, 7, 2, device="cuda"),
        ]

        exported_program = torch.export.export(TestModule(), tuple(inputs))
        fx_graph = exported_program.module()
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        # Validate that the results between Torch and Torch-TRT are similar
        trt_model = torch_tensorrt.dynamo.compile(
            exported_program, inputs, min_block_size=1
        )
        torch.testing.assert_close(
            trt_model(*inputs),
            fx_graph(*inputs),
            rtol=RTOL,
            atol=ATOL,
            msg="Cudnn_grid_sampler TRT outputs don't match with the original model.",
        )

    @parameterized.expand(
        [
            ("float32_2d", torch.float32, (4, 4)),
            ("float16_3d", torch.float16, (2, 3, 4)),
        ]
    )
    def test_masked_scatter(self, _, dtype, shape):
        """
        Test that masked_scatter.default is correctly decomposed into
        (cumsum, gather, where, etc.) and that final TRT results match PyTorch.
        """

        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, mask, source):
                return torch.ops.aten.masked_scatter.default(x, mask, source)

        x = torch.randn(*shape, dtype=dtype, device="cuda")

        mask = torch.rand(*shape, device="cuda") > 0.5
        num_trues = mask.sum().item()
        if num_trues == 0:
            mask[0] = True
            num_trues = 1
        source = torch.arange(num_trues, dtype=dtype, device="cuda")

        inputs = [x, mask, source]

        fx_graph = torch.fx.symbolic_trace(TestModule())

        expected_ops = {
            torch.ops.aten.where.self,
            torch.ops.aten.gather.default,
            torch.ops.aten.cumsum.default,
        }
        unexpected_ops = {torch.ops.aten.masked_scatter.default}

        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )

        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        trt_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
        )
        with torch.no_grad():
            trt_results = trt_model(*inputs).detach().cpu()
            torch_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(torch.max(torch.abs(trt_results - torch_results)))
        self.assertAlmostEqual(
            max_diff,
            0,
            DECIMALS_OF_AGREEMENT,
            f"Masked_scatter TRT outputs don't match with the original model. (diff={max_diff})",
        )

    def test_lowering_baddbmm(self):
        class Baddbmm(torch.nn.Module):
            def forward(self, bias, batch1, batch2):
                return torch.ops.aten.baddbmm.default(bias, batch1, batch2)

        self.assertIn(
            torch.ops.aten.baddbmm.default,
            get_decompositions(False),
        )

        unexpected_ops = {torch.ops.aten.baddbmm.default}
        expected_ops = {torch.ops.aten.bmm.default}

        inputs = [
            torch.randn(4, 1, 8).cuda(),
            torch.randn(4, 3, 5).cuda(),
            torch.randn(4, 5, 8).cuda(),
        ]

        fx_graph = torch.fx.symbolic_trace(Baddbmm())
        unexpected_ops_seen, expected_ops_unseen = lower_graph_testing(
            fx_graph,
            inputs,
            expected_ops=expected_ops,
            unexpected_ops=unexpected_ops,
            min_block_size=1,
        )

        self.assertEqual(
            len(unexpected_ops_seen),
            0,
            f"The following unexpected ops were encountered: {unexpected_ops_seen}",
        )
        self.assertEqual(
            len(expected_ops_unseen),
            0,
            f"The following expected ops were not encountered: {expected_ops_unseen}",
        )

        torch._dynamo.reset()

        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
            pass_through_build_failures=True,
            # The reference below runs the matmul in full fp32, so TensorRT has to
            # as well. TF32 is on by default and rounds the operands to 10 mantissa
            # bits, which costs far more than DECIMALS_OF_AGREEMENT allows.
            disable_tf32=True,
        )
        with torch.no_grad():
            trt_results = optimized_model(*inputs).detach().cpu()
            torch_results = fx_graph(*inputs).detach().cpu()

        max_diff = float(torch.max(torch.abs(trt_results - torch_results)))
        # TensorRT-RTX ignores disable_tf32 and always runs the matmul in TF32, so
        # the fp32 reference can differ by one TF32 rounding step. Only the standard
        # runtime can meet DECIMALS_OF_AGREEMENT here.
        decimals_of_agreement = (
            1 if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx else DECIMALS_OF_AGREEMENT
        )
        self.assertAlmostEqual(
            max_diff,
            0,
            decimals_of_agreement,
            f"baddbmm TRT outputs don't match with the original model. (diff={max_diff})",
        )


@unittest.skipIf(not torch.cuda.is_available(), "Skip because CUDA is not available")
class TestSelectScatterEndToEnd(TestCase):
    """``out[index] = src`` on an int index exports as select_scatter, which is
    decomposed into a one-wide slice_scatter."""

    def _assert_matches_eager(
        self, mod, inputs, dynamic_shapes=None, full_compilation=True, more_inputs=()
    ):
        mod = mod.eval().cuda()
        inputs = tuple(t.cuda() for t in inputs)
        ep = torch.export.export(mod, inputs, dynamic_shapes=dynamic_shapes)
        trt_mod = torch_tensorrt.dynamo.compile(
            ep,
            list(inputs),
            min_block_size=1,
            require_full_compilation=full_compilation,
        )
        for args in (inputs, *more_inputs):
            args = tuple(t.cuda() for t in args)
            torch.testing.assert_close(trt_mod(*args), mod(*args))

    class Write(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, x, src):
            out = x.clone()
            out[self.index] = src
            return out

    @parameterized.expand(
        [
            ("last_column", (slice(None), -1), (6,)),
            ("last_row", -1, (8,)),
        ]
    )
    def test_write_matches_eager(self, _, index, src_shape):
        self._assert_matches_eager(
            self.Write(index), (torch.randn(6, 8), torch.randn(src_shape))
        )

    def test_last_row_of_a_dynamic_dim(self):
        """The index is counted from the end of a size known only at run time."""
        rows = torch.export.Dim("rows", min=2, max=16)
        self._assert_matches_eager(
            self.Write(-1),
            (torch.randn(6, 8), torch.randn(8)),
            dynamic_shapes={"x": {0: rows}, "src": None},
            more_inputs=[(torch.randn(3, 8), torch.randn(8))],
        )

    def test_src_of_another_dtype_on_a_dynamic_dim(self):
        class M(torch.nn.Module):
            def forward(self, x, src):
                return torch.select_scatter(x, src, 1, -2)

        width = torch.export.Dim("width", min=4, max=16)
        self._assert_matches_eager(
            M(),
            (torch.randn(6, 8), torch.randn(6).half()),
            dynamic_shapes={"x": {1: width}, "src": None},
            more_inputs=[(torch.randn(6, 12), torch.randn(6).half())],
        )

    def test_index_read_from_a_tensor(self):
        """The index is only known at run time, so the decomposition must not branch
        on its sign in Python."""

        class M(torch.nn.Module):
            def forward(self, x, src, index):
                i = index.item()
                torch._check(i >= -8)
                torch._check(i < 8)
                return torch.select_scatter(x, src, 1, i)

        self._assert_matches_eager(
            M(),
            (torch.randn(6, 8), torch.randn(6), torch.tensor(3)),
            full_compilation=False,
            more_inputs=[
                (torch.randn(6, 8), torch.randn(6), torch.tensor(i))
                for i in (0, -1, -8)
            ],
        )

    @parameterized.expand([("below", -10), ("above", 8)])
    def test_out_of_range_index_raises(self, _, index):
        """On a static dim, as in torch, rather than wrapping or clamping into range."""

        class M(torch.nn.Module):
            def forward(self, x, src):
                return torch.select_scatter(x, src, 1, index)

        x, src = torch.randn(6, 8).cuda(), torch.randn(6).cuda()
        ep = torch.export.export(M(), (x, src))
        with self.assertRaisesRegex(IndexError, f"index {index} is out of range"):
            torch_tensorrt.dynamo.compile(ep, [x, src], min_block_size=1)


if __name__ == "__main__":
    run_tests()
