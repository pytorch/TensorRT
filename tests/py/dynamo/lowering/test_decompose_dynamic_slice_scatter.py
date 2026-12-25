# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
"""End-to-end tests for the ``decompose_dynamic_slice_scatter`` lowering pass.

When ``slice_scatter``'s start/end/step is a SymInt (e.g. derived from a
dynamic dim), the static converter path doesn't apply. The lowering pass
rewrites the op into ``arange + view + expand + scatter`` so each piece
hits its existing dynamic-shape converter.
"""

import operator
import unittest

import torch
import torch_tensorrt
from torch.export import Dim, export
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt._features import has_complex_decomposition
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.passes import post_lowering
from torch_tensorrt.dynamo.lowering.passes.decompose_dynamic_slice_scatter import (
    decompose_dynamic_slice_scatter,
)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
class TestDecomposeDynamicSliceScatter(TestCase):
    def _compile_and_check(
        self,
        model,
        sample_inputs,
        dynamic_shapes,
        retry_inputs,
        require_full_compilation=False,
    ):
        model = model.cuda().eval()
        sample_inputs = tuple(t.cuda() for t in sample_inputs)
        ep = export(model, sample_inputs, dynamic_shapes=dynamic_shapes)
        compiled = torch_tensorrt.compile(
            ep,
            ir="dynamo",
            inputs=list(sample_inputs),
            min_block_size=1,
            require_full_compilation=require_full_compilation,
        )
        for inputs in [sample_inputs, retry_inputs]:
            inputs = tuple(t.cuda() if t.device.type != "cuda" else t for t in inputs)
            out = compiled(*[t.clone() for t in inputs])
            ref = model(*[t.clone() for t in inputs])
            torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_dynamic_end_from_src_dim(self):
        """end = src.shape[dim] (SymInt). Writes the prefix of cache."""

        class M(torch.nn.Module):
            def forward(self, cache, src):
                L = src.shape[2]
                return torch.slice_scatter(cache, src, dim=2, start=0, end=L)

        cache = torch.zeros(1, 4, 32, 8)
        src = torch.ones(1, 4, 5, 8) * 3.0
        L_dim = Dim("L", min=1, max=16)
        retry = (torch.zeros(1, 4, 32, 8), torch.ones(1, 4, 9, 8) * 2.0)
        self._compile_and_check(
            M(), (cache, src), {"cache": None, "src": {2: L_dim}}, retry
        )

    def test_dynamic_start_and_end(self):
        """Both start and end are SymInts (from independent dynamic dims)."""

        class M(torch.nn.Module):
            def forward(self, cache, offset, src):
                # offset's leading dim provides a SymInt write position;
                # update_len is src.shape[dim]
                start = offset.shape[0]
                end = start + src.shape[2]
                return torch.slice_scatter(cache, src, dim=2, start=start, end=end)

        cache = torch.zeros(1, 4, 32, 8)
        offset = torch.zeros(3)  # start=3
        src = torch.ones(1, 4, 4, 8) * 7.0
        S_dim = Dim("S", min=0, max=20)
        L_dim = Dim("L", min=1, max=8)
        retry = (
            torch.zeros(1, 4, 32, 8),
            torch.zeros(10),
            torch.ones(1, 4, 6, 8) * 1.5,
        )
        self._compile_and_check(
            M(),
            (cache, offset, src),
            {"cache": None, "offset": {0: S_dim}, "src": {2: L_dim}},
            retry,
        )

    def test_dim_zero_dynamic(self):
        """dim=0 with dynamic end."""

        class M(torch.nn.Module):
            def forward(self, cache, src):
                L = src.shape[0]
                return torch.slice_scatter(cache, src, dim=0, start=0, end=L)

        cache = torch.zeros(16, 8)
        src = torch.ones(3, 8) * 9.0
        L_dim = Dim("L", min=1, max=8)
        retry = (torch.zeros(16, 8), torch.ones(7, 8) * 4.0)
        self._compile_and_check(
            M(), (cache, src), {"cache": None, "src": {0: L_dim}}, retry
        )

    def test_negative_dim_and_start(self):
        """dim=-2, start = -src.shape[dim] (SymInt). Writes the suffix of an input and of
        a constant, which is not an input of the engine. A start of -40 is row 0."""

        class M(torch.nn.Module):
            def forward(self, cache, src):
                L = src.shape[2]
                last = torch.slice_scatter(cache, src, dim=-2, start=-L)
                ones = torch.ones(1, 4, 32, 8, device=src.device)
                ones = torch.slice_scatter(ones, src, dim=-2, start=-L)
                first = torch.slice_scatter(cache, src, dim=-2, start=-40, end=L)
                return last, ones, first

        cache = torch.zeros(1, 4, 32, 8)
        src = torch.randn(1, 4, 5, 8)
        rows, L_dim = Dim("rows", min=16, max=32), Dim("L", min=1, max=16)
        retry = (torch.zeros(1, 4, 24, 8), torch.randn(1, 4, 9, 8))
        self._compile_and_check(
            M(),
            (cache, src),
            {"cache": {2: rows}, "src": {2: L_dim}},
            retry,
            require_full_compilation=True,
        )

    def test_sliding_cache(self):
        """The second write goes into the result of the first."""

        class M(torch.nn.Module):
            def forward(self, cache, src):
                L = src.shape[2]
                moved = torch.slice_scatter(cache, cache[:, :, L:], dim=2, end=-L)
                return torch.slice_scatter(moved, src, dim=2, start=-L)

        L_dim = Dim("L", min=1, max=16)
        inputs = (torch.randn(1, 4, 32, 8), torch.randn(1, 4, 5, 8))
        self._compile_and_check(
            M(),
            inputs,
            {"cache": None, "src": {2: L_dim}},
            (torch.randn(1, 4, 32, 8), torch.randn(1, 4, 9, 8)),
            require_full_compilation=True,
        )

        # With a cache of dynamic length, PyTorch still runs the second write.
        rows = Dim("rows", min=32, max=64)
        ep = export(M(), inputs, dynamic_shapes=({2: rows}, {2: L_dim}))
        lowered = post_lowering(ep.module(), CompilationSettings())
        write = torch.ops.aten.slice_scatter.default
        writes = lowered.graph.find_nodes(op="call_function", target=write)
        self.assertEqual(len(writes), 1)

    def test_negative_start_in_pytorch(self):
        """The write can stay in PyTorch, whose scatter takes no negative index. In a branch,
        a node of this pass could get the name of an input that torch.export renamed."""

        class M(torch.nn.Module):
            def __init__(self, bounds):
                super().__init__()
                self.bounds = bounds

            def forward(self, cache, src):
                L = src.shape[0]

                def write(cache, src):
                    return torch.slice_scatter(cache, src, 0, *self.bounds(L))

                return torch.cond(
                    src.sum() > 0, write, lambda c, s: c + 1, (cache, src)
                )

        def inputs(rows, L):
            return torch.zeros(rows, 2), torch.arange(1.0, 2 * L + 1).reshape(L, 2)

        L_dim = Dim("L", min=2, max=8)
        for cache_dim in (None, {0: Dim("rows", min=16, max=64)}):
            for bounds in (
                lambda L: (-L, None),
                lambda L: (-L - 1, -1),
                lambda L: (-9, L - 9),
                # Negative or not, depending on the run.
                lambda L: (2 * L - 10, 3 * L - 10),
                # Before the first row, so slice_scatter starts at row 0.
                lambda L: (-40, L),
                lambda L: (20 * L - 160, L),
                lambda L: (-40, L * (L // 2), L // 2),
            ):
                model = M(bounds)
                ep = export(
                    model, inputs(32, 5), dynamic_shapes=(cache_dim, {0: L_dim})
                )
                lowered = post_lowering(ep.module(), CompilationSettings())
                for L in (2, 8):
                    args = inputs(32, L)
                    torch.testing.assert_close(
                        lowered(*args), model(*args), rtol=0, atol=0
                    )

    def test_start_of_minus_zero(self):
        """torch.export takes -n as negative, but n can be 0."""

        class M(torch.nn.Module):
            def forward(self, cache, src, x):
                return torch.slice_scatter(cache, src, 0, -x.shape[0], 3)

        inputs = (torch.zeros(8, 2), torch.ones(3, 2), torch.ones(8))
        ep = export(M(), inputs, dynamic_shapes=(None, None, {0: Dim("n", min=0)}))
        lowered = post_lowering(ep.module(), CompilationSettings())
        args = (*inputs[:2], torch.ones(0))
        torch.testing.assert_close(lowered(*args), M()(*args))

        # The sign of a start without metadata is not known.
        gm = ep.module()
        gm.graph.find_nodes(op="call_function", target=operator.neg)[0].meta.clear()
        lowered = decompose_dynamic_slice_scatter(gm, CompilationSettings())
        torch.testing.assert_close(lowered(*inputs), M()(*inputs))

    @unittest.skipIf(
        not has_complex_decomposition(), "complex decomposition requires torch>=2.14"
    )
    def test_src_from_complex_rotation(self):
        """The complex lowering returns a new module before this pass adds nodes to it."""

        class M(torch.nn.Module):
            def forward(self, cache, x, angles):
                xc = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
                rotation = torch.polar(torch.ones_like(angles), angles)
                src = torch.view_as_real(xc * rotation).flatten(-2)
                L = x.shape[2]
                return torch.slice_scatter(cache, src, dim=2, start=L, end=2 * L)

        # Zero angles keep the rotation exact, so the outputs compare exactly.
        cache = torch.zeros(1, 4, 32, 8)
        x = torch.randn(1, 4, 5, 8)
        L_dim = Dim("L", min=2, max=16)
        retry = (torch.zeros(1, 4, 32, 8), torch.randn(1, 4, 9, 8), torch.zeros(9, 4))
        self._compile_and_check(
            M(),
            (cache, x, torch.zeros(5, 4)),
            {"cache": None, "x": {2: L_dim}, "angles": {0: L_dim}},
            retry,
            require_full_compilation=True,
        )

    @unittest.skipIf(
        not has_complex_decomposition(), "complex decomposition requires torch>=2.14"
    )
    def test_complex_cond_branch(self):
        """The branch keeps its complex ops, so PyTorch runs the cond. TensorRT can leave
        rows of a dynamic output unwritten."""

        class M(torch.nn.Module):
            def forward(self, pred, cache, x):
                def write(cache, x):
                    z = torch.view_as_complex(x)
                    src = torch.view_as_real(z * z)
                    return torch.slice_scatter(cache, src, 0, 0, x.shape[0])

                return torch.cond(pred, write, lambda c, x: c + 1, (cache, x))

        inputs = (torch.tensor(True), torch.zeros(16, 2), torch.randn(4, 2))
        rows, L_dim = Dim("rows", min=16, max=64), Dim("L", min=2, max=8)
        ep = export(M(), inputs, dynamic_shapes=(None, {0: rows}, {0: L_dim}))
        lowered = post_lowering(ep.module(), CompilationSettings())
        branch = lowered.true_graph_0.graph
        view = torch.ops.aten.view_as_complex.default
        self.assertTrue(branch.find_nodes(op="call_function", target=view))

    def test_src_of_another_dtype(self):
        """As in torch, src is written in the cache's dtype."""

        class M(torch.nn.Module):
            def forward(self, cache, src):
                L = src.shape[2]
                return torch.slice_scatter(cache, src, dim=2, start=0, end=L)

        cache = torch.zeros(1, 4, 32, 8)
        src = torch.ones(1, 4, 5, 8, dtype=torch.float16) * 3.0
        L_dim = Dim("L", min=1, max=16)
        retry = (torch.zeros(1, 4, 32, 8), torch.ones(1, 4, 9, 8).half() * 2.0)
        self._compile_and_check(
            M(),
            (cache, src),
            {"cache": None, "src": {2: L_dim}},
            retry,
            require_full_compilation=True,
        )


@unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
class TestStaticPathPreserved(TestCase):
    """All-int start/end/step still hits the converter directly (KV fast path
    or static fallback), not the lowering decomposition."""

    def test_static_slice_scatter_untouched(self):
        class M(torch.nn.Module):
            def forward(self, cache, src):
                return torch.slice_scatter(cache, src, dim=2, start=3, end=4)

        model = M().cuda().eval()
        cache = torch.zeros(1, 4, 16, 8, device="cuda")
        src = torch.ones(1, 4, 1, 8, device="cuda") * 5.0
        ep = export(model, (cache, src))
        # The lowering pass should leave this node alone — confirm by
        # checking the post-lowering graph still contains slice_scatter.
        from torch_tensorrt.dynamo._settings import CompilationSettings
        from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import (
            post_lowering,
        )

        gm = post_lowering(ep.module(), CompilationSettings())
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertIn(torch.ops.aten.slice_scatter.default, targets)

        compiled = torch_tensorrt.compile(
            ep,
            ir="dynamo",
            inputs=[cache, src],
            min_block_size=1,
        )
        out = compiled(cache.clone(), src)
        ref = model(cache.clone(), src)
        torch.testing.assert_close(out, ref)


if __name__ == "__main__":
    run_tests()
