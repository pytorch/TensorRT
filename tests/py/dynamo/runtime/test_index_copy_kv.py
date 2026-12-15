# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
"""End-to-end tests for ``aten.index_copy`` KV-cache aliasing.

Two converters are registered for ``aten.index_copy.default``:

* ``aten_ops_index_copy_kv`` — HIGH priority, validator-gated. Fires for
  the narrow KV-eligible case (4-D static cache, dim=2, source seq dim
  size 1, any batch) and emits ``IKVCacheUpdateLayer`` with aliased I/O.

* ``aten_ops_index_copy_fallback`` — STANDARD priority. Fires for
  everything else; produces correct results via the scatter path. No
  graph break.

These tests verify both paths end-to-end via the C++ runtime: the
fast path mutates in place, the fallback produces correct numerical
results without aliasing.
"""

import torch
import torch_tensorrt
from torch.export import export
from torch.testing._internal.common_utils import TestCase, run_tests


def _compile(model, args):
    ep = export(model, tuple(args))
    return torch_tensorrt.compile(
        ep,
        ir="dynamo",
        inputs=list(args),
        min_block_size=1,
    )


def _aliased_io(compiled):
    for _name, mod in compiled.named_modules():
        if hasattr(mod, "aliased_io") and mod.aliased_io:
            return dict(mod.aliased_io)
    return {}


class TestIndexCopyKVFastPath(TestCase):
    """KV-eligible: 4-D static cache, dim=2, single-position write, any
    batch. The validator passes and the fast path emits
    ``IKVCacheUpdateLayer`` with aliased output."""

    def test_single_position_write_aliased(self):
        class M(torch.nn.Module):
            def forward(self, cache, index, update):
                return torch.ops.aten.index_copy.default(cache, 2, index, update)

        cache = torch.zeros(1, 4, 16, 8, device="cuda")
        index = torch.tensor([3], dtype=torch.int64, device="cuda")
        update = torch.ones(1, 4, 1, 8, device="cuda") * 7.0

        compiled = _compile(M().cuda(), (cache.clone(), index, update.clone()))

        # Fast path fired — aliasing recorded.
        aliased = _aliased_io(compiled)
        self.assertEqual(len(aliased), 1)
        _, kind = next(iter(aliased.values()))
        self.assertEqual(kind, "kv_cache_update")

        # Numerical match against eager.
        cache_run = cache.clone()
        out = compiled(cache_run, index, update)
        out_val = out[0] if isinstance(out, tuple) else out
        eager = cache.clone()
        eager_out = torch.ops.aten.index_copy.default(eager, 2, index, update)
        self.assertTrue(torch.allclose(out_val, eager_out))

    def test_batch_gt_one_writes_functionally(self):
        class Model(torch.nn.Module):
            def forward(self, cache, index, update):
                return torch.index_copy(cache, 2, index, update)

        cache = torch.zeros(4, 2, 8, 4, device="cuda")
        index = torch.tensor([3], device="cuda")
        update = torch.ones(4, 2, 1, 4, device="cuda")
        compiled = _compile(Model(), (cache, index, update))
        self.assertEqual(_aliased_io(compiled), {})
        expected = Model()(cache, index, update)
        self.assertEqual(compiled(cache, index, update), expected)
        self.assertEqual(cache, torch.zeros_like(cache))

    def test_batch_gt_one_buffer_updates_survive_partition_fallback(self):
        for dtype in (torch.float32, torch.int32):
            with self.subTest(dtype=dtype):
                self._test_batch_buffer_updates(dtype)

    def _test_batch_buffer_updates(self, dtype):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "cache", torch.zeros(4, 2, 8, 4, dtype=dtype, device="cuda")
                )

            def forward(self, index, update):
                self.cache.index_copy_(2, index, update)
                return self.cache.sum()

        first = torch.tensor([2], device="cuda")
        second = torch.tensor([4], device="cuda")
        update = torch.ones(4, 2, 1, 4, dtype=dtype, device="cuda")
        for options in ({}, {"min_block_size": 1}):
            eager = Model()
            compiled = torch_tensorrt.dynamo.compile(
                torch.export.export(Model(), (first, update)),
                arg_inputs=(first, update),
                **options,
            )
            self.assertEqual(
                bool(_aliased_io(compiled)), bool(options) and dtype == torch.float32
            )
            for index in (first, second):
                expected = eager(index, update)
                actual = compiled(index, update)
                if isinstance(actual, tuple):
                    actual = actual[0]
                self.assertEqual(actual, expected)
                self.assertEqual(compiled.cache, eager.cache)

    def test_rank_3_input_uses_fallback(self):
        class M(torch.nn.Module):
            def forward(self, x, index, update):
                return torch.ops.aten.index_copy.default(x, 1, index, update)

        x = torch.zeros(2, 8, 16, device="cuda")
        index = torch.tensor([1, 3, 5], dtype=torch.int64, device="cuda")
        update = torch.randn(2, 3, 16, device="cuda")

        compiled = _compile(M().cuda(), (x.clone(), index, update.clone()))

        # No aliasing (validator rejected the KV path).
        self.assertEqual(_aliased_io(compiled), {})

        out = compiled(x.clone(), index, update)
        eager = torch.ops.aten.index_copy.default(x.clone(), 1, index, update)
        self.assertTrue(torch.allclose(out, eager))

    def test_dim_other_than_two_uses_fallback(self):
        class M(torch.nn.Module):
            def forward(self, cache, index, update):
                return torch.ops.aten.index_copy.default(cache, 1, index, update)

        cache = torch.zeros(1, 16, 4, 8, device="cuda")
        index = torch.tensor([3], dtype=torch.int64, device="cuda")
        update = torch.ones(1, 1, 4, 8, device="cuda") * 5.0

        compiled = _compile(M().cuda(), (cache.clone(), index, update.clone()))
        self.assertEqual(_aliased_io(compiled), {})

        cache_run = cache.clone()
        out = compiled(cache_run, index, update)
        eager = torch.ops.aten.index_copy.default(cache.clone(), 1, index, update)
        self.assertTrue(torch.allclose(out, eager))

    def test_0d_input_uses_fallback(self):
        # x[0] * 2.0 and y[0] * 3.0 are 0-d, and index_copy puts one into the other.
        class M(torch.nn.Module):
            def forward(self, x, index, y):
                return torch.ops.aten.index_copy.default(
                    x[0] * 2.0, 0, index, y[0] * 3.0
                )

        x = torch.tensor([2.0, 5.0], device="cuda")
        index = torch.tensor([0], dtype=torch.int64, device="cuda")
        y = torch.tensor([7.0, 1.0], device="cuda")

        compiled = _compile(M().cuda(), (x, index, y))
        torch.testing.assert_close(compiled(x, index, y), M()(x, index, y))

    def test_0d_source_into_1d_input_uses_fallback(self):
        # y[0] * 3.0 is 0-d, and index_copy puts it into one element of x.
        class M(torch.nn.Module):
            def forward(self, x, index, y):
                return torch.ops.aten.index_copy.default(x * 2.0, 0, index, y[0] * 3.0)

        x = torch.tensor([2.0, 5.0, 4.0], device="cuda")
        index = torch.tensor([1], dtype=torch.int64, device="cuda")
        y = torch.tensor([7.0, 1.0], device="cuda")

        compiled = _compile(M().cuda(), (x, index, y))
        torch.testing.assert_close(compiled(x, index, y), M()(x, index, y))

    def test_negative_dim_uses_fallback(self):
        class M(torch.nn.Module):
            def forward(self, x, index, update):
                return torch.ops.aten.index_copy.default(x, -1, index, update)

        x = torch.zeros(2, 3, device="cuda")
        index = torch.tensor([2, 0], dtype=torch.int64, device="cuda")
        update = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")

        compiled = _compile(M().cuda(), (x.clone(), index, update))
        self.assertEqual(_aliased_io(compiled), {})

        out = compiled(x.clone(), index, update)
        eager = torch.ops.aten.index_copy.default(x.clone(), -1, index, update)
        torch.testing.assert_close(out, eager)


if __name__ == "__main__":
    run_tests()
