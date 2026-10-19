# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
"""End-to-end tests for ``tensorrt::kv_cache_update``, the KV-cache write with a
position per batch row.

* Functional calls scatter without mutating the input cache.
* An explicit write to a module buffer can use ``IKVCacheUpdateLayer`` when
  the original buffer has no other readers.
"""

import unittest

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


def _left_in_pytorch(compiled):
    """Calls of the op that run outside a TensorRT engine."""
    op = torch.ops.tensorrt.kv_cache_update.default
    return [
        node
        for _name, mod in compiled.named_modules()
        if isinstance(mod, torch.fx.GraphModule)
        for node in mod.graph.nodes
        if node.op == "call_function" and node.target is op
    ]


def _reference(cache, update, write_indices):
    out = cache.clone()
    for b, p in enumerate(write_indices.tolist()):
        out[b, :, p : p + update.shape[2]] = update[b]
    return out


class Write(torch.nn.Module):
    def forward(self, cache, update, write_indices):
        return torch.ops.tensorrt.kv_cache_update(cache, update, write_indices)


class TestEager(TestCase):
    def test_rows_written_at_their_own_positions(self):
        cache = torch.randn(3, 2, 16, 4)
        update = torch.randn(3, 2, 4, 4)
        write_indices = torch.tensor([0, 5, 12], dtype=torch.int32)
        out = torch.ops.tensorrt.kv_cache_update(cache.clone(), update, write_indices)
        self.assertEqual(out, _reference(cache, update, write_indices))

    def test_functional(self):
        cache = torch.zeros(2, 2, 8, 4)
        torch.ops.tensorrt.kv_cache_update(
            cache, torch.ones(2, 2, 1, 4), torch.tensor([1, 2])
        )
        self.assertEqual(cache, torch.zeros(2, 2, 8, 4))

    def test_one_position_per_row_required(self):
        with self.assertRaisesRegex(RuntimeError, "write_indices"):
            torch.ops.tensorrt.kv_cache_update(
                torch.zeros(3, 2, 8, 4), torch.zeros(3, 2, 1, 4), torch.tensor([1])
            )

    def test_update_must_match_the_cache_layout(self):
        with self.assertRaisesRegex(RuntimeError, "update must be"):
            torch.ops.tensorrt.kv_cache_update(
                torch.zeros(2, 2, 8, 4), torch.zeros(2, 3, 1, 4), torch.tensor([1, 2])
            )


class TestCallerOwnedCache(TestCase):
    """Functional updates must leave the caller's cache intact."""

    def _check_functional(self, s, index_dtype):
        cache = torch.randn(3, 4, 16, 8, device="cuda")
        update = torch.randn(3, 4, s, 8, device="cuda")
        write_indices = torch.tensor([0, 7, 16 - s], dtype=index_dtype, device="cuda")
        compiled = _compile(Write().cuda(), (cache.clone(), update, write_indices))

        self.assertEqual(_left_in_pytorch(compiled), [])
        self.assertEqual(_aliased_io(compiled), {})

        expected = _reference(cache, update, write_indices)
        cache_run = cache.clone()
        out = compiled(cache_run, update, write_indices)
        self.assertEqual(out, expected)
        self.assertEqual(cache_run, cache)

    def test_one_position_per_row(self):
        self._check_functional(1, torch.int32)

    def test_several_positions_per_row(self):
        self._check_functional(4, torch.int32)

    def test_int64_write_indices(self):
        self._check_functional(1, torch.int64)

    def test_updated_cache_feeds_the_rest_of_the_graph(self):
        """Batched decode reads the cache it just wrote (attention)."""

        class M(torch.nn.Module):
            def forward(self, cache, update, write_indices):
                cache = torch.ops.tensorrt.kv_cache_update(cache, update, write_indices)
                return cache.sum(dim=(1, 3))

        cache = torch.randn(2, 4, 16, 8, device="cuda")
        update = torch.randn(2, 4, 1, 8, device="cuda")
        write_indices = torch.tensor([3, 9], dtype=torch.int32, device="cuda")
        compiled = _compile(M().cuda(), (cache.clone(), update, write_indices))
        self.assertEqual(_aliased_io(compiled), {})

        expected = _reference(cache, update, write_indices)
        cache_run = cache.clone()
        out = compiled(cache_run, update, write_indices)
        out = out[0] if isinstance(out, tuple) else out
        torch.testing.assert_close(out, expected.sum(dim=(1, 3)))
        self.assertEqual(cache_run, cache)

    def test_rows_advance_independently_across_calls(self):
        compiled = _compile(
            Write().cuda(),
            (
                torch.zeros(2, 4, 16, 8, device="cuda"),
                torch.zeros(2, 4, 1, 8, device="cuda"),
                torch.zeros(2, dtype=torch.int32, device="cuda"),
            ),
        )
        cache = torch.zeros(2, 4, 16, 8, device="cuda")
        expected = cache.clone()
        positions = torch.tensor([0, 5], dtype=torch.int32, device="cuda")
        for step in range(4):
            update = torch.full((2, 4, 1, 8), step + 1.0, device="cuda")
            cache = compiled(cache, update, positions)
            expected = _reference(expected, update, positions)
            positions = positions + 1
        self.assertEqual(cache, expected)

    def test_original_and_updated_cache_can_both_be_read(self):
        class M(torch.nn.Module):
            def forward(self, cache, update, write_indices):
                updated = torch.ops.tensorrt.kv_cache_update(
                    cache, update, write_indices
                )
                return cache + 1, updated + 2

        cache = torch.zeros(2, 4, 16, 8, device="cuda")
        update = torch.ones(2, 4, 1, 8, device="cuda")
        write_indices = torch.tensor([3, 9], dtype=torch.int32, device="cuda")
        compiled = _compile(M(), (cache.clone(), update, write_indices))
        original = cache.clone()
        old_out, new_out = compiled(cache, update, write_indices)
        self.assertEqual(old_out, original + 1)
        self.assertEqual(new_out, _reference(original, update, write_indices) + 2)
        self.assertEqual(cache, original)


class TestFallback(TestCase):
    def test_cache_computed_in_graph_is_scattered(self):
        class M(torch.nn.Module):
            def forward(self, base, update, write_indices):
                return torch.ops.tensorrt.kv_cache_update(
                    base * 2.0, update, write_indices
                )

        base = torch.randn(3, 4, 16, 8, device="cuda")
        update = torch.randn(3, 4, 2, 8, device="cuda")
        write_indices = torch.tensor([1, 14, 6], dtype=torch.int32, device="cuda")
        compiled = _compile(M().cuda(), (base.clone(), update, write_indices))
        # Converted (to a scatter), not left to PyTorch, and nothing aliased.
        self.assertEqual(_left_in_pytorch(compiled), [])
        self.assertEqual(_aliased_io(compiled), {})

        base_run = base.clone()
        out = compiled(base_run, update, write_indices)
        out = out[0] if isinstance(out, tuple) else out
        self.assertEqual(out, _reference(base * 2.0, update, write_indices))
        self.assertEqual(base_run, base)


class TestBufferBackedCache(TestCase):
    """A module-owned cache: lifted to an engine input and written in place."""

    def test_buffer_updated_in_place_across_calls(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cache", torch.zeros(2, 4, 16, 8))

            def forward(self, update, write_indices):
                self.cache.copy_(
                    torch.ops.tensorrt.kv_cache_update(
                        self.cache, update, write_indices
                    )
                )
                return self.cache.sum(dim=(1, 3))

        update = torch.ones(2, 4, 1, 8, device="cuda")
        write_indices = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
        compiled = _compile(M().cuda(), (update, write_indices))
        aliased = _aliased_io(compiled)
        self.assertEqual(len(aliased), 1)
        _, kind = next(iter(aliased.values()))
        self.assertEqual(kind, "kv_cache_update")

        eager = M().cuda()
        for step in range(3):
            update = torch.randn(2, 4, 1, 8, device="cuda")
            write_indices = torch.tensor(
                [step, 3 + 2 * step], dtype=torch.int32, device="cuda"
            )
            out = compiled(update, write_indices)
            out = out[0] if isinstance(out, tuple) else out
            torch.testing.assert_close(out, eager(update, write_indices))
            self.assertEqual(compiled.cache, eager.cache)


class TestModuleCacheWriteback(TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_buffer_keeps_writes_with_default_partitioning(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cache", torch.zeros(2, 2, 8, 4, device="cuda"))

            def forward(self, update, positions):
                self.cache.copy_(
                    torch.ops.tensorrt.kv_cache_update(self.cache, update, positions)
                )
                return self.cache.sum()

        eager = Model()
        update = torch.ones(2, 2, 1, 4, device="cuda")
        first = torch.tensor([1, 2], device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(Model(), (update, first)), arg_inputs=(update, first)
        )
        self.assertTrue(_left_in_pytorch(compiled))
        for positions in (first, torch.tensor([3, 4], device="cuda")):
            expected = eager(update, positions)
            actual = compiled(update, positions)
            if isinstance(actual, tuple):
                actual = actual[0]
            self.assertEqual(actual, expected)
            self.assertEqual(compiled.cache, eager.cache)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_ineligible_buffer_writes_back_without_aliasing(self):
        class Model(torch.nn.Module):
            def __init__(self, batch, dtype):
                super().__init__()
                self.register_buffer(
                    "cache", torch.zeros(batch, 2, 8, 4, dtype=dtype, device="cuda")
                )

            def forward(self, update, positions):
                self.cache.copy_(
                    torch.ops.tensorrt.kv_cache_update(self.cache, update, positions)
                )
                return self.cache.sum()

        for batch, dtype in ((0, torch.float32), (2, torch.int32)):
            with self.subTest(batch=batch, dtype=dtype):
                update = torch.ones(batch, 2, 1, 4, dtype=dtype, device="cuda")
                positions = torch.arange(batch, dtype=torch.int32, device="cuda")
                eager = Model(batch, dtype)
                compiled = _compile(Model(batch, dtype), (update, positions))
                self.assertEqual(_aliased_io(compiled), {})
                for indices in (positions, positions + 4):
                    result = compiled(update, indices)
                    self.assertEqual(
                        result[0] if isinstance(result, tuple) else result,
                        eager(update, indices),
                    )
                    self.assertEqual(compiled.cache, eager.cache)


if __name__ == "__main__":
    run_tests()
