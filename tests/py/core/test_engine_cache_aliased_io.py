# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Engine-cache blob round-trip for ``aliased_io``.

When TensorRT writes a buffer in place, the converter appends that buffer as an extra
network output, because ``IKVCacheUpdateLayer`` requires its output to be a network
output. ``aliased_io`` records which outputs are that internal plumbing, and
``TorchTensorRTModule.forward`` uses it to hide them from the caller again.

If the cache drops the map, the hiding step is skipped and the plumbing tensor is
returned to the caller, so the same model yields a different number of outputs on a
cache hit than on a fresh build.

These are pure blob tests: no GPU, no TensorRT engine, so they run in the fast lane.
"""

import pickle
import unittest

from torch_tensorrt._cache import MemoryBlobStore
from torch_tensorrt.dynamo._engine_cache import EngineCache
from torch_tensorrt.dynamo._settings import CompilationSettings

ALIASED_IO = {"output_1": ("buf_cache", "kv_cache_update")}


class TestAliasedIOCacheRoundTrip(unittest.TestCase):
    def test_pack_unpack_round_trips_aliased_io(self):
        blob = EngineCache.pack(
            serialized_engine=b"engine",
            input_names=["input_0"],
            output_names=["output_0", "output_1"],
            input_specs=(),
            compilation_settings=CompilationSettings(),
            requires_output_allocator=False,
            requires_native_multidevice=False,
            aliased_io=ALIASED_IO,
            pytorch_plugin_ops=[],
        )
        self.assertEqual(EngineCache.unpack(blob)[7], ALIASED_IO)

    def test_load_rejects_a_blob_written_before_aliased_io_was_cached(self):
        """A pre-fix entry must be a miss, not a silently empty map.

        Such a blob is indistinguishable from one for a model with no aliased IO, and
        guessing "none" returns the engine's internal plumbing tensor to the caller,
        changing output arity on a cache hit. A miss rebuilds the engine once instead.
        """
        store = MemoryBlobStore()
        cache = EngineCache(store)

        fresh = EngineCache.pack(
            serialized_engine=b"engine",
            input_names=["input_0"],
            output_names=["output_0", "output_1"],
            input_specs=(),
            compilation_settings=CompilationSettings(),
            requires_output_allocator=False,
            requires_native_multidevice=False,
            aliased_io=ALIASED_IO,
            pytorch_plugin_ops=[],
        )
        cache.store.save(cache.store_key("fresh"), fresh)
        hit = cache.load("fresh")
        self.assertIsNotNone(hit, "a blob carrying aliased_io must still be reusable")
        self.assertEqual(hit[7], ALIASED_IO)

        cache.store.save(cache.store_key("legacy"), self._legacy_blob())
        self.assertIsNone(cache.load("legacy"))

    @staticmethod
    def _legacy_blob():
        return pickle.dumps(
            {
                "serialized_engine": b"engine",
                "input_names": ["input_0"],
                "output_names": ["output_0"],
                "input_specs": (),
                "compilation_settings": CompilationSettings(),
                "requires_output_allocator": False,
                "requires_native_multidevice": False,
            }
        )

    def test_load_rejects_a_blob_written_before_pytorch_plugin_ops_was_cached(
        self,
    ):
        """Read as "no PyTorch plugins", such a blob would let ScatterAdd through the ExecuTorch export check."""
        store = MemoryBlobStore()
        cache = EngineCache(store)
        blob = pickle.loads(self._legacy_blob())
        blob["aliased_io"] = {}
        cache.store.save(cache.store_key("legacy"), pickle.dumps(blob))
        self.assertIsNone(cache.load("legacy"))

    def test_unpack_tolerates_a_blob_without_aliased_io(self):
        """unpack stays lenient: it is a deserializer, not the reuse decision.

        The reuse decision lives in EngineCache.decode, which rejects such a blob.
        """
        self.assertEqual(EngineCache.unpack(self._legacy_blob())[7], {})


if __name__ == "__main__":
    unittest.main()
