# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Engine-cache entries from another build environment must be cache misses.

A serialized TensorRT plan only deserializes on the TensorRT version and GPU
architecture it was built for, unless it was built version- or hardware-compatible.
The cache key does not include either, so a cache that outlives a TensorRT upgrade,
or one shared between machines with different GPUs, can hold an entry that this
environment cannot use. ``check`` must treat it as a miss so it is rebuilt.

These are pure blob tests: no GPU, no TensorRT engine, so they run in the fast lane.
"""

import pickle
import shutil
import tempfile
import unittest

from torch_tensorrt.dynamo._engine_cache import (
    BaseEngineCache,
    DiskEngineCache,
    _build_environment,
)
from torch_tensorrt.dynamo._settings import CompilationSettings


def _blob(settings=None, **environment_overrides):
    blob = pickle.loads(
        BaseEngineCache.pack(
            serialized_engine=b"engine",
            input_names=["input_0"],
            output_names=["output_0"],
            input_specs=(),
            compilation_settings=settings or CompilationSettings(),
            requires_output_allocator=False,
            requires_native_multidevice=False,
            aliased_io={},
            pytorch_plugin_ops=[],
        )
    )
    blob["build_environment"].update(environment_overrides)
    return pickle.dumps(blob)


class TestBuildEnvironmentValidation(unittest.TestCase):
    def setUp(self):
        cache_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, cache_dir, ignore_errors=True)
        self.cache = DiskEngineCache(cache_dir, 1 << 30)

    def _check(self, blob):
        self.cache.save("entry", blob)
        return self.cache.check("entry")

    def test_pack_records_the_current_build_environment(self):
        unpacked = pickle.loads(_blob())
        self.assertEqual(unpacked["build_environment"], _build_environment())

    def test_check_accepts_an_entry_from_the_current_environment(self):
        self.assertIsNotNone(self._check(_blob()))

    def test_check_rejects_an_entry_from_another_tensorrt_version(self):
        self.assertIsNone(self._check(_blob(tensorrt_version="0.0.0")))

    def test_check_rejects_an_entry_from_another_torch_tensorrt_version(self):
        self.assertIsNone(self._check(_blob(torch_tensorrt_version="0.0.0")))

    def test_check_rejects_an_entry_built_for_another_gpu(self):
        self.assertIsNone(self._check(_blob(compute_capability=(0, 0))))

    def test_version_compatible_entry_from_another_tensorrt_version_is_reused(self):
        """TensorRT itself decides whether a version-compatible plan still loads."""
        settings = CompilationSettings(version_compatible=True)
        self.assertIsNotNone(self._check(_blob(settings, tensorrt_version="0.0.0")))
        # The Torch-TensorRT version is still checked.
        self.assertIsNone(self._check(_blob(settings, torch_tensorrt_version="0.0.0")))

    def test_hardware_compatible_entry_built_for_another_gpu_is_reused(self):
        settings = CompilationSettings(hardware_compatible=True)
        self.assertIsNotNone(self._check(_blob(settings, compute_capability=(0, 0))))

    @unittest.skipIf(
        _build_environment()["compute_capability"] is None, "needs a CUDA device"
    )
    def test_entry_built_for_a_listed_target_gpu_is_reused(self):
        """A TensorRT-RTX engine built for several targets runs on each of them."""
        current = _build_environment()["compute_capability"]
        settings = CompilationSettings()
        # Set after construction: validation rejects targets on standard TensorRT.
        settings.target_compute_capabilities = [(0, 0), current]
        self.assertIsNotNone(self._check(_blob(settings, compute_capability=(0, 0))))

    def test_check_rejects_an_entry_written_before_the_environment_was_cached(self):
        blob = pickle.loads(_blob())
        del blob["build_environment"]
        self.assertIsNone(self._check(pickle.dumps(blob)))


if __name__ == "__main__":
    unittest.main()
