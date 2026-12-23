# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
import importlib
import multiprocessing
import os
import platform
import shutil
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from typing import Optional
from unittest import mock

import pytest
import torch
import torch_tensorrt as torch_trt
from filelock import FileLock
from torch.testing._internal.common_utils import TestCase
from torch_tensorrt._cache import (
    ArtifactCache,
    BlobStore,
    DiskBlobStore,
    MemoryBlobStore,
    _private_temp_dir,
    torchtrt_home,
)
from torch_tensorrt.dynamo import _defaults, _engine_cache
from torch_tensorrt.dynamo._defaults import TIMING_CACHE_PATH
from torch_tensorrt.dynamo._engine_cache import (
    BaseEngineCache,
    DiskEngineCache,
    EngineCache,
    _canonicalize_setting_value,
)
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import _TRTInterpreter
from torch_tensorrt.dynamo.utils import (
    COSINE_THRESHOLD,
    cosine_similarity,
    parse_dynamo_kwargs,
)

assertions = unittest.TestCase()

if importlib.util.find_spec("torchvision"):
    import torchvision.models as models


class MyEngineCache(BlobStore):
    """A custom BlobStore that is not a DiskBlobStore, and counts the hits on each entry.

    ``hashes`` maps each key that was saved to the number of times it was loaded.
    """

    def __init__(self) -> None:
        self.blobs = {}
        self.hashes = {}

    def save(self, key: str, blob: bytes, /) -> None:
        self.blobs[key] = blob
        self.hashes.setdefault(key, 0)

    def load(self, key: str, /) -> Optional[bytes]:
        blob = self.blobs.get(key)
        if blob is not None:
            self.hashes[key] += 1
        return blob


def assert_hit_counts(cache: MyEngineCache, hits: int, entries: Optional[int] = None):
    """Every saved entry was loaded exactly ``hits`` times.

    Fails if nothing was saved, so a cache that was never used cannot pass.
    """
    assertions.assertGreater(len(cache.hashes), 0, "nothing was saved to the cache")
    if entries is not None:
        assertions.assertEqual(len(cache.hashes), entries, cache.hashes)
    for key, count in cache.hashes.items():
        assertions.assertEqual(
            count, hits, f"entry {key} was hit {count} times, expected {hits}"
        )


class TestHashFunction(TestCase):
    def test_unordered_settings_are_hashed_in_a_stable_order(self):
        """Engine-invariant settings that are sets must not depend on hash order.

        str() of a set lays elements out by hash, and string hashing is
        randomized per process, so hashing one directly would give the same
        settings a different cache key on every run.
        """
        self.assertEqual(
            _canonicalize_setting_value({"b", "a", "c"}), "['a', 'b', 'c']"
        )
        self.assertEqual(
            _canonicalize_setting_value(frozenset({"b", "a"})),
            _canonicalize_setting_value({"a", "b"}),
        )
        self.assertEqual(_canonicalize_setting_value(True), "True")

    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_reexport_is_equal(self):
        pyt_model = models.resnet18(weights=None).eval().to("cuda")
        example_inputs = (torch.randn((100, 3, 224, 224)).to("cuda"),)
        batch = torch.export.Dim("batch", min=1, max=200)

        exp_program1 = torch.export.export(
            pyt_model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )
        input_specs1 = (
            torch_trt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(100, 3, 224, 224),
                max_shape=(200, 3, 224, 224),
            ),
        )
        settings1 = CompilationSettings(
            immutable_weights=False, cache_built_engines=True, reuse_cached_engines=True
        )
        hash1 = EngineCache.get_hash(exp_program1.module(), input_specs1, settings1)

        # The sample's size of a dynamic dimension must not change the key.
        exp_program2 = torch.export.export(
            pyt_model,
            args=(torch.randn((50, 3, 224, 224)).to("cuda"),),
            dynamic_shapes={"x": {0: batch}},
        )
        input_specs2 = (
            torch_trt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(100, 3, 224, 224),
                max_shape=(200, 3, 224, 224),
            ),
        )
        settings2 = CompilationSettings(
            immutable_weights=False, cache_built_engines=True, reuse_cached_engines=True
        )
        hash2 = EngineCache.get_hash(exp_program2.module(), input_specs2, settings2)

        self.assertEqual(hash1, hash2)

    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_input_shape_change_is_not_equal(self):
        pyt_model = models.resnet18(weights=None).eval().to("cuda")
        example_inputs = (torch.randn((100, 3, 224, 224)).to("cuda"),)
        batch = torch.export.Dim("batch", min=1, max=200)

        exp_program1 = torch.export.export(
            pyt_model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )
        input_specs1 = (
            torch_trt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(100, 3, 224, 224),
                max_shape=(200, 3, 224, 224),
            ),
        )
        settings1 = CompilationSettings(
            immutable_weights=False, cache_built_engines=True, reuse_cached_engines=True
        )
        hash1 = EngineCache.get_hash(exp_program1.module(), input_specs1, settings1)

        exp_program2 = torch.export.export(
            pyt_model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )
        input_specs2 = (
            torch_trt.Input(
                min_shape=(1, 3, 300, 300),
                opt_shape=(100, 3, 300, 300),
                max_shape=(200, 3, 300, 300),
            ),
        )
        settings2 = CompilationSettings(
            immutable_weights=False, cache_built_engines=True, reuse_cached_engines=True
        )
        hash2 = EngineCache.get_hash(exp_program2.module(), input_specs2, settings2)

        self.assertNotEqual(hash1, hash2)

    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_engine_settings_is_not_equal(self):
        pyt_model = models.resnet18(weights=None).eval().to("cuda")
        example_inputs = (torch.randn((100, 3, 224, 224)).to("cuda"),)
        batch = torch.export.Dim("batch", min=1, max=200)

        exp_program1 = torch.export.export(
            pyt_model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )
        input_specs1 = (
            torch_trt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(100, 3, 224, 224),
                max_shape=(200, 3, 224, 224),
            ),
        )
        settings1 = CompilationSettings(
            immutable_weights=False,
            cache_built_engines=True,
            reuse_cached_engines=True,
        )
        hash1 = EngineCache.get_hash(exp_program1.module(), input_specs1, settings1)

        exp_program2 = torch.export.export(
            pyt_model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )
        input_specs2 = (
            torch_trt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(100, 3, 224, 224),
                max_shape=(400, 3, 224, 224),
            ),
        )
        settings2 = CompilationSettings(
            immutable_weights=False,
            cache_built_engines=True,
            reuse_cached_engines=True,
        )
        hash2 = EngineCache.get_hash(exp_program2.module(), input_specs2, settings2)

        self.assertNotEqual(hash1, hash2)


@pytest.mark.critical
class TestTorchCompileEngineCacheOptions(TestCase):
    def test_torch_compile_takes_the_engine_cache_options(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _, engine_cache = parse_dynamo_kwargs(
                {
                    "options": {
                        "cache_built_engines": True,
                        "engine_cache_dir": cache_dir,
                        "engine_cache_size": 1 << 20,
                    }
                }
            )
            self.assertIsInstance(engine_cache, EngineCache)
            engine_cache.store.save("small", b"x")
            engine_cache.store.save("large", b"x" * ((1 << 20) + 1))
            self.assertEqual(
                [path.name for path in Path(cache_dir, "engine").glob("*.blob")],
                ["small.blob"],
            )
            _, custom_cache = parse_dynamo_kwargs(
                {
                    "options": {
                        "cache_built_engines": True,
                        "custom_engine_cache": (store := MemoryBlobStore()),
                    }
                }
            )
            custom_cache.store.save("k", b"x")
            self.assertEqual(list(store.blobs), ["engine-k"])
            with self.assertRaisesRegex(TypeError, "Did you mean 'engine_cache_dir'"):
                parse_dynamo_kwargs({"options": {"engine_cache_dirr": cache_dir}})


class TestEngineCache(TestCase):
    @pytest.mark.xfail
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_dynamo_compile_with_default_disk_engine_cache(self):
        model = models.resnet18(pretrained=True).eval().to("cuda")
        example_inputs = (torch.randn((100, 3, 224, 224)).to("cuda"),)
        # Mark the dim0 of inputs as dynamic
        batch = torch.export.Dim("batch", min=1, max=200)
        exp_program = torch.export.export(
            model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )

        engine_cache_dir = "/tmp/test_torch_dynamo_with_default_disk_engine_cache"
        if os.path.exists(engine_cache_dir):
            shutil.rmtree(engine_cache_dir)

        def remove_timing_cache(path=TIMING_CACHE_PATH):
            if os.path.exists(path):
                os.remove(path)

        # The 1st iteration is to measure the compilation time without engine caching
        # The 2nd and 3rd iterations are to measure the compilation time with engine caching.
        # Since the 2nd iteration needs to compile and save the engine, it will be slower than the 1st iteration.
        # The 3rd iteration should be faster than the 1st iteration because it loads the cached engine.
        inputs = [torch.rand((128, 3, 224, 224)).to("cuda")]
        results = []
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for i in range(3):
            # remove timing cache and reset dynamo for engine caching messurement
            remove_timing_cache()
            torch._dynamo.reset()
            if i == 0:
                cache_built_engines = False
                reuse_cached_engines = False
            else:
                cache_built_engines = True
                reuse_cached_engines = True

            torch.cuda.synchronize()
            start.record()
            trt_gm = torch_trt.dynamo.compile(
                exp_program,
                tuple(inputs),
                min_block_size=1,
                immutable_weights=False,
                cache_built_engines=cache_built_engines,
                reuse_cached_engines=reuse_cached_engines,
                engine_cache_dir=engine_cache_dir,
            )
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            results.append(trt_gm(*inputs))

        cos_sim = cosine_similarity(results[0], results[1])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(results[1], results[2])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assertions.assertTrue(
            times[0] > times[2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {times[0]} ms, time taken with engine caching: {times[2]} ms",
        )

    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_dynamo_compile_with_custom_engine_cache(self):
        model = models.resnet18(pretrained=True).eval().to("cuda")

        custom_engine_cache = MyEngineCache()

        example_inputs = (torch.randn((100, 3, 224, 224)).to("cuda"),)
        # Mark the dim0 of inputs as dynamic
        batch = torch.export.Dim("batch", min=1, max=200)
        exp_program = torch.export.export(
            model, args=example_inputs, dynamic_shapes={"x": {0: batch}}
        )

        # The 1st iteration is to measure the compilation time without engine caching
        # The 2nd and 3rd iterations are to measure the compilation time with engine caching.
        # Since the 2nd iteration needs to compile and save the engine, it will be slower than the 1st iteration.
        # The 3rd iteration should be faster than the 1st iteration because it loads the cached engine.
        inputs = [torch.rand((128, 3, 224, 224)).to("cuda")]
        results = []
        for i in range(3):
            if i == 0:
                cache_built_engines = False
                reuse_cached_engines = False
            else:
                cache_built_engines = True
                reuse_cached_engines = True

            trt_gm = torch_trt.dynamo.compile(
                exp_program,
                tuple(inputs),
                min_block_size=1,
                immutable_weights=False,
                cache_built_engines=cache_built_engines,
                reuse_cached_engines=reuse_cached_engines,
                custom_engine_cache=custom_engine_cache,
            )
            results.append(trt_gm(*inputs))

        cos_sim = cosine_similarity(results[0], results[1])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(results[1], results[2])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assert_hit_counts(custom_engine_cache, 1)

    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    def test_cache_hit_with_a_calibration_dataloader(self):
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU())
        model = model.eval().to("cuda")
        x = torch.randn(4, 16, device="cuda")
        # A lambda collate_fn cannot be pickled, as a saved engine's settings are.
        loader = torch.utils.data.DataLoader(
            [x], batch_size=None, collate_fn=lambda batch: (batch,)
        )
        with tempfile.TemporaryDirectory() as engine_cache_dir:
            custom_engine_cache = MyEngineCache()
            outputs = []
            for _ in range(2):
                trt_gm = torch_trt.dynamo.compile(
                    torch.export.export(model, (x,)),
                    (x,),
                    min_block_size=1,
                    immutable_weights=False,
                    cache_built_engines=True,
                    reuse_cached_engines=True,
                    custom_engine_cache=custom_engine_cache,
                    enable_autocast=True,
                    autocast_low_precision_type=torch.float16,
                    autocast_calibration_dataloader=loader,
                )
                outputs.append(trt_gm(x))
        assert_hit_counts(custom_engine_cache, 1, entries=1)
        torch.testing.assert_close(outputs[1], outputs[0])

    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_dynamo_compile_change_input_shape(self):
        """Runs compilation 3 times, the cache should miss each time"""
        model = models.resnet18(pretrained=True).eval().to("cuda")
        # Mark the dim0 of inputs as dynamic

        custom_engine_cache = MyEngineCache()

        for i in range(3):
            inputs = (torch.rand((4 * (i + 1), 3, 224, 224)).to("cuda"),)
            trt_gm = torch_trt.dynamo.compile(
                torch.export.export(model, args=inputs),
                inputs=inputs,
                min_block_size=1,
                immutable_weights=False,
                cache_built_engines=True,
                reuse_cached_engines=True,
                custom_engine_cache=custom_engine_cache,
            )

        assert_hit_counts(custom_engine_cache, 0, entries=3)

    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_torch_compile_with_default_disk_engine_cache(self):
        # Custom Engine Cache
        model = models.resnet18(pretrained=True).eval().to("cuda")

        engine_cache_dir = "/tmp/test_torch_compile_with_default_disk_engine_cache"
        if os.path.exists(engine_cache_dir):
            shutil.rmtree(engine_cache_dir)

        def remove_timing_cache(path=TIMING_CACHE_PATH):
            if os.path.exists(path):
                os.remove(path)

        # The 1st iteration is to measure the compilation time without engine caching
        # The 2nd and 3rd iterations are to measure the compilation time with engine caching.
        # Since the 2nd iteration needs to compile and save the engine, it will be slower than the 1st iteration.
        # The 3rd iteration should be faster than the 1st iteration because it loads the cached engine.
        inputs = [torch.rand((100, 3, 224, 224)).to("cuda")]
        results = []
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for i in range(3):
            # remove timing cache and reset dynamo for engine caching measurement
            remove_timing_cache()
            torch._dynamo.reset()
            if i == 0:
                cache_built_engines = False
                reuse_cached_engines = False
            else:
                cache_built_engines = True
                reuse_cached_engines = True

            torch.cuda.synchronize()
            start.record()
            compiled_model = torch.compile(
                model,
                backend="tensorrt",
                options={
                    "min_block_size": 1,
                    "immutable_weights": False,
                    "cache_built_engines": cache_built_engines,
                    "reuse_cached_engines": reuse_cached_engines,
                    "engine_cache_dir": engine_cache_dir,
                },
            )
            results.append(compiled_model(*inputs))  # trigger the compilation
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

        cos_sim = cosine_similarity(results[0], results[1])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(results[1], results[2])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assertions.assertTrue(
            times[0] > times[2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {times[0]} ms, time taken with engine caching: {times[2]} ms",
        )

    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_torch_compile_with_custom_engine_cache(self):
        # Custom Engine Cache
        model = models.resnet18(pretrained=True).eval().to("cuda")

        custom_engine_cache = MyEngineCache()
        # The 1st iteration is to measure the compilation time without engine caching
        # The 2nd and 3rd iterations are to measure the compilation time with engine caching.
        # Since the 2nd iteration needs to compile and save the engine, it will be slower than the 1st iteration.
        # The 3rd iteration should be faster than the 1st iteration because it loads the cached engine.
        inputs = [torch.rand((100, 3, 224, 224)).to("cuda")]
        results = []
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for i in range(3):
            if i == 0:
                cache_built_engines = False
                reuse_cached_engines = False
            else:
                cache_built_engines = True
                reuse_cached_engines = True

            start.record()
            compiled_model = torch.compile(
                model,
                backend="tensorrt",
                options={
                    "min_block_size": 1,
                    "immutable_weights": False,
                    "cache_built_engines": cache_built_engines,
                    "reuse_cached_engines": reuse_cached_engines,
                    "custom_engine_cache": custom_engine_cache,
                },
            )
            results.append(compiled_model(*inputs))  # trigger the compilation
            end.record()
            torch.cuda.synchronize()
            torch._dynamo.reset()
            times.append(start.elapsed_time(end))

        cos_sim = cosine_similarity(results[0], results[1])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(results[1], results[2])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assert_hit_counts(custom_engine_cache, 1)

    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_torch_trt_compile_change_input_shape(self):
        # Custom Engine Cache
        model = models.resnet18(pretrained=True).eval().to("cuda")
        custom_engine_cache = MyEngineCache()
        for i in range(3):
            inputs = [torch.rand((4 * (i + 1), 3, 224, 224)).to("cuda")]
            compiled_model = torch_trt.compile(
                model,
                inputs=inputs,
                **{
                    "min_block_size": 1,
                    "immutable_weights": False,
                    "cache_built_engines": True,
                    "reuse_cached_engines": True,
                    "custom_engine_cache": custom_engine_cache,
                },
            )
            compiled_model(*inputs)
        assert_hit_counts(custom_engine_cache, 0, entries=3)

    def test_torch_compile_graph_break(self):
        class MyModel(torch.nn.Module):
            def forward(self, x):
                x = x + x
                x = x + x
                x = torch.ops.aten.relu.default(x)
                x = x + x
                x = x + x
                x = torch.ops.aten.relu.default(x)
                x = x + x
                x = x + x
                return x

        model = MyModel().eval().cuda()
        custom_engine_cache = MyEngineCache()
        inputs = [torch.rand((3, 3, 224, 224)).to("cuda")]
        for i in range(3):
            compiled_model = torch.compile(
                model,
                backend="tensorrt",
                options={
                    "min_block_size": 1,
                    "immutable_weights": False,
                    "cache_built_engines": True,
                    "reuse_cached_engines": True,
                    "custom_engine_cache": custom_engine_cache,
                    "torch_executed_ops": {"torch.ops.aten.relu.default"},
                },
            )
            compiled_model(*inputs)

        assert_hit_counts(custom_engine_cache, 2)

    def test_isomorphic_graphs(self):
        class MyModel1(torch.nn.Module):
            def forward(self, a, b):
                return a + b

        class MyModel2(torch.nn.Module):
            def forward(self, c, d):
                return c + d

        model1 = MyModel1().eval().cuda()
        model2 = MyModel2().eval().cuda()

        inputs1 = (torch.randn((2, 3)).to("cuda"), torch.randn((2, 3)).to("cuda"))
        inputs2 = (torch.randn((2, 3)).to("cuda"), torch.randn((2, 3)).to("cuda"))

        exp_program1 = torch.export.export(model1, args=inputs1)
        exp_program2 = torch.export.export(model2, args=inputs2)

        input_specs1 = (
            torch_trt.Input(
                min_shape=(1, 3),
                opt_shape=(2, 3),
                max_shape=(10, 3),
            ),
        )

        input_specs2 = (
            torch_trt.Input(
                min_shape=(1, 3),
                opt_shape=(2, 3),
                max_shape=(10, 3),
            ),
        )

        settings1 = CompilationSettings(
            cache_built_engines=True, reuse_cached_engines=True
        )

        settings2 = CompilationSettings(
            cache_built_engines=True, reuse_cached_engines=True
        )

        hash1 = EngineCache.get_hash(exp_program1.module(), input_specs1, settings1)
        hash2 = EngineCache.get_hash(exp_program2.module(), input_specs2, settings2)

        assertions.assertEqual(hash1, hash2)

    def test_graphs_that_differ_in_more_than_weight_values_are_not_equal(self):
        class Permute(torch.nn.Module):
            def __init__(self, dims):
                super().__init__()
                self.dims = dims

            def forward(self, x):
                return x.permute(self.dims)

        class Scale(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.register_buffer("w", torch.ones(3, dtype=dtype, device="cuda"))

            def forward(self, x):
                return x * self.w

        class Cond(torch.nn.Module):
            def __init__(self, branch):
                super().__init__()
                self.branch = branch

            def forward(self, x):
                return torch.cond(x.sum() > 0, self.branch, lambda t: -t, (x,))

        x = torch.randn(3, 3, device="cuda")
        pairs = {
            "argument": (Permute((0, 1)), Permute((1, 0))),
            "cond branch": (Cond(lambda t: t.sin()), Cond(lambda t: t.cos())),
            "weight shape": (
                torch.nn.Linear(3, 4).cuda(),
                torch.nn.Linear(3, 5).cuda(),
            ),
            # A converter can build other layers for another weight dtype.
            "weight dtype": (Scale(torch.float32), Scale(torch.float16)),
        }
        for name, models in pairs.items():
            with self.subTest(name):
                hashes = {
                    EngineCache.get_hash(
                        torch.export.export(model, (x,)).module(),
                        (torch_trt.Input(shape=(3, 3)),),
                        CompilationSettings(),
                    )
                    for model in models
                }
                self.assertEqual(len(hashes), 2)

    def test_graphs_that_differ_in_static_sizes_or_inner_dtypes_are_not_equal(self):
        # A converter can build the graph's static sizes or the dtype of a node inside
        # the graph into the engine, and neither shows in a dynamic input spec.
        class Halve(torch.nn.Module):
            def forward(self, x):
                return x / 2

        spec = (
            torch_trt.Input(
                min_shape=(1, 1, 4, 4),
                opt_shape=(1, 1, 8, 8),
                max_shape=(1, 1, 16, 16),
                dtype=torch.uint8,
            ),
        )

        def get_hash(size, default_dtype):
            previous = torch.get_default_dtype()
            torch.set_default_dtype(default_dtype)
            try:
                exported = torch.export.export(
                    Halve(), (torch.zeros(1, 1, size, size, dtype=torch.uint8),)
                )
            finally:
                torch.set_default_dtype(previous)
            return BaseEngineCache.get_hash(
                exported.module(), spec, CompilationSettings()
            )

        expected = get_hash(8, torch.float32)
        others = {
            "static size": get_hash(12, torch.float32),
            "inner dtype": get_hash(8, torch.float64),
        }
        for name, other in others.items():
            with self.subTest(name):
                self.assertNotEqual(other, expected)

    # @unittest.skip("benchmark on small models")
    @unittest.skipIf(
        torch_trt.ENABLED_FEATURES.tensorrt_rtx,
        "TensorRT-RTX compiles without build-time autotuning, so engine caching does not speed up compilation",
    )
    @unittest.skipIf(
        not torch_trt.ENABLED_FEATURES.refit,
        "Engine caching requires refit feature that is not supported in Python 3.13 or higher",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"), "torchvision not installed"
    )
    def test_caching_small_model(self):
        from torch_tensorrt.dynamo._refit import refit_module_weights

        model = models.resnet18(pretrained=True).eval().to("cuda")

        engine_cache_dir = "/tmp/test_caching_small_model"
        if os.path.exists(engine_cache_dir):
            shutil.rmtree(engine_cache_dir)

        # Do not use the global timing cache here.  Pytest-xdist workers share it,
        # and Windows does not allow one worker to remove it while another has it
        # open.
        timing_cache_path = os.path.join(engine_cache_dir, "timing_cache.bin")

        def remove_timing_cache(path=timing_cache_path):
            if os.path.exists(path):
                os.remove(path)

        inputs = (torch.rand((100, 3, 224, 224)).to("cuda"),)
        exp_program = torch.export.export(model, args=inputs)

        # warm up
        trt_gm = torch_trt.dynamo.compile(
            exp_program,
            inputs,
            min_block_size=1,
            immutable_weights=False,
            cache_built_engines=False,
            reuse_cached_engines=False,
            strip_engine_weights=False,
            refit_identical_engine_weights=False,
            timing_cache_path=timing_cache_path,
        )
        torch.cuda.empty_cache()

        compile_times = [[] for _ in range(3)]
        inference_times = [[] for _ in range(3)]
        results = [[] for _ in range(3)]
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        interval = 3
        for i in range(interval * 3):
            if i < interval:
                # non-refittable
                immutable_weights = True
                strip_engine_weights = False
                refit_identical_engine_weights = False
                cache_built_engines = reuse_cached_engines = False
                # continue
            elif i < interval * 2:
                # REFIT w/ engine caching
                immutable_weights = False
                strip_engine_weights = False
                refit_identical_engine_weights = False
                cache_built_engines = reuse_cached_engines = True
                # continue
            else:
                # REFIT_IDENTICAL w/ engine caching
                immutable_weights = False
                strip_engine_weights = False
                refit_identical_engine_weights = True
                cache_built_engines = reuse_cached_engines = True
                # continue

            if i % interval == 0:
                remove_timing_cache()

            torch._dynamo.reset()

            torch.cuda.synchronize()
            start.record()

            trt_gm = torch_trt.dynamo.compile(
                exp_program,
                tuple(inputs),
                min_block_size=1,
                cache_built_engines=cache_built_engines,
                reuse_cached_engines=reuse_cached_engines,
                engine_cache_dir=engine_cache_dir,
                engine_cache_size=1 << 40,
                immutable_weights=immutable_weights,
                strip_engine_weights=strip_engine_weights,
                refit_identical_engine_weights=refit_identical_engine_weights,
                timing_cache_path=timing_cache_path,
            )

            if strip_engine_weights:
                trt_gm = refit_module_weights(trt_gm, exp_program)

            end.record()
            torch.cuda.synchronize()
            compile_times[i // interval].append(start.elapsed_time(end))

            # inference
            torch.cuda.synchronize()
            start.record()
            out = trt_gm(*inputs)
            end.record()
            torch.cuda.synchronize()
            inference_times[i // interval].append(start.elapsed_time(end))

            results[i // interval].append(out)

            torch.cuda.empty_cache()

        cos_sim = cosine_similarity(torch.stack(results[0]), torch.stack(results[1]))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(torch.stack(results[1]), torch.stack(results[2]))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assertions.assertTrue(
            compile_times[1][0] > compile_times[1][1],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[1][0]} ms, time taken with engine caching: {compile_times[1][1]} ms",
        )

        assertions.assertTrue(
            compile_times[1][0] > compile_times[1][2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[1][0]} ms, time taken with engine caching: {compile_times[1][2]} ms",
        )

        assertions.assertTrue(
            compile_times[2][0] > compile_times[2][1],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[2][0]} ms, time taken with engine caching: {compile_times[2][1]} ms",
        )

        assertions.assertTrue(
            compile_times[2][0] > compile_times[2][2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[2][0]} ms, time taken with engine caching: {compile_times[2][2]} ms",
        )

        assertions.assertTrue(
            compile_times[0][2] > compile_times[1][2],
            msg=f"Engine caching is slower than recompiling a non-refittable engine. Recompile a non-refittable engine: {compile_times[0][2]} ms, time taken with engine caching: {compile_times[1][2]} ms",
        )

        assertions.assertTrue(
            compile_times[0][2] > compile_times[2][2],
            msg=f"Engine caching is slower than recompiling a non-refittable engine. Recompile a non-refittable engine: {compile_times[0][2]} ms, time taken with engine caching: {compile_times[2][2]} ms",
        )

    @unittest.skip("benchmark on llama2")
    def test_caching_llama2_model(self):
        import torch
        from torch_tensorrt.dynamo._refit import refit_module_weights
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            StoppingCriteriaList,
        )
        from transformers.generation.stopping_criteria import (
            EosTokenCriteria,
            MaxLengthCriteria,
        )

        def export_llm(model, inputs, min_seq_len=1, max_seq_len=16):
            """
            Exports the LLM model into an ExportedProgram with dynamic shapes.
            In the case of guard failures due to some PyTorch kernel implements, we also
            try to re-export the graph by expressing them as runtime assert nodes
            """
            with torch.no_grad():
                # max=1024 has contraint violation error. https://github.com/pytorch/pytorch/issues/125604
                seq_len = torch.export.Dim("seq_len", min=min_seq_len, max=max_seq_len)
                try:
                    print("Trying to export the model using torch.export.export()..")
                    # strict=False only enables aotautograd tracing and excludes dynamo.
                    ep = torch.export.export(
                        model, (inputs,), dynamic_shapes=({1: seq_len},), strict=False
                    )
                except:
                    print(
                        "Trying torch.export._trace._export to trace the graph since torch.export.export() failed"
                    )
                    # This API is used to express the constraint violation guards as asserts in the graph.
                    ep = torch.export._trace._export(
                        model,
                        (inputs,),
                        dynamic_shapes=({1: seq_len},),
                        strict=False,
                        prefer_deferred_runtime_asserts_over_guards=True,
                    )

            return ep

        def generate(model, input_seq, max_tokens, eos_token_id):
            """
            Greedy decoding of the model. This generates up to max_tokens.
            """
            # Max length of output seq = current input_seq length + max_tokens allowed to generate
            max_output_seq_length = input_seq.shape[1] + max_tokens
            stopping_criteria = StoppingCriteriaList(
                [
                    MaxLengthCriteria(max_length=max_output_seq_length),
                    EosTokenCriteria(eos_token_id=eos_token_id),
                ]
            )

            while True:
                outputs = model(input_seq)
                logits = outputs.logits
                next_token_logits = logits[:, -1, :]
                next_tokens = torch.argmax(next_token_logits, dim=-1)
                input_seq = torch.cat([input_seq, next_tokens[:, None]], dim=-1)
                # TODO: Handle batch in this check
                if stopping_criteria(input_seq, logits).item():
                    break

            return input_seq

        MAX_TOKENS = 32
        DEVICE = torch.device("cuda:0")

        llama_path = "meta-llama/Llama-2-7b-chat-hf"
        with torch.no_grad():
            model = AutoModelForCausalLM.from_pretrained(
                llama_path, use_cache=False, attn_implementation="eager"
            ).eval()

        tokenizer = AutoTokenizer.from_pretrained(llama_path)

        prompt = "What is dynamic programming?"
        model_inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = model_inputs.input_ids

        llama2_ep = export_llm(model, input_ids, max_seq_len=64)

        engine_cache_dir = "/tmp/test_caching_llama2_model"
        if os.path.exists(engine_cache_dir):
            shutil.rmtree(engine_cache_dir)

        timing_cache_path = os.path.join(
            engine_cache_dir, "llama2_timing_cache_original.bin"
        )

        def remove_timing_cache(path=timing_cache_path):
            if os.path.exists(path):
                os.remove(path)

        input_ids = input_ids.to(DEVICE)

        # warm up
        trt_gm = torch_trt.dynamo.compile(
            llama2_ep,
            inputs=[input_ids],
            min_block_size=1,
            immutable_weights=False,
            truncate_double=True,
            device=DEVICE,
            disable_tf32=True,
            cache_built_engines=False,
            reuse_cached_engines=False,
            strip_engine_weights=False,
            refit_identical_engine_weights=False,
            timing_cache_path=timing_cache_path,
        )
        torch.cuda.empty_cache()

        compile_times = [[] for _ in range(3)]
        inference_times = [[] for _ in range(3)]
        results = [[] for _ in range(3)]
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        interval = 3
        for i in range(interval * 3):
            if i < interval:
                # non-refittable
                immutable_weights = True
                strip_engine_weights = False
                refit_identical_engine_weights = False
                cache_built_engines = reuse_cached_engines = False
            elif i < interval * 2:
                # REFIT w/ engine caching
                immutable_weights = False
                strip_engine_weights = False
                refit_identical_engine_weights = False
                cache_built_engines = reuse_cached_engines = True
            else:
                # REFIT_IDENTICAL w/ engine caching
                immutable_weights = False
                strip_engine_weights = False
                refit_identical_engine_weights = True
                cache_built_engines = reuse_cached_engines = True

            if i % interval == 0:
                remove_timing_cache()

            torch._dynamo.reset()

            torch.cuda.synchronize()
            start.record()

            trt_gm = torch_trt.dynamo.compile(
                llama2_ep,
                inputs=[input_ids],
                min_block_size=1,
                truncate_double=True,
                device=DEVICE,
                disable_tf32=True,
                cache_built_engines=cache_built_engines,
                reuse_cached_engines=reuse_cached_engines,
                engine_cache_dir=engine_cache_dir,
                engine_cache_size=1 << 40,
                immutable_weights=immutable_weights,
                strip_engine_weights=strip_engine_weights,
                refit_identical_engine_weights=refit_identical_engine_weights,
                timing_cache_path=timing_cache_path,
            )

            if strip_engine_weights:
                trt_gm = refit_module_weights(trt_gm, llama2_ep)

            end.record()
            torch.cuda.synchronize()

            compile_times[i // interval].append(start.elapsed_time(end))

            # inference
            torch.cuda.synchronize()
            start.record()

            trt_gen_tokens = generate(
                trt_gm, input_ids, MAX_TOKENS, tokenizer.eos_token_id
            )
            # trt_gen_text = tokenizer.batch_decode(
            #     trt_gen_tokens,
            #     skip_special_tokens=True,
            #     clean_up_tokenization_spaces=False,
            # )[0],
            results[i // interval].append(trt_gen_tokens)

            end.record()
            torch.cuda.synchronize()

            inference_times[i // interval].append(start.elapsed_time(end))

            torch.cuda.empty_cache()

        cos_sim = cosine_similarity(torch.stack(results[0]), torch.stack(results[1]))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[0] doesn't match with results[1]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        cos_sim = cosine_similarity(torch.stack(results[1]), torch.stack(results[2]))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"results[1] doesn't match with results[2]. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        assertions.assertTrue(
            compile_times[1][0] > compile_times[1][1],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[1][0]} ms, time taken with engine caching: {compile_times[1][1]} ms",
        )

        assertions.assertTrue(
            compile_times[1][0] > compile_times[1][2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[1][0]} ms, time taken with engine caching: {compile_times[1][2]} ms",
        )

        assertions.assertTrue(
            compile_times[2][0] > compile_times[2][1],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[2][0]} ms, time taken with engine caching: {compile_times[2][1]} ms",
        )

        assertions.assertTrue(
            compile_times[2][0] > compile_times[2][2],
            msg=f"Engine caching didn't speed up the compilation. Time taken without engine caching: {compile_times[2][0]} ms, time taken with engine caching: {compile_times[2][2]} ms",
        )

        assertions.assertTrue(
            compile_times[0][2] > compile_times[1][2],
            msg=f"Engine caching is slower than recompiling a non-refittable engine. Recompile a non-refittable engine: {compile_times[0][2]} ms, time taken with engine caching: {compile_times[1][2]} ms",
        )

        assertions.assertTrue(
            compile_times[0][2] > compile_times[2][2],
            msg=f"Engine caching is slower than recompiling a non-refittable engine. Recompile a non-refittable engine: {compile_times[0][2]} ms, time taken with engine caching: {compile_times[2][2]} ms",
        )


class TestAliasedIOCacheRoundTrip(TestCase):
    """``aliased_io`` must survive the cache, or a cache hit changes output arity.

    When TensorRT writes a buffer in place it appends the aliased output as a network
    output, and ``TorchTensorRTModule.forward`` uses ``aliased_io`` to hide that
    plumbing again. If the cache drops the map, the guard is skipped and the internal
    tensor leaks into the caller's return value.
    """

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_cache_hit_keeps_aliased_io_and_output_arity(self):
        """End to end: the second (cache-hit) compile must match the first."""

        class M(torch.nn.Module):
            def forward(self, cache, update):
                cache[:, :, 3:4, :] = update
                return cache.sum()

        args = (
            torch.zeros(2, 4, 16, 8, device="cuda"),
            torch.ones(2, 4, 1, 8, device="cuda") * 7.0,
        )
        ep = torch.export.export(M().cuda(), args)

        engine_cache_dir = "/tmp/test_aliased_io_engine_cache"
        if os.path.exists(engine_cache_dir):
            shutil.rmtree(engine_cache_dir)

        def _compile():
            return torch_trt.dynamo.compile(
                ep,
                inputs=list(args),
                min_block_size=1,
                # Required, not incidental: both cache paths are gated on
                # `not settings.immutable_weights` and the default is immutable, so
                # without this nothing is stored, nothing is pulled, and the second
                # compile below is a second fresh build. The test would then pass
                # whether or not aliased_io survives the cache.
                immutable_weights=False,
                cache_built_engines=True,
                reuse_cached_engines=True,
                engine_cache_dir=engine_cache_dir,
            )

        def _aliased_io(compiled):
            for _name, mod in compiled.named_modules():
                if hasattr(mod, "aliased_io") and mod.aliased_io:
                    return dict(mod.aliased_io)
            return {}

        fresh = _compile()
        fresh_aliased = _aliased_io(fresh)
        # Guard the guard: if the fresh build records nothing there is nothing to lose.
        self.assertEqual(len(fresh_aliased), 1)
        # And prove the cache was actually populated. Without this, a configuration
        # that silently disables caching turns the second compile into another fresh
        # build and the assertions below stop testing anything.
        self.assertTrue(
            os.path.isdir(engine_cache_dir) and os.listdir(engine_cache_dir),
            msg=f"first compile wrote no engine cache entry to {engine_cache_dir}",
        )
        fresh_out = fresh(*[a.clone() for a in args])

        cached = _compile()
        self.assertEqual(_aliased_io(cached), fresh_aliased)

        cached_out = cached(*[a.clone() for a in args])
        n_fresh = len(fresh_out) if isinstance(fresh_out, tuple) else 1
        n_cached = len(cached_out) if isinstance(cached_out, tuple) else 1
        self.assertEqual(n_cached, n_fresh)


def _save_and_measure(directory, max_size, worker, saves, barrier, results):
    """A process of test_saves_from_several_processes_stay_within_the_size."""
    store = DiskBlobStore(directory, max_size)
    barrier.wait()
    peak = 0
    for index in range(saves):
        store.save(f"w{worker}_{index}", b"x" * 40)
        peak = max(peak, store.used_size)
    results.put(peak)


def _hold_the_lock(path, locked, release):
    with FileLock(path):
        locked.set()
        release.wait(timeout=60)


class TestDiskBlobStore(TestCase):
    """Storage and LRU eviction of DiskBlobStore, without building engines."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _names(self):
        # Not the lock file, which every save makes.
        return sorted(path.name for path in self.dir.iterdir() if path.name != ".lock")

    def _set_mtime(self, key, seconds_ago):
        self._set_mtime_of(self.dir / f"{key}.blob", seconds_ago)

    def _set_mtime_of(self, path, seconds_ago):
        stamp = time.time() - seconds_ago
        os.utime(path, (stamp, stamp))

    def test_entries_are_flat_files(self):
        cache = DiskBlobStore(self.dir, 1000)
        cache.save("a", b"x" * 10)
        self.assertEqual(self._names(), ["a.blob"])
        self.assertEqual(cache.load("a"), b"x" * 10)
        self.assertIsNone(cache.load("missing"))

    def test_load_updates_recency_so_eviction_is_lru(self):
        cache = DiskBlobStore(self.dir, 100)
        cache.save("a", b"x" * 40)
        cache.save("b", b"x" * 40)
        self._set_mtime("a", 200)
        self._set_mtime("b", 100)
        # "a" was written first but used last, so "b" is evicted.
        self.assertIsNotNone(cache.load("a"))
        cache.save("c", b"x" * 40)
        self.assertEqual(self._names(), ["a.blob", "c.blob"])

    def test_equal_size_overwrite_at_capacity_evicts_nothing(self):
        cache = DiskBlobStore(self.dir, 80)
        cache.save("a", b"x" * 40)
        cache.save("b", b"x" * 40)
        cache.save("b", b"y" * 40)
        self.assertEqual(self._names(), ["a.blob", "b.blob"])
        self.assertEqual(cache.load("b"), b"y" * 40)

    def test_a_larger_overwrite_evicts_others_not_the_entry_itself(self):
        cache = DiskBlobStore(self.dir, 100)
        cache.save("a", b"x" * 40)
        cache.save("b", b"x" * 40)
        # "b" is the least recently used, but it is the one being replaced.
        self._set_mtime("b", 200)
        self._set_mtime("a", 100)
        cache.save("b", b"y" * 80)
        self.assertEqual(self._names(), ["b.blob"])
        self.assertEqual(cache.load("b"), b"y" * 80)

    def test_an_entry_larger_than_a_lowered_limit_can_be_replaced(self):
        DiskBlobStore(self.dir, 1000).save("a", b"x" * 200)
        cache = DiskBlobStore(self.dir, 100)
        cache.save("a", b"y" * 50)
        self.assertEqual(cache.load("a"), b"y" * 50)

    def test_new_instance_accounts_for_existing_entries(self):
        first = DiskBlobStore(self.dir, 100)
        first.save("a", b"x" * 40)
        first.save("b", b"x" * 40)
        self._set_mtime("a", 200)
        self._set_mtime("b", 100)

        second = DiskBlobStore(self.dir, 100)
        self.assertEqual(second.available_size, 20)
        second.save("c", b"x" * 40)
        # Evicting one earlier entry frees enough room; the other stays.
        self.assertEqual(self._names(), ["b.blob", "c.blob"])
        self.assertEqual(second.available_size, 20)

    def test_other_files_in_the_directory_are_left_alone(self):
        timing_cache = self.dir / "timing_cache.bin"
        timing_cache.write_bytes(b"t" * 500)
        cache = DiskBlobStore(self.dir, 100)
        self.assertEqual(cache.available_size, 100)
        cache.save("a", b"x" * 60)
        cache.save("b", b"x" * 60)
        self.assertTrue(timing_cache.exists())
        self.assertEqual(self._names(), ["b.blob", "timing_cache.bin"])

    def test_save_leaves_no_temporary_files(self):
        cache = DiskBlobStore(self.dir, 1000)
        cache.save("a", b"x" * 10)
        cache.save("a", b"y" * 10)
        self.assertEqual(self._names(), ["a.blob"])
        self.assertEqual(cache.load("a"), b"y" * 10)

    def test_blob_larger_than_cache_is_not_saved(self):
        cache = DiskBlobStore(self.dir, 10)
        cache.save("a", b"x" * 5)
        cache.save("big", b"x" * 11)
        self.assertEqual(self._names(), ["a.blob"])

    def test_a_save_after_the_directory_was_removed_makes_it_again(self):
        cache = DiskBlobStore(self.dir / "cache", 100)
        cache.save("a", b"x" * 10)
        shutil.rmtree(self.dir / "cache")
        cache.save("b", b"x" * 10)
        self.assertEqual(cache.load("b"), b"x" * 10)

    def test_a_lookup_of_an_unreadable_entry_is_a_miss(self):
        cache = DiskBlobStore(self.dir, 100)
        (self.dir / "dir.blob").mkdir()
        self.assertIsNone(cache.load("dir"))

    def test_an_interrupted_save_leaves_no_temporary_file(self):
        cache = DiskBlobStore(self.dir, 100)
        with mock.patch.object(Path, "replace", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                cache.save("a", b"x" * 10)
        self.assertEqual(self._names(), [])

    @unittest.skipIf(platform.system() == "Windows", "the workers are forked")
    def test_saves_from_several_processes_stay_within_the_size(self):
        # Every save needs an eviction once the directory is full, so without the
        # lock two processes pass the size check together and both add an entry.
        max_size, workers, saves = 100, 4, 40
        context = multiprocessing.get_context("fork")
        barrier, results = context.Barrier(workers), context.Queue()
        processes = [
            context.Process(
                target=_save_and_measure,
                args=(self.dir, max_size, worker, saves, barrier, results),
            )
            for worker in range(workers)
        ]
        for process in processes:
            process.start()
        peaks = [results.get(timeout=120) for _ in processes]
        for process in processes:
            process.join(timeout=60)
            self.assertEqual(process.exitcode, 0)

        self.assertLessEqual(max(peaks), max_size)
        store = DiskBlobStore(self.dir, max_size)
        self.assertLessEqual(store.used_size, max_size)
        self.assertFalse(list(self.dir.glob("*.tmp")))

    @unittest.skipIf(platform.system() == "Windows", "the holder is forked")
    def test_a_save_gives_up_when_another_process_holds_the_lock(self):
        cache = DiskBlobStore(self.dir, 100)
        cache._LOCK_TIMEOUT = 0.1
        context = multiprocessing.get_context("fork")
        locked, release = context.Event(), context.Event()
        holder = context.Process(
            target=_hold_the_lock, args=(self.dir / cache._LOCK_NAME, locked, release)
        )
        holder.start()
        try:
            self.assertTrue(locked.wait(timeout=60))
            cache.save("a", b"x" * 10)
            self.assertEqual(self._names(), [])
            self.assertIsNone(cache.load("a"))
        finally:
            release.set()
            holder.join(timeout=60)
        cache.save("a", b"x" * 10)
        self.assertEqual(cache.load("a"), b"x" * 10)

    def test_a_store_does_not_make_its_directory_until_the_first_save(self):
        directory = self.dir / "a" / "b"
        cache = DiskBlobStore(directory, 100)
        self.assertFalse(directory.exists())
        self.assertIsNone(cache.load("a"))
        self.assertEqual(cache.available_size, 100)
        cache.save("a", b"x" * 10)
        self.assertTrue((directory / "a.blob").exists())

    def test_a_store_that_cannot_make_its_directory_skips_the_save(self):
        (self.dir / "file").write_bytes(b"")
        cache = DiskBlobStore(self.dir / "file" / "cache", 100)
        cache.save("a", b"x" * 10)
        self.assertIsNone(cache.load("a"))

    def test_a_load_does_not_recreate_an_entry_evicted_after_the_read(self):
        cache = DiskBlobStore(self.dir, 100)
        cache.save("a", b"x" * 10)

        def evicted_by_another_process(path, *args, **kwargs):
            Path(path).unlink()
            raise FileNotFoundError(path)

        with mock.patch("os.utime", side_effect=evicted_by_another_process):
            self.assertEqual(cache.load("a"), b"x" * 10)
        self.assertEqual(self._names(), [])

    def test_a_stale_temporary_file_counts_and_is_evicted(self):
        cache = DiskBlobStore(self.dir, 100)
        stale = self.dir / "killedXYZ.tmp"
        stale.write_bytes(b"t" * 70)
        self._set_mtime_of(stale, 2 * cache._STALE_TMP_SECONDS)
        self.assertEqual(cache.available_size, 30)
        cache.save("a", b"x" * 50)
        self.assertEqual(self._names(), ["a.blob"])

    def test_a_recent_temporary_file_is_not_counted_or_evicted(self):
        # It may be a save in progress in another process.
        cache = DiskBlobStore(self.dir, 100)
        recent = self.dir / "writingXYZ.tmp"
        recent.write_bytes(b"t" * 70)
        self.assertEqual(cache.available_size, 100)
        cache.save("a", b"x" * 90)
        self.assertEqual(self._names(), ["a.blob", "writingXYZ.tmp"])

    def test_clear_cache_evicts_least_recently_used(self):
        cache = DiskBlobStore(self.dir, 100)
        cache.save("a", b"x" * 40)
        cache.save("b", b"x" * 40)
        self._set_mtime("a", 200)
        self._set_mtime("b", 100)
        cache.clear_cache(50)
        self.assertEqual(self._names(), ["b.blob"])

    def test_an_override_of_clear_cache_decides_what_a_save_evicts(self):
        class KeepEverything(DiskBlobStore):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = []

            def clear_cache(self, needed_min_size, directory=None, keep=frozenset()):
                self.calls.append((needed_min_size, directory))

        cache = KeepEverything(self.dir, 100)
        cache.save("a", b"x" * 60)
        cache.save("b", b"x" * 60)
        self.assertEqual(cache.calls, [(60, self.dir)])
        # Nothing was evicted, so "b" did not fit.
        self.assertEqual(self._names(), ["a.blob"])

    def test_a_store_ignores_entries_in_subdirectories(self):
        # A cache with its own budget keeps its entries in a subdirectory.
        cache = DiskBlobStore(self.dir, 100)
        nested = DiskBlobStore(self.dir / "nested", 100)
        nested.save("n", b"x" * 90)
        cache.save("a", b"x" * 90)
        self.assertEqual(self._names(), ["a.blob", "nested"])
        self.assertEqual(nested.load("n"), b"x" * 90)


class TestTorchTrtHome(TestCase):
    """Where the default caches live, following TORCH_HOME and HF_HOME."""

    def _home(self, env):
        names = ("TORCHTRT_HOME", "XDG_CACHE_HOME")
        cleared = {name: "" for name in names}
        with mock.patch.dict(os.environ, {**cleared, **env}):
            for name in names:
                if not os.environ[name]:
                    del os.environ[name]
            return torchtrt_home()

    def test_torchtrt_home_wins(self):
        self.assertEqual(
            self._home({"TORCHTRT_HOME": "/a", "XDG_CACHE_HOME": "/b"}), Path("/a")
        )

    def test_xdg_cache_home(self):
        self.assertEqual(
            self._home({"XDG_CACHE_HOME": "/b"}), Path("/b/torch_tensorrt")
        )

    def test_defaults_to_user_cache(self):
        self.assertEqual(self._home({}), Path.home() / ".cache" / "torch_tensorrt")

    def test_default_caches_live_under_home(self):
        home = Path(_defaults.TORCHTRT_HOME)
        self.assertEqual(Path(_defaults.ENGINE_CACHE_DIR), home)
        self.assertEqual(Path(_defaults.TIMING_CACHE_PATH).parent, home)
        self.assertEqual(Path(_defaults.RUNTIME_CACHE_PATH).parent, home)

    def test_a_home_that_cannot_be_found_falls_back_to_the_temp_dir(self):
        for error in (RuntimeError, KeyError, OSError):
            with tempfile.TemporaryDirectory() as temp_dir:
                with mock.patch.object(tempfile, "gettempdir", return_value=temp_dir):
                    with mock.patch.object(Path, "home", side_effect=error("no home")):
                        self.assertEqual(self._home({}).parent, Path(temp_dir))

    @unittest.skipIf(os.name != "posix", "Windows has a temp directory per user")
    def test_the_temp_dir_fallback_is_private_and_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            private = _private_temp_dir.__wrapped__(temp_dir)
            self.assertEqual(private.stat().st_mode & 0o777, 0o700)
            self.assertEqual(_private_temp_dir.__wrapped__(temp_dir), private)

    @unittest.skipIf(os.name != "posix", "Windows has a temp directory per user")
    def test_the_temp_dir_fallback_avoids_a_directory_others_control(self):
        uid = os.getuid()

        def open_to_others(path):
            path.mkdir()
            path.chmod(0o777)

        def symlink(path):
            target = path.parent / "target"
            target.mkdir(mode=0o700)
            path.symlink_to(target)

        def owned_by_another_user(path):
            path.mkdir(mode=0o700)

        for plant, current_uid in (
            (open_to_others, uid),
            (symlink, uid),
            (owned_by_another_user, uid + 1),
        ):
            with self.subTest(plant.__name__):
                with tempfile.TemporaryDirectory() as temp_dir:
                    planted = Path(temp_dir) / f"torch_tensorrt_private_{current_uid}"
                    plant(planted)
                    with mock.patch.object(os, "getuid", return_value=current_uid):
                        private = _private_temp_dir.__wrapped__(temp_dir)
                    self.assertNotEqual(private, planted)
                    self.assertFalse(private.is_symlink())
                    self.assertEqual(private.stat().st_mode & 0o777, 0o700)

    def test_the_home_is_not_made_when_it_is_looked_up(self):
        with tempfile.TemporaryDirectory() as parent:
            home = Path(parent) / "unmade"
            self.assertEqual(self._home({"TORCHTRT_HOME": str(home)}), home)
            self.assertFalse(home.exists())


class TestTimingCacheFile(TestCase):
    """The timing cache is optional, so its file never fails a build."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.interpreter = object.__new__(_TRTInterpreter.TRTInterpreter)
        self.config = mock.Mock()
        self.config.get_timing_cache.return_value.serialize.return_value = b"timings"
        # TensorRT-RTX has no timing cache.
        features = _TRTInterpreter.ENABLED_FEATURES._replace(tensorrt_rtx=False)
        patch = mock.patch.object(_TRTInterpreter, "ENABLED_FEATURES", features)
        patch.start()
        self.addCleanup(patch.stop)

    def _names(self):
        return [path.name for path in self.dir.iterdir()]

    def test_round_trip_leaves_only_the_cache_file(self):
        path = self.dir / "new" / "timing_cache.bin"
        self.interpreter._save_timing_cache(self.config, str(path))
        self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])
        self.interpreter._create_timing_cache(self.config, str(path))
        self.config.create_timing_cache.assert_called_once_with(b"timings")

    def test_a_directory_that_cannot_be_made_skips_the_save(self):
        # A file in place of the directory fails for root too.
        (self.dir / "file").write_bytes(b"")
        self.interpreter._save_timing_cache(self.config, str(self.dir / "file" / "t"))
        self.assertEqual(self._names(), ["file"])

    def test_a_failed_save_keeps_the_old_cache(self):
        path = self.dir / "timing_cache.bin"
        path.write_bytes(b"old")
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            self.interpreter._save_timing_cache(self.config, str(path))
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual(self._names(), [path.name])

    def test_an_unreadable_file_is_ignored(self):
        path = self.dir / "timing_cache.bin"
        path.write_bytes(b"old")
        with mock.patch("builtins.open", side_effect=PermissionError("denied")):
            self.interpreter._create_timing_cache(self.config, str(path))
        self.config.create_timing_cache.assert_called_once_with(b"")


class _Doubler(torch.nn.Module):
    def forward(self, x):
        return x * 2


class TestEngineCacheKey(TestCase):
    """The engine key covers what a serialized engine depends on."""

    def _hash(self, **settings):
        gm = torch.export.export(_Doubler(), (torch.randn(2, 3),)).module()
        specs = [torch_trt.Input((2, 3), dtype=torch.float32)]
        return EngineCache.get_hash(gm, specs, CompilationSettings(**settings))

    def test_key_changes_with_the_tensorrt_version(self):
        base = self._hash()
        with mock.patch.object(_engine_cache.trt, "__version__", "0.0.0"):
            self.assertNotEqual(self._hash(), base)

    def test_key_changes_with_the_torch_tensorrt_version(self):
        base = self._hash()
        with mock.patch.object(_engine_cache, "torch_tensorrt_version", "0.0.0"):
            self.assertNotEqual(self._hash(), base)

    def test_key_changes_with_the_gpu_architecture(self):
        base = self._hash()
        with mock.patch.object(
            _engine_cache, "_device_capability", return_value=(1, 0)
        ):
            self.assertNotEqual(self._hash(), base)

    def test_alternating_environments_build_once_each_then_hit(self):
        """A rolling upgrade (A, B, A, B) builds twice, then hits twice."""
        cache = EngineCache(MemoryBlobStore())
        specs = [torch_trt.Input((2, 3), dtype=torch.float32)]
        entry = (
            b"plan",
            ["x"],
            ["y"],
            specs,
            CompilationSettings(),
            False,
            False,
            {},
            [],
        )
        builds = hits = 0
        for version in ("A", "B", "A", "B"):
            with mock.patch.object(_engine_cache.trt, "__version__", version):
                key = self._hash()
                if cache.load(key) is None:
                    builds += 1
                    cache.save(key, entry)
                else:
                    hits += 1
        self.assertEqual((builds, hits), (2, 2))

    def _as_product(self, tensorrt_rtx: bool):
        features = _engine_cache.ENABLED_FEATURES._replace(tensorrt_rtx=tensorrt_rtx)
        return mock.patch.object(_engine_cache, "ENABLED_FEATURES", features)

    def test_version_compatible_key_keeps_the_tensorrt_version(self):
        base = self._hash(version_compatible=True)
        with mock.patch.object(_engine_cache.trt, "__version__", "0.0.0"):
            self.assertNotEqual(self._hash(version_compatible=True), base)

    def test_key_changes_with_the_tensorrt_product(self):
        with self._as_product(tensorrt_rtx=False):
            standard = self._hash()
        with self._as_product(tensorrt_rtx=True):
            self.assertNotEqual(self._hash(), standard)

    def test_key_changes_with_the_gpu_name(self):
        # Same compute capability, but another GPU model (L2 size, clocks, SMs).
        with mock.patch("torch.cuda.get_device_name", return_value="GPU A"):
            base = self._hash()
        with mock.patch("torch.cuda.get_device_name", return_value="GPU B"):
            self.assertNotEqual(self._hash(), base)

    def test_hardware_compatible_key_ignores_the_gpu_on_standard_tensorrt(self):
        with self._as_product(tensorrt_rtx=False):
            base = self._hash(hardware_compatible=True)
            with mock.patch.object(
                _engine_cache, "_device_capability", return_value=(1, 0, "other")
            ):
                self.assertEqual(self._hash(hardware_compatible=True), base)

    def test_hardware_compatible_key_keeps_the_gpu_on_tensorrt_rtx(self):
        with self._as_product(tensorrt_rtx=True):
            base = self._hash(hardware_compatible=True)
            with mock.patch.object(
                _engine_cache, "_device_capability", return_value=(1, 0, "other")
            ):
                self.assertNotEqual(self._hash(hardware_compatible=True), base)

    def test_explicit_targets_key_ignores_the_current_gpu(self):
        # Setting targets raises on standard TensorRT, so build the settings
        # without validation and test the key logic directly.
        settings = CompilationSettings()
        object.__setattr__(settings, "target_compute_capabilities", [(8, 9)])
        base = _engine_cache._build_environment(settings)
        with mock.patch.object(
            _engine_cache, "_device_capability", return_value=(1, 0)
        ):
            self.assertEqual(_engine_cache._build_environment(settings), base)


class TestUndeserializableEntry(TestCase):
    """A cached plan this TensorRT cannot load is rebuilt, not a crash."""

    def _pull(self, strip_engine_weights):
        from torch_tensorrt.dynamo.conversion import _conversion

        gm = torch.export.export(_Doubler(), (torch.randn(2, 3),)).module()
        specs = [torch_trt.Input((2, 3), dtype=torch.float32)]
        settings = CompilationSettings(strip_engine_weights=strip_engine_weights)
        cache = EngineCache(MemoryBlobStore())
        entry = (b"not a plan", ["x"], ["y"], specs, settings, False, False, {}, [])
        cache.save("k", entry)
        return _conversion.pull_cached_engine("k", gm, cache, settings, specs, {})

    def test_is_a_miss(self):
        self.assertIsNone(self._pull(strip_engine_weights=False))

    def test_is_a_miss_with_stripped_weights(self):
        self.assertIsNone(self._pull(strip_engine_weights=True))


class _TextCache(ArtifactCache[str]):
    namespace = "text"
    version = 2

    def encode(self, value):
        return value.encode("ascii")

    def decode(self, blob):
        return blob.decode("ascii")


class TestArtifactCache(TestCase):
    def test_each_kind_of_artifact_has_its_own_directory_and_size_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            text = _TextCache(DiskBlobStore(directory, 100))
            self.assertTrue(text.save("k", "x" * 80))
            # A smaller limit on the same directory, filled by another kind.
            engines = EngineCache(DiskBlobStore(directory, 10)).store
            engines.save("a", b"x" * 8)
            engines.save("b", b"x" * 8)

            self.assertEqual(text.load("k"), "x" * 80)
            self.assertIsNone(engines.load("a"))
            self.assertEqual(
                sorted(path.name for path in Path(directory).iterdir()),
                ["engine", "text"],
            )

    def test_an_empty_namespace_is_the_store_itself(self):
        with tempfile.TemporaryDirectory() as directory:
            for store in (DiskBlobStore(directory, 100), MemoryBlobStore()):
                self.assertIs(store.partition(""), store)
            DiskBlobStore(directory, 100).partition("").save("k", b"x")
            self.assertTrue((Path(directory) / "k.blob").is_file())

    def test_a_partition_reports_and_clears_only_its_namespace(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskBlobStore(directory, 100)
            text, other = store.partition("text"), store.partition("other")
            text.save("a", b"x" * 60)
            other.save("b", b"x" * 30)

            self.assertEqual((text.used_size, text.available_size), (60, 40))
            self.assertEqual((other.used_size, other.available_size), (30, 70))
            text.clear_cache(100)
            self.assertIsNone(text.load("a"))
            self.assertEqual(other.load("b"), b"x" * 30)

    def test_a_partition_goes_through_the_save_and_load_of_the_store(self):
        class Counting(DiskBlobStore):
            saves = 0

            def save(self, key, blob):
                self.saves += 1
                super().save(key, blob)

        with tempfile.TemporaryDirectory() as directory:
            store = Counting(directory, 100)
            _TextCache(store).save("k", "value")
            self.assertEqual(store.saves, 1)
            self.assertTrue((Path(directory) / "text" / "v2-k.blob").is_file())

    def test_keys_are_namespaced_and_versioned(self):
        store = MemoryBlobStore()
        _TextCache(store).save("k", "value")
        EngineCache(store)
        self.assertEqual(list(store.blobs), ["text-v2-k"])

    def test_round_trip(self):
        cache = _TextCache(MemoryBlobStore())
        self.assertIsNone(cache.load("k"))
        self.assertTrue(cache.save("k", "value"))
        self.assertEqual(cache.load("k"), "value")

    def test_unreadable_entry_is_a_miss(self):
        store = MemoryBlobStore()
        cache = _TextCache(store)
        cache.store.save(cache.store_key("k"), b"\xff")
        self.assertIsNone(cache.load("k"))

    def test_a_store_failure_on_load_is_a_miss(self):
        store = MemoryBlobStore()
        cache = _TextCache(store)
        with mock.patch.object(store, "load", side_effect=OSError("disk gone")):
            self.assertIsNone(cache.load("k"))

    def test_unencodable_value_is_not_saved(self):
        store = MemoryBlobStore()
        self.assertFalse(_TextCache(store).save("k", "\u00e9"))
        self.assertEqual(store.blobs, {})


class TestEngineCacheCompatibility(TestCase):
    """Custom caches written against BaseEngineCache keep working."""

    _ENTRY = (
        b"engine",
        ["input_0"],
        ["output_0"],
        (),
        CompilationSettings(),
        False,
        False,
        {},
        [],
    )

    def test_base_engine_cache_subclass_insert_and_check(self):
        class Legacy(BaseEngineCache):
            def __init__(self):
                self.blobs = {}

            def save(self, hash, blob, *args, **kwargs):
                self.blobs[hash] = blob

            def load(self, hash, *args, **kwargs):
                return self.blobs.get(hash)

        with self.assertWarnsRegex(DeprecationWarning, "removed in 2.17"):
            cache = Legacy()
        cache.insert("h", self._ENTRY)
        self.assertEqual(cache.check("h")[0], b"engine")
        # The library wraps the same store in an EngineCache.
        self.assertEqual(EngineCache(cache).load("h")[0], b"engine")

    def test_insert_and_check_forward_their_extra_arguments(self):
        calls = []

        class Legacy(BaseEngineCache):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.blobs = {}

            def save(self, hash, blob, *args, **kwargs):
                calls.append(("save", args, kwargs))
                self.blobs[hash] = blob

            def load(self, hash, *args, **kwargs):
                calls.append(("load", args, kwargs))
                return self.blobs.get(hash)

        with self.assertWarns(DeprecationWarning):
            cache = Legacy("positional", option=1)
        cache.insert("h", self._ENTRY, "a", flag=True)
        self.assertEqual(cache.check("h", "b", mode="m")[0], b"engine")
        self.assertEqual(
            calls,
            [("save", ("a",), {"flag": True}), ("load", ("b",), {"mode": "m"})],
        )
        # Stored under the key the library uses.
        self.assertEqual(
            list(cache.blobs), ["engine-" + EngineCache(cache).store_key("h")]
        )

    @staticmethod
    def _recording_cache():
        calls = []

        class Recording(BaseEngineCache):
            def __init__(self):
                self.blobs = {}

            def save(self, hash, blob, *args, **kwargs):
                calls.append(("save", args, kwargs))
                self.blobs[hash] = blob

            def load(self, hash, *args, **kwargs):
                calls.append(("load", args, kwargs))
                return self.blobs.get(hash)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Recording(), calls

    def test_no_extra_arguments_are_passed_when_none_are_given(self):
        cache, calls = self._recording_cache()
        cache.insert("h", self._ENTRY)
        cache.check("h")
        self.assertEqual(calls, [("save", (), {}), ("load", (), {})])

    def test_extra_arguments_are_forwarded_on_a_miss(self):
        cache, calls = self._recording_cache()
        self.assertIsNone(cache.check("missing", "a", "b", key="v"))
        self.assertEqual(calls, [("load", ("a", "b"), {"key": "v"})])

    def test_extra_arguments_are_not_kept_between_calls(self):
        cache, calls = self._recording_cache()
        cache.insert("h", self._ENTRY, "once", flag=True)
        cache.insert("h", self._ENTRY)
        cache.check("h", mode="m")
        cache.check("h")
        self.assertEqual(
            calls,
            [
                ("save", ("once",), {"flag": True}),
                ("save", (), {}),
                ("load", (), {"mode": "m"}),
                ("load", (), {}),
            ],
        )

    def test_a_failing_save_with_extra_arguments_does_not_raise(self):
        class Failing(BaseEngineCache):
            def save(self, hash, blob, *args, **kwargs):
                raise OSError("disk full")

            def load(self, hash, *args, **kwargs):
                raise OSError("disk gone")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cache = Failing()
        cache.insert("h", self._ENTRY, "a", flag=True)
        self.assertIsNone(cache.check("h", "a", flag=True))

    def test_the_library_calls_save_and_load_without_extra_arguments(self):
        cache, calls = self._recording_cache()
        engine_cache = EngineCache(cache)
        engine_cache.save("h", self._ENTRY)
        self.assertEqual(engine_cache.load("h")[0], b"engine")
        self.assertEqual(calls, [("save", (), {}), ("load", (), {})])

    def test_a_subclass_overriding_methods_that_are_no_longer_called_warns(self):
        class Overriding(BaseEngineCache):
            def get_hash(*args, **kwargs):
                return "mine"

            def insert(self, hash, entry, *args, **kwargs):
                pass

            def save(self, hash, blob, *args, **kwargs):
                pass

            def load(self, hash, *args, **kwargs):
                return None

        with self.assertWarnsRegex(
            UserWarning, r"Overriding overrides get_hash, insert, which"
        ):
            Overriding()

    def test_a_subclass_that_only_implements_save_and_load_does_not_warn(self):
        class Plain(BaseEngineCache):
            def save(self, hash, blob, *args, **kwargs):
                pass

            def load(self, hash, *args, **kwargs):
                return None

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Plain()
        self.assertEqual([w.category for w in caught], [DeprecationWarning])

    def test_disk_engine_cache_keeps_its_attribute_names(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertWarnsRegex(DeprecationWarning, "removed in 2.17"):
                cache = DiskEngineCache(directory, 1 << 20)
            self.assertIsInstance(cache, DiskBlobStore)
            self.assertEqual(cache.engine_cache_dir, directory)
            self.assertEqual(cache.total_engine_cache_size, 1 << 20)
            cache.insert("h", self._ENTRY)
            self.assertEqual(cache.check("h")[0], b"engine")
            self.assertLess(cache.available_engine_cache_size, 1 << 20)
