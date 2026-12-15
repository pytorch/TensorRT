# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
import importlib
import os
import pickle
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

import pytest
import torch
import torch_tensorrt as torch_trt
from torch.testing._internal.common_utils import TestCase
from torch_tensorrt._cache import (
    ArtifactCache,
    BlobStore,
    DiskBlobStore,
    MemoryBlobStore,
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
class TestDiskEngineCacheEviction(TestCase):
    def test_the_cache_counts_and_evicts_only_cache_entries(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            other = os.path.join(cache_dir, "other")
            os.makedirs(other)
            with open(os.path.join(other, "notes.txt"), "w") as f:
                f.write("notes")
            # Older than every engine, so it would be evicted first.
            os.utime(other, (1, 1))
            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("old", b"o" * 600)
            cache.save("new", b"n" * 600)

            self.assertIsNone(cache.load("old"))
            self.assertEqual(cache.load("new"), b"n" * 600)
            with open(os.path.join(other, "notes.txt")) as f:
                self.assertEqual(f.read(), "notes")
            # What eviction cannot delete does not count against the size either.
            reopened = DiskEngineCache(cache_dir, 1000)
            self.assertEqual(reopened.available_engine_cache_size, 400)

    def test_eviction_frees_the_entries_an_earlier_process_wrote(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            # Written straight to disk, as an earlier process leaves them, so this
            # process never recorded their sizes.
            for when, name in enumerate(["first", "second"], start=1):
                os.makedirs(os.path.join(cache_dir, name))
                with open(os.path.join(cache_dir, name, "blob.bin"), "wb") as f:
                    f.write(name[0].encode() * 400)
                os.utime(os.path.join(cache_dir, name), (when, when))
            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("third", b"t" * 400)

            self.assertIsNone(cache.load("first"))
            self.assertEqual(cache.load("second"), b"s" * 400)
            self.assertEqual(cache.load("third"), b"t" * 400)
            self.assertEqual(cache.available_engine_cache_size, 200)

    def test_saving_an_entry_again_keeps_the_entries_that_still_fit(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("older", b"o" * 400)
            os.utime(os.path.join(cache_dir, "older"), (1, 1))
            cache.save("engine", b"e" * 500)
            cache.save("engine", b"E" * 500)

            self.assertEqual(cache.load("older"), b"o" * 400)
            self.assertEqual(cache.load("engine"), b"E" * 500)
            self.assertEqual(cache.available_engine_cache_size, 100)

    def test_a_save_after_the_cache_folder_was_removed_makes_it_again(self):
        with tempfile.TemporaryDirectory() as parent:
            cache_dir = os.path.join(parent, "cache")
            cache = DiskEngineCache(cache_dir, 1000)
            listdir = os.listdir

            def removed_while_listed(path):
                shutil.rmtree(cache_dir, ignore_errors=True)
                return listdir(path)

            with unittest.mock.patch.object(
                os, "listdir", side_effect=removed_while_listed
            ):
                cache.save("engine", b"e" * 400)

            self.assertEqual(cache.load("engine"), b"e" * 400)

    def test_an_entry_saved_again_is_read_whole_until_the_new_blob_replaces_it(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("theirs", b"t" * 600)
            cache.save("engine", b"o" * 300)
            rmtree = shutil.rmtree

            def owned_by_another_user(path, *args, **kwargs):
                if os.path.basename(path) == "theirs":
                    raise PermissionError(path)
                return rmtree(path, *args, **kwargs)

            # No room for the new blob, so the old one stays.
            with unittest.mock.patch.object(
                shutil, "rmtree", side_effect=owned_by_another_user
            ):
                cache.save("engine", b"n" * 500)
            self.assertEqual(cache.load("engine"), b"o" * 300)

            # A write that fails keeps the old blob too.
            with unittest.mock.patch.object(os, "replace", side_effect=OSError):
                cache.save("engine", b"n" * 400)
            self.assertEqual(cache.load("engine"), b"o" * 300)

            # A lookup in the middle of the write still reads the old blob.
            seen = []
            real_open = open

            class _LookedUpHalfway:
                def __init__(self, file):
                    self.file = file

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return self.file.__exit__(*exc)

                def write(self, data):
                    self.file.write(data[: len(data) // 2])
                    self.file.flush()
                    seen.append(cache.load("engine"))
                    return self.file.write(data[len(data) // 2 :])

            def opening(path, mode="r", *args, **kwargs):
                file = real_open(path, mode, *args, **kwargs)
                return _LookedUpHalfway(file) if mode in ("wb", "xb") else file

            with unittest.mock.patch("builtins.open", opening):
                cache.save("engine", b"n" * 400)
            self.assertEqual(seen, [b"o" * 300])
            self.assertEqual(cache.load("engine"), b"n" * 400)

    def test_a_save_into_an_entry_another_process_removed_does_not_raise(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            makedirs = os.makedirs

            def removed_right_after(path, *args, **kwargs):
                makedirs(path, *args, **kwargs)
                shutil.rmtree(path)

            with unittest.mock.patch.object(
                os, "makedirs", side_effect=removed_right_after
            ):
                cache.save("engine", b"e" * 400)

            self.assertIsNone(cache.load("engine"))
            self.assertEqual(cache.available_engine_cache_size, 1000)

    def test_an_interrupted_save_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            with unittest.mock.patch.object(
                os, "replace", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    cache.save("engine", b"e" * 400)

            self.assertEqual(os.listdir(cache_dir), [])
            self.assertEqual(cache.available_engine_cache_size, 1000)

    def test_a_lookup_of_an_entry_that_is_gone_or_unreadable_is_a_miss(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1 << 20)
            cache.save("evicted", b"e" * 400)
            real_open = open

            def evicted_just_before(path, *args, **kwargs):
                shutil.rmtree(os.path.join(cache_dir, "evicted"), ignore_errors=True)
                return real_open(path, *args, **kwargs)

            with unittest.mock.patch("builtins.open", evicted_just_before):
                self.assertIsNone(cache.check("evicted"))

            blob = pickle.dumps({"serialized_engine": b"e" * 400})
            cache.save("cut", blob[: len(blob) // 2])
            self.assertIsNone(cache.check("cut"))

            os.makedirs(os.path.join(cache_dir, "folder", "blob.bin"))
            self.assertIsNone(cache.check("folder"))
            cache.save("not a dict", pickle.dumps(5))
            self.assertIsNone(cache.check("not a dict"))
            # For example a blob written by a version with classes this one does not have.
            cache.save("missing class", b"cno_such_module\nEngine\n.")
            self.assertIsNone(cache.check("missing class"))

    def test_a_temporary_blob_a_killed_save_left_counts_and_is_evicted(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            killed = os.path.join(cache_dir, "killed")
            os.makedirs(killed)
            with open(os.path.join(killed, "blob.bin.0123abcd.tmp"), "wb") as f:
                f.write(b"k" * 600)
            os.utime(killed, (1, 1))
            cache = DiskEngineCache(cache_dir, 1000)
            self.assertEqual(cache.available_engine_cache_size, 400)
            cache.save("engine", b"e" * 600)

            self.assertFalse(os.path.exists(killed))
            self.assertEqual(cache.load("engine"), b"e" * 600)
            self.assertEqual(cache.available_engine_cache_size, 400)

    def test_save_calls_an_overridden_clear_cache(self):
        class OlderSubclass(DiskEngineCache):
            def clear_cache(self, needed_min_size):
                calls.append(needed_min_size)
                super().clear_cache(needed_min_size)

        calls = []
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = OlderSubclass(cache_dir, 1000)
            cache.save("old", b"o" * 600)
            os.utime(os.path.join(cache_dir, "old"), (1, 1))
            cache.save("new", b"n" * 600)
            self.assertEqual(calls, [600])
            self.assertIsNone(cache.load("old"))
            self.assertEqual(cache.load("new"), b"n" * 600)

            cache.clear_cache(1000)
            self.assertIsNone(cache.load("new"))
            self.assertEqual(cache.available_engine_cache_size, 1000)

            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("old", b"o" * 600)
            with unittest.mock.patch.object(cache, "clear_cache") as clear_cache:
                cache.save("new", b"n" * 600)
            clear_cache.assert_called_once_with(600)

    def test_save_evicts_only_when_has_available_cache_size_says_so(self):
        class Unlimited(DiskEngineCache):
            def has_available_cache_size(self, needed_size):
                return True

        with tempfile.TemporaryDirectory() as cache_dir:
            cache = Unlimited(cache_dir, 1000)
            cache.save("first", b"f" * 600)
            cache.save("second", b"s" * 600)
            self.assertEqual(cache.load("first"), b"f" * 600)
            self.assertEqual(cache.load("second"), b"s" * 600)

    def test_a_save_that_cannot_list_the_cache_folder_is_skipped(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            listdir = os.listdir

            def unlistable(path):
                if path == cache_dir:
                    raise PermissionError(path)
                return listdir(path)

            with unittest.mock.patch.object(os, "listdir", side_effect=unlistable):
                with self.assertLogs("torch_tensorrt", level="WARNING"):
                    cache.save("engine", b"e" * 100)
            self.assertIsNone(cache.load("engine"))

    def test_a_file_as_the_cache_folder_fails_when_the_cache_is_made(self):
        with tempfile.NamedTemporaryFile() as file:
            with self.assertRaises(NotADirectoryError):
                DiskEngineCache(file.name, 1000)

    def test_a_folder_shared_by_two_processes_stays_within_its_size(self):
        class Subclass(DiskEngineCache):
            def clear_cache(self, needed_min_size):
                super().clear_cache(needed_min_size)

        for cache_class in (DiskEngineCache, Subclass):
            with self.subTest(cache_class.__name__):
                self._check_a_shared_folder_stays_within_its_size(cache_class)

    def _check_a_shared_folder_stays_within_its_size(self, cache_class):
        with tempfile.TemporaryDirectory() as cache_dir:
            this_process = cache_class(cache_dir, 1000)
            other_process = cache_class(cache_dir, 1000)
            saves = [
                (other_process, "theirs", 600),
                (this_process, "first", 500),
                (other_process, "again", 300),
                (this_process, "second", 400),
            ]
            for when, (cache, name, size) in enumerate(saves, start=1):
                cache.save(name, name[0].encode() * size)
                os.utime(os.path.join(cache_dir, name), (when, when))

                used = sum(
                    os.path.getsize(os.path.join(cache_dir, entry, "blob.bin"))
                    for entry in os.listdir(cache_dir)
                )
                self.assertLessEqual(used, 1000, f"after saving {name}")
                self.assertEqual(cache.available_engine_cache_size, 1000 - used)
                self.assertEqual(cache.load(name), name[0].encode() * size)

    def test_an_entry_another_process_evicted_first_counts_as_freed(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = DiskEngineCache(cache_dir, 1000)
            cache.save("first", b"f" * 400)
            os.utime(os.path.join(cache_dir, "first"), (1, 1))
            cache.save("second", b"s" * 400)
            os.utime(os.path.join(cache_dir, "second"), (2, 2))
            rmtree = shutil.rmtree

            def evicted_by_another_process_first(path, *args, **kwargs):
                rmtree(path)
                raise FileNotFoundError(path)

            with unittest.mock.patch.object(
                shutil, "rmtree", side_effect=evicted_by_another_process_first
            ):
                cache.save("third", b"t" * 400)

            self.assertIsNone(cache.load("first"))
            self.assertEqual(cache.load("second"), b"s" * 400)
            self.assertEqual(cache.load("third"), b"t" * 400)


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
            self.assertIsInstance(engine_cache, DiskEngineCache)
            self.assertEqual(engine_cache.engine_cache_dir, cache_dir)
            self.assertEqual(engine_cache.total_engine_cache_size, 1 << 20)
            _, custom_cache = parse_dynamo_kwargs(
                {
                    "options": {
                        "cache_built_engines": True,
                        "custom_engine_cache": engine_cache,
                    }
                }
            )
            self.assertIs(custom_cache, engine_cache)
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


class TestDiskBlobStore(TestCase):
    """Storage and LRU eviction of DiskBlobStore, without building engines."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _names(self):
        return sorted(path.name for path in self.dir.iterdir())

    def _set_mtime(self, key, seconds_ago):
        stamp = time.time() - seconds_ago
        os.utime(self.dir / f"{key}.blob", (stamp, stamp))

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
        self.assertEqual(Path(_defaults.ENGINE_CACHE_DIR), home / "engine_cache")
        self.assertEqual(Path(_defaults.TIMING_CACHE_PATH).parent, home)
        self.assertEqual(Path(_defaults.RUNTIME_CACHE_PATH).parent, home)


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

    def test_version_compatible_key_ignores_the_tensorrt_version(self):
        base = self._hash(version_compatible=True)
        with mock.patch.object(_engine_cache.trt, "__version__", "0.0.0"):
            self.assertEqual(self._hash(version_compatible=True), base)
        with mock.patch.object(_engine_cache, "torch_tensorrt_version", "0.0.0"):
            self.assertNotEqual(self._hash(version_compatible=True), base)

    def test_hardware_compatible_key_ignores_the_gpu(self):
        base = self._hash(hardware_compatible=True)
        with mock.patch.object(
            _engine_cache, "_device_capability", return_value=(1, 0)
        ):
            self.assertEqual(self._hash(hardware_compatible=True), base)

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


class _TextCache(ArtifactCache[str]):
    namespace = "text"
    version = 2

    def encode(self, value):
        return value.encode("ascii")

    def decode(self, blob):
        return blob.decode("ascii")


class TestArtifactCache(TestCase):
    def test_keys_are_namespaced_and_versioned(self):
        store = MemoryBlobStore()
        _TextCache(store).save("k", "value")
        EngineCache(store)
        self.assertEqual(list(store.blobs), ["text-v2-k"])
        self.assertNotEqual(
            _TextCache(store).store_key("k"), EngineCache(store).store_key("k")
        )

    def test_round_trip(self):
        cache = _TextCache(MemoryBlobStore())
        self.assertIsNone(cache.load("k"))
        self.assertTrue(cache.save("k", "value"))
        self.assertEqual(cache.load("k"), "value")

    def test_unreadable_entry_is_a_miss(self):
        store = MemoryBlobStore()
        cache = _TextCache(store)
        store.save(cache.store_key("k"), b"\xff")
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
