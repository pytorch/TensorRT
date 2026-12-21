import os
import tempfile
import unittest
from typing import Dict, Optional
from unittest.mock import patch

import torch
from torch_tensorrt import region
from torch_tensorrt._Input import Input
from torch_tensorrt.dynamo import _compiler
from torch_tensorrt.dynamo._engine_cache import BaseEngineCache, DiskEngineCache
from torch_tensorrt.dynamo._lowering_cache import (
    DiskLoweringCache,
    LoweringCacheEntry,
    _blob_key,
)
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering import post_lowering, pre_export_lowering

_TEST_CACHE_SIZE = 50 * 1024 * 1024


class MemoryEngineCache(BaseEngineCache):
    def __init__(self) -> None:
        self.blobs: Dict[str, bytes] = {}

    def save(self, hash: str, blob: bytes, *args: object, **kwargs: object) -> None:
        self.blobs[hash] = blob

    def load(self, hash: str, *args: object, **kwargs: object) -> Optional[bytes]:
        return self.blobs.get(hash)


class _Linear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value @ self.weight


class _Add(torch.nn.Module):
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return left + right


class _AddReversed(torch.nn.Module):
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return right + left


def _rename_graph_nodes(exported_program: torch.export.ExportedProgram) -> None:
    """Give every node a new name, including the names stored on the signature."""
    graph_module = exported_program.graph_module
    signature = exported_program.graph_signature
    for node in list(graph_module.graph.nodes):
        old = node.name
        new = f"renamed_{old}"
        node.name = new
        signature.replace_all_uses(old, new)
    graph_module.recompile()


class TestDiskLoweringCache(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = (torch.randn(2, 4),)
        self.input_specs = (Input(self.inputs[0].shape, dtype=torch.float32),)
        self.settings = CompilationSettings(
            require_full_compilation=True,
            use_fast_partitioner=True,
        )

    def test_key_is_stable_for_same_exported_program(self) -> None:
        exported_program = torch.export.export(_Linear().eval(), self.inputs)

        first = DiskLoweringCache.get_hash(
            exported_program, self.input_specs, {}, self.settings
        )
        second = DiskLoweringCache.get_hash(
            exported_program, self.input_specs, {}, self.settings
        )

        self.assertEqual(first, second)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_compile_only_lowers_on_cache_miss(self) -> None:
        model = _Linear().cuda().eval()
        inputs = (self.inputs[0].cuda(),)
        expected = model(*inputs)
        store = MemoryEngineCache()
        options = {
            "require_full_compilation": True,
            "min_block_size": 1,
            "disable_tf32": True,
            "cache_lowered_graphs": True,
            "reuse_cached_lowered_graphs": True,
            "custom_engine_cache": store,
        }

        def compile_once():
            return _compiler.compile(
                torch.export.export(model, inputs), inputs, **options
            )

        with (
            patch.object(
                _compiler,
                "maybe_run_decompositions",
                wraps=_compiler.maybe_run_decompositions,
            ) as decompose,
            patch.object(_compiler, "post_lowering", wraps=post_lowering) as lower,
        ):
            torch.testing.assert_close(compile_once()(*inputs), expected)
            decompose.assert_called_once()
            lower.assert_called_once()
            self.assertEqual(len(store.blobs), 1)

            torch.testing.assert_close(compile_once()(*inputs), expected)
            decompose.assert_called_once()
            lower.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_compile_keeps_dynamic_shapes_when_cache_is_enabled(self) -> None:
        model = _Linear().cuda().eval()
        example = self.inputs[0].cuda()
        exported_program = torch.export.export(
            model,
            (example,),
            dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},),
        )
        store = MemoryEngineCache()
        compiled = _compiler.compile(
            exported_program,
            (Input(min_shape=(2, 4), opt_shape=(2, 4), max_shape=(4, 4)),),
            require_full_compilation=True,
            min_block_size=1,
            disable_tf32=True,
            cache_lowered_graphs=True,
            reuse_cached_lowered_graphs=True,
            custom_engine_cache=store,
        )

        value = torch.randn(3, 4, device="cuda")
        torch.testing.assert_close(compiled(value), model(value))
        self.assertFalse(store.blobs)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_explicit_regions_bypass_cache_and_keep_validation(self) -> None:
        class _WithRegion(torch.nn.Module):
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                with region.execute_in_torch(name="kept"):
                    result = value.sin()
                return result + 1

        inputs = (self.inputs[0].cuda(),)
        program = torch.export.export(_WithRegion().eval(), inputs)
        with patch.object(DiskLoweringCache, "get_hash") as get_hash:
            with self.assertRaisesRegex(region.RegionError, "require_full_compilation"):
                _compiler.compile(
                    program,
                    inputs,
                    require_full_compilation=True,
                    cache_lowered_graphs=True,
                    reuse_cached_lowered_graphs=True,
                    custom_engine_cache=MemoryEngineCache(),
                )
            get_hash.assert_not_called()

    def test_key_is_stable_for_scalar_buffers(self) -> None:
        # 0-dim tensors cannot be viewed as uint8; hashing must not fall back to
        # pickling the tensor, whose bytes differ between equal tensors.
        class _ScalarBuffer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("scale", torch.tensor(67.2000045776367))

            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return value * self.scale

        first = DiskLoweringCache.get_hash(
            torch.export.export(_ScalarBuffer().eval(), self.inputs),
            self.input_specs,
            {},
            self.settings,
        )
        second = DiskLoweringCache.get_hash(
            torch.export.export(_ScalarBuffer().eval(), self.inputs),
            self.input_specs,
            {},
            self.settings,
        )

        self.assertEqual(first, second)

    def test_key_changes_with_weights(self) -> None:
        first_program = torch.export.export(_Linear().eval(), self.inputs)
        second_model = _Linear().eval()
        with torch.no_grad():
            second_model.weight.add_(1)
        second_program = torch.export.export(second_model, self.inputs)

        first = DiskLoweringCache.get_hash(
            first_program, self.input_specs, {}, self.settings
        )
        second = DiskLoweringCache.get_hash(
            second_program, self.input_specs, {}, self.settings
        )

        self.assertNotEqual(first, second)

    def test_key_ignores_renamed_nodes(self) -> None:
        exported_program = torch.export.export(_Linear().eval(), self.inputs)
        first = DiskLoweringCache.get_hash(
            exported_program, self.input_specs, {}, self.settings
        )
        _rename_graph_nodes(exported_program)
        second = DiskLoweringCache.get_hash(
            exported_program, self.input_specs, {}, self.settings
        )

        self.assertEqual(first, second)

    def test_key_differs_when_add_inputs_are_swapped(self) -> None:
        inputs = (torch.randn(2, 4), torch.randn(2, 4))
        input_specs = (
            Input(inputs[0].shape, dtype=torch.float32),
            Input(inputs[1].shape, dtype=torch.float32),
        )
        forward = DiskLoweringCache.get_hash(
            torch.export.export(_Add().eval(), inputs),
            input_specs,
            {},
            self.settings,
        )
        reversed_add = DiskLoweringCache.get_hash(
            torch.export.export(_AddReversed().eval(), inputs),
            input_specs,
            {},
            self.settings,
        )

        self.assertNotEqual(forward, reversed_add)

    def _cache(self, directory: str) -> DiskLoweringCache:
        return DiskLoweringCache(DiskEngineCache(directory, _TEST_CACHE_SIZE))

    def test_round_trip(self) -> None:
        exported_program = torch.export.export(_Linear().eval(), self.inputs)
        exported_program = pre_export_lowering(exported_program, self.settings)
        graph_module = post_lowering(
            exported_program.run_decompositions({}).module(), self.settings
        )
        entry = LoweringCacheEntry(graph_module, ())

        with tempfile.TemporaryDirectory() as directory:
            cache = self._cache(directory)
            restored_module = cache.save("a" * 64, entry)
            loaded = cache.load("a" * 64)

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertIsInstance(loaded.lowered_module, torch.fx.GraphModule)
        # post_lowering leaves forward stale; serialize walks graph.nodes.
        # load() already recompiles the deserialized module.
        restored_module.recompile()
        torch.testing.assert_close(
            loaded.lowered_module(*self.inputs), restored_module(*self.inputs)
        )
        self.assertEqual(
            [node.name for node in loaded.lowered_module.graph.nodes],
            [node.name for node in restored_module.graph.nodes],
        )
        placeholder = next(
            node
            for node in loaded.lowered_module.graph.nodes
            if node.op == "placeholder"
        )
        self.assertIn("val", placeholder.meta)

    def test_artifact_is_torch_saved_graph_module_not_exported_program(self) -> None:
        exported_program = torch.export.export(_Linear().eval(), self.inputs)
        exported_program = pre_export_lowering(exported_program, self.settings)
        graph_module = post_lowering(
            exported_program.run_decompositions({}).module(), self.settings
        )

        with tempfile.TemporaryDirectory() as directory:
            cache = self._cache(directory)
            cache.save("b" * 64, LoweringCacheEntry(graph_module, ()))
            artifact = os.path.join(directory, _blob_key("b" * 64), "blob.bin")
            self.assertTrue(os.path.exists(artifact))
            self.assertLess(os.path.getsize(artifact), 1_000_000)
            self.assertFalse(
                os.path.exists(os.path.join(directory, "b" * 2, "b" * 64, "lowered.ep"))
            )

    def test_round_trip_uint8_and_scalar_buffers(self) -> None:
        class _Packed(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer(
                    "packed", torch.randint(0, 255, (8, 8), dtype=torch.uint8)
                )
                self.register_buffer("scale", torch.tensor(0.025))

            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return (
                    value
                    + self.packed[: value.shape[0], : value.shape[1]].float()
                    * self.scale
                )

        inputs = (torch.randn(2, 4),)
        exported_program = torch.export.export(_Packed().eval(), inputs)
        exported_program = pre_export_lowering(exported_program, self.settings)
        graph_module = post_lowering(
            exported_program.run_decompositions({}).module(), self.settings
        )

        with tempfile.TemporaryDirectory() as directory:
            cache = self._cache(directory)
            restored = cache.save("c" * 64, LoweringCacheEntry(graph_module, ()))
            loaded = cache.load("c" * 64)

        self.assertIsNotNone(loaded)
        assert loaded is not None
        restored.recompile()
        torch.testing.assert_close(loaded.lowered_module(*inputs), restored(*inputs))

    def test_bypasses_non_full_compilation(self) -> None:
        self.assertFalse(DiskLoweringCache.can_cache(CompilationSettings()))

    def test_uses_shared_base_engine_cache(self) -> None:
        exported_program = torch.export.export(_Linear().eval(), self.inputs)
        exported_program = pre_export_lowering(exported_program, self.settings)
        graph_module = post_lowering(
            exported_program.run_decompositions({}).module(), self.settings
        )
        store = MemoryEngineCache()
        cache = DiskLoweringCache(store)
        cache.save("d" * 64, LoweringCacheEntry(graph_module, ()))

        self.assertIn(_blob_key("d" * 64), store.blobs)
        loaded = cache.load("d" * 64)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(
            [node.name for node in loaded.lowered_module.graph.nodes],
            [node.name for node in graph_module.graph.nodes],
        )


if __name__ == "__main__":
    unittest.main()
