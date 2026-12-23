# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import functools
import io
import logging
import pickle
import pickletools
import warnings
from abc import abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import tensorrt as trt
import torch
from torch._inductor.codecache import sha256_hash
from torch_tensorrt._cache import ArtifactCache, BlobStore, DiskBlobStore
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt._Input import Input
from torch_tensorrt._version import __version__ as torch_tensorrt_version
from torch_tensorrt.dynamo._settings import (
    _SETTINGS_TO_BE_ENGINE_INVARIANT,
    CompilationSettings,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

UnpackedCacheHit = Tuple[
    bytes,
    List[str],
    List[str],
    Sequence[Input],
    CompilationSettings,
    bool,
    bool,
    Dict[str, Tuple[str, str]],
    List[str],
]


def _canonicalize_setting_value(value: Any) -> str:
    """Stringify a setting so the result does not depend on iteration order.

    ``str()`` of a set lays elements out in hash order, and Python randomizes
    string hashing per process unless PYTHONHASHSEED is pinned. Hashing that
    directly would give the same compilation settings a different cache key on
    every run, so unordered collections are sorted first.
    """
    if isinstance(value, (set, frozenset)):
        return str(sorted(str(element) for element in value))
    return str(value)


def _device_capability(settings: CompilationSettings) -> Optional[Tuple[int, int, str]]:
    """Compute capability and name of the GPU the engine is built for, if there is one.

    The name is part of it because GPUs of one compute capability can differ in
    L2 size, clocks and SM count, which TensorRT tunes tactics for, and a plan
    built on one is only accepted on another with a warning.
    """
    if not torch.cuda.is_available():
        return None
    gpu_id = getattr(settings.device, "gpu_id", -1)
    try:
        index = gpu_id if gpu_id >= 0 else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(index)
        return major, minor, torch.cuda.get_device_name(index)
    except (RuntimeError, AssertionError):
        return None


def _build_environment(settings: CompilationSettings) -> Tuple[Any, ...]:
    """What a serialized engine depends on beyond the graph and the settings.

    A plan is built for the TensorRT version and the GPU that built it. The
    version is always in the key: TensorRT-RTX has no version compatibility,
    and Torch-TensorRT builds standard TensorRT plans without the lean runtime
    that loading a plan of another version needs. The product is in the key
    because their plans do not load on each other. The GPU is left out only
    where the plan is built to run on others: standard TensorRT with
    ``hardware_compatible``, or explicit ``target_compute_capabilities``
    (the list is part of the key already). ``hardware_compatible`` has no effect
    on TensorRT-RTX, which builds for the current GPU unless it is given targets.
    """
    runs_on_other_gpus = bool(settings.target_compute_capabilities) or (
        settings.hardware_compatible and not ENABLED_FEATURES.tensorrt_rtx
    )
    return (
        torch_tensorrt_version,
        "tensorrt_rtx" if ENABLED_FEATURES.tensorrt_rtx else "tensorrt",
        trt.__version__,
        None if runs_on_other_gpus else _device_capability(settings),
    )


class EngineCache(ArtifactCache[UnpackedCacheHit]):
    """Cache of weight-stripped TensorRT engines and the metadata to call them.

    The key (``get_hash``) ignores weight values, so a hit is refit with the
    current weights.
    """

    namespace = "engine"
    version = 1

    @staticmethod
    def get_hash(
        gm: torch.fx.GraphModule,
        input_specs: Sequence[Input],
        settings: CompilationSettings,
    ) -> str:
        """Get the hash value of the GraphModule

        Args:
            gm (torch.fx.GraphModule): GraphModule to hash
            input_specs (Sequence[Input]): input specs for the GraphModule
            settings (CompilationSettings): compilation settings for the GraphModule

        Returns:
            str: hash value of the GraphModule, the TensorRT and Torch-TensorRT
            versions, and the GPU architecture
        """

        def canonicalize_graph(graph: torch.fx.Graph) -> str:
            """Canonicalize the graph to a string for isomorphic graph comparison

            Args:
                graph (torch.fx.Graph): graph to canonicalize

            Returns:
                str: canonicalized graph string
            """
            canonical_nodes = []
            input_counter = 0
            positions: Dict[torch.fx.Node, int] = {}

            for node in graph.nodes:
                # A converter can build other layers for another dtype or for an
                # input's static size in the graph. The input specs do not show these
                # inside the graph, under truncate_double, or when they are dynamic.
                val = node.meta.get("val", node.meta.get("tensor_meta"))
                dtype = getattr(val, "dtype", "")
                if node.op == "placeholder":
                    # A dynamic size is in the input specs, and its name in the graph
                    # comes from the input's name.
                    shape = tuple(
                        size if isinstance(size, int) else "?"
                        for size in getattr(val, "shape", ())
                    )
                    canonical_nodes.append(
                        f"placeholder_input_{input_counter}{shape}{dtype}"
                    )
                    input_counter += 1
                else:
                    # A refit replaces weights, not arguments. Nodes go in by
                    # position, so node names do not change the key.
                    arguments = torch.fx.node.map_arg(
                        (node.args, node.kwargs), lambda n: f"%{positions[n]}"
                    )
                    canonical = f"{node.op}_{node.target}{arguments}{dtype}"
                    # Whether the grouped GEMM kernel takes the op depends on the
                    # machine, such as cuda-python being installed, and a cached
                    # engine refits only with the converter that built it.
                    if (
                        settings.grouped_mm_kernel
                        and node.target == torch.ops.aten._grouped_mm.default
                    ):
                        from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
                            grouped_mm_kernel_decline,
                        )

                        kernel = grouped_mm_kernel_decline(node, settings) is None
                        canonical += f"[kernel={kernel}]"
                    if node.op == "get_attr":
                        attr = functools.reduce(
                            lambda obj, name: getattr(obj, name, None),
                            node.target.split("."),
                            graph.owning_module,
                        )
                        # A torch.cond branch is a submodule, and its body is part
                        # of the engine.
                        if isinstance(attr, torch.fx.GraphModule):
                            canonical += f"{{{canonicalize_graph(attr.graph)}}}"
                        # A refit replaces a weight's values, not its shape or dtype.
                        elif isinstance(attr, torch.Tensor):
                            canonical += f"{tuple(attr.shape)}{attr.dtype}"
                    canonical_nodes.append(canonical)
                positions[node] = len(positions)

            return " ".join(canonical_nodes)

        graph_str = canonicalize_graph(gm.graph)
        _LOGGER.debug(f"graph_str:\n {graph_str}")

        graph_hash = sha256_hash(graph_str.encode())

        input_spec_strs = [str(i) for i in input_specs]
        with io.BytesIO() as stream:
            input_specs_data = pickle.dumps(input_spec_strs)
            input_specs_data = pickletools.optimize(input_specs_data)
        input_specs_hash = sha256_hash(input_specs_data)

        invariant_engine_specs = [
            _canonicalize_setting_value(getattr(settings, field))
            for field in sorted(_SETTINGS_TO_BE_ENGINE_INVARIANT)
        ]
        # A serialized engine only deserializes with the TensorRT version and on
        # the GPU architecture that built it.
        invariant_engine_specs.append(str(_build_environment(settings)))
        with io.BytesIO() as stream:
            engine_specs_data = pickle.dumps(invariant_engine_specs)
            engine_specs_data = pickletools.optimize(engine_specs_data)
        engine_specs_hash = sha256_hash(engine_specs_data)

        hash_val: str = graph_hash + input_specs_hash + engine_specs_hash

        return hash_val

    @staticmethod
    def pack(
        serialized_engine: bytes,
        input_names: List[str],
        output_names: List[str],
        input_specs: Sequence[Input],
        compilation_settings: CompilationSettings,
        requires_output_allocator: bool,
        requires_native_multidevice: bool,
        aliased_io: Dict[str, Tuple[str, str]],
        pytorch_plugin_ops: List[str],
    ) -> bytes:
        """Pack serialized engine, input names, and output names into a single blob

        Args:
            serialized_engine (bytes): serialized TRT engine
            input_names (List[str]): input names of TRT engine
            output_names (List[str]): output names of TRT engine
            input_specs (Sequence[Input]): input specs of TRT engine
            compilation_settings (CompilationSettings): compilation settings of TRT engine
            requires_output_allocator (bool): Boolean flag indicating if the converter creates operators which require an Output Allocator to run (e.g. data dependent operators)
            requires_native_multidevice (bool): Boolean flag indicating if the converter creates operators which require multiple devices to run (e.g. multi-device collective operations)
            aliased_io (Dict[str, Tuple[str, str]]): Map of engine output binding name -> (input binding name, kind_str) for outputs the engine writes through in place
            pytorch_plugin_ops (List[str]): Operators the engine runs with TensorRT plugins whose kernels run PyTorch (e.g. aten.index_put.default)
        Returns:
            bytes: packed blob
        """

        settings = copy.deepcopy(compilation_settings)
        return pickle.dumps(
            {
                "serialized_engine": bytes(serialized_engine),
                "input_names": input_names,
                "output_names": output_names,
                "input_specs": input_specs,
                "compilation_settings": settings,
                "requires_output_allocator": requires_output_allocator,
                "requires_native_multidevice": requires_native_multidevice,
                "aliased_io": aliased_io,
                "pytorch_plugin_ops": pytorch_plugin_ops,
            }
        )

    @staticmethod
    def unpack(packed_obj: bytes) -> UnpackedCacheHit:
        """Unpack packed blob into serialized engine, input names, and output names

        Args:
            packed_obj (bytes): packed blob

        Returns:
            Tuple[bytes, List[str], List[str], Sequence[Input], CompilationSettings, bool, bool, Dict[str, Tuple[str, str]], List[str]]: serialized engine, input names, output names, input specs, CompilationSettings, requires_output_allocator, requires_native_multidevice, aliased_io, pytorch_plugin_ops
        """
        return EngineCache._fields_from(pickle.loads(packed_obj))

    @staticmethod
    def _fields_from(unpacked: Dict[str, Any]) -> UnpackedCacheHit:
        """Project an already-deserialized blob onto the cache-hit tuple.

        Split out so ``check`` can inspect the blob and build the tuple from a single
        deserialization. The blob carries the serialized engine, so unpickling it
        twice would double the peak memory of a cache hit.
        """
        return (
            unpacked["serialized_engine"],
            unpacked["input_names"],
            unpacked["output_names"],
            unpacked["input_specs"],
            unpacked["compilation_settings"],
            unpacked["requires_output_allocator"],
            unpacked.get("requires_native_multidevice", False),
            unpacked.get("aliased_io", {}),
            unpacked.get("pytorch_plugin_ops", []),
        )

    def encode(self, value: UnpackedCacheHit) -> bytes:
        return EngineCache.pack(*value)

    def decode(self, blob: bytes) -> Optional[UnpackedCacheHit]:
        unpacked = pickle.loads(blob)
        # A blob written before aliased_io was cached is indistinguishable from one
        # for a model that genuinely has no aliased IO, and guessing "none" is not
        # safe: for a model that does have it, the engine's internal plumbing tensor
        # is then returned to the caller and output arity changes on a cache hit.
        # Treat such a blob as a miss so the engine is rebuilt and re-cached once,
        # rather than serving a silently wrong result.
        if "aliased_io" not in unpacked:
            _LOGGER.info(
                "Ignoring an engine cache entry written before aliased_io was "
                "cached, so it cannot be reused safely. It will be rebuilt."
            )
            return None
        # Likewise, reading an older blob as "no PyTorch plugins" would let such an
        # engine through the ExecuTorch export check.
        if "pytorch_plugin_ops" not in unpacked:
            _LOGGER.info(
                "Ignoring an engine cache entry written before pytorch_plugin_ops "
                "was cached. It will be rebuilt."
            )
            return None
        return EngineCache._fields_from(unpacked)


# The methods of BaseEngineCache that Torch-TensorRT no longer calls on a custom cache.
_IGNORED_OVERRIDES = ("get_hash", "pack", "unpack", "insert", "check")


class _WithArguments(BlobStore):
    """A ``BaseEngineCache`` that passes fixed extra arguments to its ``save`` and ``load``."""

    def __init__(
        self, cache: "BaseEngineCache", args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> None:
        self._cache, self._args, self._kwargs = cache, args, kwargs
        self.namespace_separator = cache.namespace_separator

    def save(self, key: str, blob: bytes, /) -> None:
        self._cache.save(key, blob, *self._args, **self._kwargs)

    def load(self, key: str, /) -> Optional[bytes]:
        return self._cache.load(key, *self._args, **self._kwargs)


class BaseEngineCache(BlobStore):
    """Storage for the engine cache: implement ``save`` and ``load``.

    Kept so existing custom caches keep working. New code can implement
    ``torch_tensorrt._cache.BlobStore`` instead; the engine format and key now
    live on ``EngineCache``, which wraps any store.

    .. deprecated:: 2.16
        Implement ``torch_tensorrt._cache.BlobStore`` instead. Will be removed
        in 2.17.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> "BaseEngineCache":
        warnings.warn(
            f"{cls.__name__} is deprecated as of Torch-TensorRT 2.16 and will be "
            "removed in 2.17. Implement torch_tensorrt._cache.BlobStore instead "
            "(use torch_tensorrt._cache.DiskBlobStore in place of DiskEngineCache).",
            DeprecationWarning,
            stacklevel=2,
        )
        # Torch-TensorRT wraps the cache in an EngineCache and calls only its
        # save and load, so these overrides no longer run. A DeprecationWarning
        # is hidden by default, so say it where it changes behavior.
        ignored = [
            name
            for name in _IGNORED_OVERRIDES
            if getattr(cls, name) is not getattr(BaseEngineCache, name)
        ]
        if ignored:
            warnings.warn(
                f"{cls.__name__} overrides {', '.join(ignored)}, which Torch-TensorRT "
                "no longer calls: it keeps engines with EngineCache, which uses only the "
                "save and load of the cache. The key and the engine format are defined "
                "by EngineCache and cannot be changed through a custom cache; keep "
                "only the storage logic in save and load.",
                UserWarning,
                stacklevel=2,
            )
        return super().__new__(cls)

    get_hash = staticmethod(EngineCache.get_hash)
    pack = staticmethod(EngineCache.pack)
    unpack = staticmethod(EngineCache.unpack)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accepts and ignores any arguments, as subclasses of the old class could be given any."""

    def insert(
        self, hash: str, entry: UnpackedCacheHit, *args: Any, **kwargs: Any
    ) -> None:
        """Cache an engine. Same as ``EngineCache(self).save(hash, entry)``, and
        ``args`` and ``kwargs`` go on to ``save``."""
        EngineCache(_WithArguments(self, args, kwargs)).save(hash, entry)

    def check(self, hash: str, *args: Any, **kwargs: Any) -> Optional[UnpackedCacheHit]:
        """Look up an engine. Same as ``EngineCache(self).load(hash)``, and
        ``args`` and ``kwargs`` go on to ``load``."""
        return EngineCache(_WithArguments(self, args, kwargs)).load(hash)

    @abstractmethod
    def save(self, hash: str, blob: bytes, *args: Any, **kwargs: Any) -> None:
        """Store blob in cache

        Args:
            hash (str): cache key
            blob (bytes): packed blob
        """

    @abstractmethod
    def load(self, hash: str, *args: Any, **kwargs: Any) -> Optional[bytes]:
        """Load blob from storage

        Args:
            hash (str): cache key

        Returns:
            Optional[bytes]: blob or None if doesn't hit
        """


class DiskEngineCache(DiskBlobStore, BaseEngineCache):
    """``DiskBlobStore`` under its earlier name and attribute names.

    .. deprecated:: 2.16
        Use ``torch_tensorrt._cache.DiskBlobStore``. Will be removed in 2.17.
    """

    def __init__(
        self,
        engine_cache_dir: Union[str, Path],
        engine_cache_size: int,
    ) -> None:
        super().__init__(engine_cache_dir, engine_cache_size)

    @property
    def engine_cache_dir(self) -> str:
        return str(self.directory)

    @property
    def total_engine_cache_size(self) -> int:
        return self.max_size

    @property
    def available_engine_cache_size(self) -> int:
        # Engines are in their partition, not directly in engine_cache_dir.
        return self.partition(EngineCache.namespace).available_size

    def save(self, hash: str, blob: bytes, *args: Any, **kwargs: Any) -> None:
        DiskBlobStore.save(self, hash, blob)

    def load(self, hash: str, *args: Any, **kwargs: Any) -> Optional[bytes]:
        return DiskBlobStore.load(self, hash)
