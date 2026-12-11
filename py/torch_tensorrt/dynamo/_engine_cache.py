# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import copy
import functools
import io
import logging
import pickle
import pickletools
import stat
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch._inductor.codecache import sha256_hash
from torch_tensorrt._Input import Input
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


class BaseEngineCache(ABC):
    @abstractmethod
    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        pass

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
            str: hash value of the GraphModule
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
        return BaseEngineCache._fields_from(pickle.loads(packed_obj))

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

    def insert(
        self, hash: str, entry: UnpackedCacheHit, *args: Any, **kwargs: Any
    ) -> None:
        """
        Insert a cache entry into the engine cache.

        Args:
            hash (str): The hash value of the GraphModule.
            entry (Tuple[bytes, List[str], List[str], CompilationSettings, Optional[Dict[Any, Any]]]): The cache entry to be inserted.
            *args: Variable length argument list passed to ``save``.
            **kwargs: Arbitrary keyword arguments passed to ``save``.

        Returns:
            None
        """
        packed_cache_info = BaseEngineCache.pack(*entry)
        return self.save(hash, packed_cache_info, *args, **kwargs)

    def check(self, hash: str, *args: Any, **kwargs: Any) -> Optional[UnpackedCacheHit]:
        """
        Check if a cache entry exists for the given hash.

        Args:
            hash (str): The hash value of the GraphModule.
            *args: Variable length argument list passed to ``load``.
            **kwargs: Arbitrary keyword arguments passed to ``load``.

        Returns:
            Optional[Tuple[bytes, List[str], List[str], CompilationSettings, Optional[Dict[Any, Any]]]]: The unpacked cache entry if found, None otherwise.
        """
        packed_cache_info = self.load(hash, *args, **kwargs)
        if not packed_cache_info:
            return None

        try:
            unpacked = pickle.loads(packed_cache_info)
            fields = BaseEngineCache._fields_from(unpacked)
        except Exception as e:
            # For example a blob an older version was still writing, or one whose classes it no longer has.
            _LOGGER.warning(
                "Ignoring engine cache entry %s, which could not be read (%s). It will be rebuilt.",
                hash,
                e,
            )
            return None

        # A blob written before aliased_io was cached is indistinguishable from one
        # for a model that genuinely has no aliased IO, and guessing "none" is not
        # safe: for a model that does have it, the engine's internal plumbing tensor
        # is then returned to the caller and output arity changes on a cache hit.
        # Treat such a blob as a miss so the engine is rebuilt and re-cached once,
        # rather than serving a silently wrong result. Only entries written before
        # this change are affected; every new blob carries the key.
        if "aliased_io" not in unpacked:
            _LOGGER.info(
                "Ignoring engine cache entry %s: written before aliased_io was "
                "cached, so it cannot be reused safely. It will be rebuilt.",
                hash,
            )
            return None
        # Likewise, reading an older blob as "no PyTorch plugins" would let such an
        # engine through the ExecuTorch export check.
        if "pytorch_plugin_ops" not in unpacked:
            _LOGGER.info(
                "Ignoring engine cache entry %s: written before "
                "pytorch_plugin_ops was cached. It will be rebuilt.",
                hash,
            )
            return None

        return fields

    @abstractmethod
    def save(self, hash: str, blob: bytes, *args: Any, **kwargs: Any) -> None:
        """Store blob in cache

        Args:
            hash (str): hash value of the GraphModule
            blob (bytes): packed blob
        """
        pass

    @abstractmethod
    def load(self, hash: str, *args: Any, **kwargs: Any) -> Optional[bytes]:
        """Load blob from storage

        Args:
            hash (str): hash value of the GraphModule

        Returns:
            Optional[bytes]: blob or None if doesn't hit
        """
        pass


class DiskEngineCache(BaseEngineCache):
    """Store cache entries as ``{engine_cache_dir}/{hash}.blob`` with LRU eviction.

    A cache hit sets the entry's mtime to now, so eviction
    removes the least recently used entry, not the oldest written one. mtime is
    used rather than atime because relatime and noatime mounts do not keep atime
    current. Sizes are read from disk on every save, so several processes can
    share a directory and an instance opened on an existing cache counts what is
    already there. Files and directories that are not ``*.blob`` entries, such
    as the default timing cache, are neither counted nor evicted.
    """

    # Not ".bin", so a timing or runtime cache file placed in this directory is
    # never counted or evicted.
    _SUFFIX = ".blob"
    _TMP_SUFFIX = ".tmp"

    def __init__(
        self,
        engine_cache_dir: Union[str, Path],
        engine_cache_size: int,
    ) -> None:
        self._dir = Path(engine_cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self.engine_cache_dir = str(self._dir)
        self.total_engine_cache_size = engine_cache_size
        _LOGGER.info(
            f"Disk engine cache initialized (cache directory:{self.engine_cache_dir}, max size: {self.total_engine_cache_size})"
        )

    def _path(self, hash: str) -> Path:
        return self._dir / f"{hash}{self._SUFFIX}"

    def _entries(self) -> List[Tuple[int, int, Path]]:
        """Return ``(mtime_ns, size, path)`` for every entry, oldest use first."""
        entries = []
        for path in self._dir.glob(f"*{self._SUFFIX}"):
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                entries.append((st.st_mtime_ns, st.st_size, path))
        entries.sort()
        return entries

    @property
    def used_engine_cache_size(self) -> int:
        return sum(size for _, size, _ in self._entries())

    @property
    def available_engine_cache_size(self) -> int:
        return self.total_engine_cache_size - self.used_engine_cache_size

    def has_available_cache_size(self, needed_size: int) -> bool:
        """Check if the cache has available space for saving object

        Args:
            needed_size (int): needed size for saving object

        Returns:
            bool: whether the cache has available size for saving object
        """
        return needed_size <= self.available_engine_cache_size

    def clear_cache(self, needed_min_size: int) -> None:
        """Evict least recently used entries until at least `needed_min_size` bytes are available, if possible

        Args:
            needed_min_size (int): the minimum needed size
        """
        if needed_min_size > self.total_engine_cache_size:
            _LOGGER.warning(
                f"The needed minimum size {needed_min_size} is larger than the total cache size {self.total_engine_cache_size}. Nothing will be cleared."
            )
            return

        entries = self._entries()
        available = self.total_engine_cache_size - sum(size for _, size, _ in entries)
        for _, size, path in entries:
            if available >= needed_min_size:
                break
            try:
                # missing_ok: another process evicted it first; its space is free either way.
                path.unlink(missing_ok=True)
            except OSError as e:
                _LOGGER.warning(f"Failed to clear the engine cache at {path}: {e}")
                continue
            available += size
            _LOGGER.debug(
                f"Removed the engine cache at {path}, available cache size: {available} bytes."
            )

    def save(self, hash: str, blob: bytes, *args: Any, **kwargs: Any) -> None:
        blob_size = len(blob)
        if blob_size > self.total_engine_cache_size:
            _LOGGER.warning(
                f"The serialized engine cannot be saved because the size {blob_size} is larger than the total cache size {self.total_engine_cache_size}."
            )
            return

        try:
            entries = self._entries()
        except OSError as e:
            _LOGGER.warning(
                f"Failed to save the blob for {hash}, since {self.engine_cache_dir} could not be listed: {e}"
            )
            return
        # The new blob replaces this entry, so the old blob neither counts against it nor is evicted for it.
        entries.pop(hash, None)
        self.available_engine_cache_size = self._available_size(entries)
        if not self.has_available_cache_size(blob_size):
            if (
                getattr(self.clear_cache, "__func__", None)
                is DiskEngineCache.clear_cache
            ):
                self._evict(entries, blob_size)
            else:
                # An override of clear_cache, also one set on the instance, still decides what a save evicts.
                self.clear_cache(blob_size)

        if not self.has_available_cache_size(blob_size):
            _LOGGER.warning(
                f"The size {blob_size} is still larger than the available cache size {self.available_engine_cache_size}."
            )
            return

        blob_path = self._path(hash)
        # Write to a temporary file and rename it so a concurrent load never
        # reads a partly written entry.
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self._dir, prefix=hash, suffix=self._TMP_SUFFIX, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(blob)
            tmp_path.replace(blob_path)
            _LOGGER.debug(f"The engine added to cache, saved to {blob_path}")
        except Exception as e:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            _LOGGER.warning(f"Failed to save the blob to {blob_path}: {e}")

    def load(self, hash: str, *args: Any, **kwargs: Any) -> Optional[bytes]:
        blob_path = self._path(hash)
        try:
            blob = blob_path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            # Mark the entry as recently used for LRU eviction.
            blob_path.touch()
        except OSError as e:
            _LOGGER.debug(f"Could not update the access time of {blob_path}: {e}")
        _LOGGER.debug(f"Engine found in cache, loaded from {blob_path}")
        return blob
