# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Persistent caches shared across Torch-TensorRT.

Two layers:

* ``BlobStore`` maps string keys to bytes. ``DiskBlobStore`` keeps them in one
  directory with LRU eviction; users implement ``BlobStore`` to cache somewhere
  else, such as an object store.
* ``ArtifactCache`` is a typed cache on top of a store. Each subclass owns the
  encoding of one kind of artifact (such as TensorRT engines or kernels)
  and prefixes its keys with a namespace and format version, so several caches
  can share one store, and with it one size budget, and a format change simply
  misses. A ``DiskBlobStore`` counts and evicts every entry in its directory,
  so a cache that needs its own budget needs its own directory.

This module imports only the standard library and ``filelock``, so any part of
the package can use it.
"""

import logging
import os
import stat
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import (
    AbstractSet,
    ClassVar,
    Dict,
    Generic,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

from filelock import FileLock, Timeout

_LOGGER: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")


def torchtrt_home() -> Path:
    """Root directory of Torch-TensorRT's persistent caches.

    Follows ``TORCH_HOME`` and ``HF_HOME``: ``$TORCHTRT_HOME`` if set, otherwise
    ``$XDG_CACHE_HOME/torch_tensorrt``, otherwise ``~/.cache/torch_tensorrt``.
    """
    if home := os.environ.get("TORCHTRT_HOME"):
        return Path(home).expanduser()
    if xdg_cache_home := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg_cache_home).expanduser() / "torch_tensorrt"
    try:
        return Path.home() / ".cache" / "torch_tensorrt"
    except (OSError, RuntimeError, KeyError):
        # A container can run under a uid with no passwd entry and no $HOME.
        return Path(tempfile.gettempdir()) / "torch_tensorrt"


class BlobStore(ABC):
    """Key-value storage of bytes that ``ArtifactCache`` builds on.

    Implement ``save`` and ``load`` to keep cache entries somewhere other than
    the local disk. Keys are made of letters, digits, ``-`` and ``_``. Both
    arguments are positional, so implementations may name them as they like.
    """

    @abstractmethod
    def save(self, key: str, blob: bytes, /) -> None:
        """Store ``blob`` under ``key``, replacing any existing entry."""

    @abstractmethod
    def load(self, key: str, /) -> Optional[bytes]:
        """Return the blob stored under ``key``, or ``None`` on a miss."""


class MemoryBlobStore(BlobStore):
    """Keep entries in a dict for the life of the process. Useful in tests."""

    def __init__(self) -> None:
        self.blobs: Dict[str, bytes] = {}

    def save(self, key: str, blob: bytes, /) -> None:
        self.blobs[key] = blob

    def load(self, key: str, /) -> Optional[bytes]:
        return self.blobs.get(key)


class DiskBlobStore(BlobStore):
    """Store entries as ``{directory}/{key}.blob`` with LRU eviction.

    A cache hit sets the entry's mtime to now, so eviction removes the least
    recently used entry, not the oldest written one. mtime is used rather than
    atime because relatime and noatime mounts do not keep atime current. Sizes
    are read from disk on every save, so several processes can share a
    directory and a store opened on an existing directory counts what is
    already there. Files and directories that are not ``*.blob`` entries are
    neither counted nor evicted.
    """

    # Not ".bin", so a timing or runtime cache file placed in this directory is
    # never counted or evicted.
    _SUFFIX = ".blob"
    _TMP_SUFFIX = ".tmp"
    # A temporary file this old is left over from a save that was killed. A
    # younger one may be a save in progress, so it is neither counted nor evicted.
    _STALE_TMP_SECONDS = 3600
    # Not a ".blob", so it is never counted or evicted.
    _LOCK_NAME = ".lock"
    # Seconds a save waits for another process's save before it gives up.
    _LOCK_TIMEOUT = 60

    def __init__(self, directory: Union[str, Path], max_size: int) -> None:
        # The directory is made on the first save, so a store that cannot make it
        # disables the cache with a warning instead of failing the compilation.
        self.directory = Path(directory)
        self.max_size = max_size
        _LOGGER.debug(
            f"Disk cache initialized (directory: {self.directory}, max size: {self.max_size})"
        )

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}{self._SUFFIX}"

    def _entries(self) -> List[Tuple[int, int, Path]]:
        """Return ``(mtime_ns, size, path)`` for every entry, oldest use first.

        Entries are the ``*.blob`` files and the stale ``*.tmp`` files that a
        killed save left behind, which can be as large as an entry.
        """
        entries = []
        stale_before = time.time_ns() - self._STALE_TMP_SECONDS * 1_000_000_000
        for pattern in (self._SUFFIX, self._TMP_SUFFIX):
            for path in self.directory.glob(f"*{pattern}"):
                try:
                    st = path.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if pattern is self._TMP_SUFFIX and st.st_mtime_ns > stale_before:
                    continue
                entries.append((st.st_mtime_ns, st.st_size, path))
        entries.sort()
        return entries

    @property
    def used_size(self) -> int:
        return sum(size for _, size, _ in self._entries())

    @property
    def available_size(self) -> int:
        return self.max_size - self.used_size

    def has_available_cache_size(self, needed_size: int) -> bool:
        """Whether ``needed_size`` more bytes fit without evicting anything."""
        return needed_size <= self.available_size

    def clear_cache(self, needed_min_size: int) -> None:
        """Evict least recently used entries until ``needed_min_size`` bytes are available, if possible.

        ``save`` calls this when the store is full, so a subclass can override it
        to change what is evicted.
        """
        self._evict(needed_min_size, keep=frozenset())

    def _evict(self, needed_min_size: int, keep: AbstractSet[Path]) -> None:
        """Evict least recently used entries other than ``keep`` until
        ``needed_min_size`` bytes are available, if possible."""
        if needed_min_size > self.max_size:
            _LOGGER.warning(
                f"The needed minimum size {needed_min_size} is larger than the total cache size {self.max_size}. Nothing will be cleared."
            )
            return

        entries = self._entries()
        # Everything on disk counts as used, including the protected entries.
        available = self.max_size - sum(size for _, size, _ in entries)
        entries = [e for e in entries if e[-1] not in keep]
        for _, size, path in entries:
            if available >= needed_min_size:
                break
            try:
                # missing_ok: another process evicted it first; its space is free either way.
                path.unlink(missing_ok=True)
            except OSError as e:
                _LOGGER.warning(f"Failed to remove cache entry {path}: {e}")
                continue
            available += size
            _LOGGER.debug(
                f"Removed cache entry {path}, available cache size: {available} bytes."
            )

    def save(self, key: str, blob: bytes, /) -> None:
        blob_size = len(blob)
        if blob_size > self.max_size:
            _LOGGER.warning(
                f"Cache entry {key} is not saved: its size {blob_size} is larger than the total cache size {self.max_size}."
            )
            return

        blob_path = self._path(key)
        tmp_path: Optional[Path] = None
        try:
            # The directory may have been removed since the store was made.
            self.directory.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file and rename it so a concurrent load never
            # reads a partly written entry. This happens outside the lock, so
            # saves only wait for each other during the check, eviction and rename.
            with tempfile.NamedTemporaryFile(
                dir=self.directory, prefix=key, suffix=self._TMP_SUFFIX, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(blob)
            # Under the lock, one save at a time checks the free space, evicts and
            # adds its entry, so processes sharing a directory cannot both pass
            # the check and then together go over the size limit.
            with FileLock(self.directory / self._LOCK_NAME, timeout=self._LOCK_TIMEOUT):
                # Overwriting an entry frees its space, so only the growth needs room.
                # Without this an equal-size rebuild at capacity evicts an unrelated entry.
                try:
                    replaced_size = blob_path.stat().st_size
                except OSError:
                    replaced_size = 0
                needed_size = max(blob_size - replaced_size, 0)

                if not self.has_available_cache_size(needed_size):
                    if (
                        getattr(self.clear_cache, "__func__", None)
                        is DiskBlobStore.clear_cache
                    ):
                        # The entry being replaced is already counted in
                        # needed_size, so evict other entries, never that one.
                        self._evict(needed_size, keep={blob_path})
                    else:
                        # An override of clear_cache, also one set on the
                        # instance, still decides what a save evicts.
                        self.clear_cache(needed_size)

                if not self.has_available_cache_size(needed_size):
                    _LOGGER.warning(
                        f"Cache entry {key} is not saved: its size {blob_size} is larger than the available cache size {self.available_size}."
                    )
                    tmp_path.unlink(missing_ok=True)
                    return
                tmp_path.replace(blob_path)
            _LOGGER.debug(f"Saved cache entry {blob_path}")
        except BaseException as e:
            # Also on an interrupt, so no partly written temporary file is left behind.
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            if not isinstance(e, Exception):
                raise
            if isinstance(e, Timeout):
                _LOGGER.warning(
                    f"Cache entry {key} is not saved: another process held the lock on {self.directory} for over {self._LOCK_TIMEOUT} s."
                )
            else:
                _LOGGER.warning(f"Failed to save cache entry {blob_path}: {e}")

    def load(self, key: str, /) -> Optional[bytes]:
        blob_path = self._path(key)
        try:
            blob = blob_path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as e:
            _LOGGER.warning(
                f"Ignoring cache entry {blob_path}, which could not be read ({e}); it will be rebuilt."
            )
            return None
        try:
            # Mark the entry as recently used for LRU eviction.
            os.utime(blob_path)
        except OSError as e:
            _LOGGER.debug(f"Could not update the access time of {blob_path}: {e}")
        _LOGGER.debug(f"Loaded cache entry {blob_path}")
        return blob


class ArtifactCache(ABC, Generic[T]):
    """A typed cache of one kind of artifact on top of a ``BlobStore``.

    Subclasses set ``namespace`` and ``version`` and implement ``encode`` and
    ``decode``. Raise ``version`` whenever the encoding changes: old entries
    then miss and age out of the store. Caching is best effort, so ``load``
    and ``save`` log failures instead of raising them.
    """

    namespace: ClassVar[str]
    version: ClassVar[int]

    def __init__(self, store: BlobStore) -> None:
        self.store = store

    def store_key(self, key: str) -> str:
        """The key this cache stores ``key`` under in its ``BlobStore``."""
        return f"{self.namespace}-v{self.version}-{key}"

    @abstractmethod
    def encode(self, value: T) -> bytes:
        """Serialize an artifact."""

    @abstractmethod
    def decode(self, blob: bytes) -> Optional[T]:
        """Deserialize an artifact, or return ``None`` to treat the entry as a miss."""

    def load(self, key: str) -> Optional[T]:
        """Return the artifact cached under ``key``, or ``None`` on a miss."""
        try:
            blob = self.store.load(self.store_key(key))
        except Exception as e:
            _LOGGER.warning(f"Failed to read the {self.namespace} cache for {key}: {e}")
            return None
        if blob is None:
            _LOGGER.debug(f"{self.namespace} cache miss for key {key}")
            return None
        try:
            value = self.decode(blob)
        except Exception as e:
            _LOGGER.warning(
                f"Ignoring unreadable {self.namespace} cache entry {key}: {e}"
            )
            return None
        if value is not None:
            _LOGGER.debug(f"{self.namespace} cache hit for key {key}")
        return value

    def save(self, key: str, value: T) -> bool:
        """Cache ``value`` under ``key``. Returns whether it was handed to the store."""
        try:
            blob = self.encode(value)
            self.store.save(self.store_key(key), blob)
        except Exception as e:
            _LOGGER.warning(f"Failed to save {self.namespace} cache entry {key}: {e}")
            return False
        _LOGGER.debug(f"Saved {self.namespace} cache entry {key}")
        return True
