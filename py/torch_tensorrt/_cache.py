# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Persistent caches shared across Torch-TensorRT.

Two layers:

* ``BlobStore`` maps string keys to bytes. ``DiskBlobStore`` keeps them in one
  directory with LRU eviction; users implement ``BlobStore`` to cache somewhere
  else, such as an object store.
* ``ArtifactCache`` is a typed cache on top of a store. Each subclass owns the
  encoding of one kind of artifact (such as TensorRT engines or kernels)
  and a namespace. It keeps its entries in the partition of the store for that
  namespace, under keys that start with the format version, so a format change
  simply misses. A partition is the same store with the namespace in front of
  every key. ``DiskBlobStore`` separates the two with ``/``, so each namespace is a
  subdirectory with its own size budget, and several caches can share one store
  without a kind of large artifact, or a smaller size limit, evicting the entries
  of another.

This module imports only the standard library and ``filelock``, so any part of
the package can use it.
"""

import functools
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


@functools.lru_cache(maxsize=None)
def _private_temp_dir(temp_dir: str) -> Path:
    """A directory in ``temp_dir`` that only this user can access, the same one for
    every process of the user if possible.

    It is for files that another user must not replace or read: cached engines, which
    are unpickled, plugin libraries, which are loaded, and offloaded weights. Everyone
    can write to the temporary directory, so the directory is made here, and one that
    is already there is used only if it is this user's and closed to everyone else.
    """
    if not hasattr(os, "getuid"):
        # Windows, where the temporary directory is already per user.
        return Path(temp_dir) / "torch_tensorrt"
    private = Path(temp_dir) / f"torch_tensorrt_private_{os.getuid()}"
    try:
        private.mkdir(mode=0o700, exist_ok=True)
        st = private.lstat()  # not stat, which would follow another user's symlink
        if (
            stat.S_ISDIR(st.st_mode)
            and st.st_uid == os.getuid()
            and not st.st_mode & 0o077
        ):
            return private
    except OSError:
        pass
    fresh = Path(tempfile.mkdtemp(prefix="torch_tensorrt_private_", dir=temp_dir))
    _LOGGER.warning(
        f"{private} is not a directory that only this user can access, so this process "
        f"keeps its files in {fresh} instead. Later processes will not reuse them or "
        "clean them up. Remove the first directory, or set TMPDIR to another one."
    )
    return fresh


def torchtrt_home() -> Path:
    """Root directory of Torch-TensorRT's persistent caches.

    Follows ``TORCH_HOME`` and ``HF_HOME``: ``$TORCHTRT_HOME`` if set, otherwise
    ``$XDG_CACHE_HOME/torch_tensorrt``, otherwise ``~/.cache/torch_tensorrt``. Without
    a home directory, it is a private directory in the system temporary directory.
    """
    if home := os.environ.get("TORCHTRT_HOME"):
        return Path(home).expanduser()
    if xdg_cache_home := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg_cache_home).expanduser() / "torch_tensorrt"
    try:
        return Path.home() / ".cache" / "torch_tensorrt"
    except (OSError, RuntimeError, KeyError):
        # A container can run under a uid with no passwd entry and no $HOME.
        return _private_temp_dir(tempfile.gettempdir())


class BlobStore(ABC):
    """Key-value storage of bytes that ``ArtifactCache`` builds on.

    Implement ``save`` and ``load`` to keep cache entries somewhere other than
    the local disk. Keys are made of letters, digits, ``-`` and ``_``. Both
    arguments are positional, so implementations may name them as they like.
    """

    # What ``partition`` puts between a namespace and a key.
    namespace_separator: str = "-"

    @abstractmethod
    def save(self, key: str, blob: bytes, /) -> None:
        """Store ``blob`` under ``key``, replacing any existing entry."""

    @abstractmethod
    def load(self, key: str, /) -> Optional[bytes]:
        """Return the blob stored under ``key``, or ``None`` on a miss."""

    def partition(self, name: str) -> "BlobStore":
        """The store that holds the entries of the artifact kind ``name``.

        It calls this store's ``save`` and ``load`` with the name and
        ``namespace_separator`` in front of every key. An empty name is no
        namespace, so it gives this store itself.
        """
        if not name:
            return self
        return _PrefixedStore(self, f"{name}{self.namespace_separator}")


class _PrefixedStore(BlobStore):
    """A view of a store that puts ``prefix`` in front of every key."""

    def __init__(self, store: BlobStore, prefix: str) -> None:
        self._store, self._prefix = store, prefix

    def save(self, key: str, blob: bytes, /) -> None:
        self._store.save(self._prefix + key, blob)

    def load(self, key: str, /) -> Optional[bytes]:
        return self._store.load(self._prefix + key)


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

    A key may name a subdirectory, as in ``engine/v1-abc``, which is how the
    partitions are laid out, and ``max_size`` limits each directory on its own.
    ``used_size``, ``available_size`` and ``clear_cache`` cover ``directory``
    itself; ask ``partition(name)`` for those of a namespace.

    A partition is a view of this store, not a store of its own, which limits
    what a subclass can assume:

    * ``save`` and ``load`` are called for every partition, with keys such as
      ``engine/v1-abc``. An override must accept the ``/``, for example by
      creating the parent directory or by passing the key on unchanged.
    * An override of ``clear_cache`` must take ``directory`` and ``keep``, and
      evict from ``directory``, which is not always ``self.directory``. With
      only ``needed_min_size`` in its signature, saves to a full directory fail
      with a warning.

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
    namespace_separator = "/"

    def __init__(self, directory: Union[str, Path], max_size: int) -> None:
        # The directory is made on the first save, so a store that cannot make it
        # disables the cache with a warning instead of failing the compilation.
        self.directory = Path(directory)
        self.max_size = max_size
        _LOGGER.debug(
            f"Disk cache initialized (directory: {self.directory}, max size: {self.max_size})"
        )

    def partition(self, name: str) -> Union["DiskBlobStore", "_DiskPartition"]:
        # Without this, an empty name would give keys that start with "/", which
        # are paths from the filesystem root.
        if not name:
            return self
        return _DiskPartition(self, name)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}{self._SUFFIX}"

    def _entries(self, directory: Path) -> List[Tuple[int, int, Path]]:
        """Return ``(mtime_ns, size, path)`` for every entry of ``directory``, oldest
        use first.

        Entries are the ``*.blob`` files and the stale ``*.tmp`` files that a
        killed save left behind, which can be as large as an entry.
        """
        entries = []
        stale_before = time.time_ns() - self._STALE_TMP_SECONDS * 1_000_000_000
        for pattern in (self._SUFFIX, self._TMP_SUFFIX):
            for path in directory.glob(f"*{pattern}"):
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

    def _used_size(self, directory: Path, keep: AbstractSet[Path] = frozenset()) -> int:
        """Size of the entries of ``directory``, other than ``keep``."""
        return sum(
            size for _, size, path in self._entries(directory) if path not in keep
        )

    @property
    def used_size(self) -> int:
        return self._used_size(self.directory)

    @property
    def available_size(self) -> int:
        return self.max_size - self.used_size

    def has_available_cache_size(
        self,
        needed_size: int,
        directory: Optional[Path] = None,
        keep: AbstractSet[Path] = frozenset(),
    ) -> bool:
        """Whether ``needed_size`` bytes fit next to the entries other than ``keep``
        without evicting anything."""
        return needed_size <= self.max_size - self._used_size(
            directory or self.directory, keep
        )

    def clear_cache(
        self,
        needed_min_size: int,
        directory: Optional[Path] = None,
        keep: AbstractSet[Path] = frozenset(),
    ) -> None:
        """Evict least recently used entries of ``directory`` until ``needed_min_size``
        bytes are available, if possible.

        ``keep`` holds the entry that a save is about to replace. It is not evicted,
        and its size does not count as used.

        ``save`` calls this when a directory is full, so a subclass can override it
        to change what is evicted.
        """
        directory = directory or self.directory
        if needed_min_size > self.max_size:
            _LOGGER.warning(
                f"The needed minimum size {needed_min_size} is larger than the total cache size {self.max_size}. Nothing will be cleared."
            )
            return

        entries = [e for e in self._entries(directory) if e[-1] not in keep]
        available = self.max_size - sum(size for _, size, _ in entries)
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
        directory = blob_path.parent
        tmp_path: Optional[Path] = None
        try:
            # The directory may have been removed since the store was made.
            directory.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file and rename it so a concurrent load never
            # reads a partly written entry. This happens outside the lock, so
            # saves only wait for each other during the check, eviction and rename.
            with tempfile.NamedTemporaryFile(
                dir=directory,
                prefix=blob_path.stem,
                suffix=self._TMP_SUFFIX,
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(blob)
            # Under the lock, one save at a time checks the free space, evicts and
            # adds its entry, so processes sharing a directory cannot both pass
            # the check and then together go over the size limit.
            with FileLock(directory / self._LOCK_NAME, timeout=self._LOCK_TIMEOUT):
                # The new blob takes the place of this entry, so the entry neither
                # counts as used nor is evicted to make room.
                keep = {blob_path}
                if not self.has_available_cache_size(blob_size, directory, keep):
                    self.clear_cache(blob_size, directory, keep=keep)

                if not self.has_available_cache_size(blob_size, directory, keep):
                    _LOGGER.warning(
                        f"Cache entry {key} is not saved: its size {blob_size} is larger than the available cache size {self.max_size - self._used_size(directory, keep)}."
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
                    f"Cache entry {key} is not saved: another process held the lock on {directory} for over {self._LOCK_TIMEOUT} s."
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


class _DiskPartition(_PrefixedStore):
    """The namespace ``name`` of a ``DiskBlobStore``: one of its subdirectories."""

    def __init__(self, store: DiskBlobStore, name: str) -> None:
        super().__init__(store, f"{name}{store.namespace_separator}")
        self._disk = store
        self.directory = store.directory / name

    @property
    def used_size(self) -> int:
        return self._disk._used_size(self.directory)

    @property
    def available_size(self) -> int:
        return self._disk.max_size - self.used_size

    def clear_cache(self, needed_min_size: int) -> None:
        """``DiskBlobStore.clear_cache`` on this namespace only."""
        self._disk.clear_cache(needed_min_size, self.directory)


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
        self.store = store.partition(self.namespace)

    def store_key(self, key: str) -> str:
        """The key this cache stores ``key`` under in its partition of the store."""
        return f"v{self.version}-{key}"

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
