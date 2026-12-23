.. _engine_cache:

Engine Caching
==============

TRT engine compilation is the most expensive step in the Torch-TensorRT workflow. For
repeated compilations of the same model (e.g., after process restart, during
hyperparameter search, or in CI), the engine cache eliminates redundant builds by
persisting compiled engines to disk and reloading them on a cache hit.

----

Enabling the Cache
------------------

Pass ``cache_built_engines=True`` and ``reuse_cached_engines=True`` to
:func:`~torch_tensorrt.dynamo.compile`:

.. code-block:: python

    import torch
    import torch_tensorrt

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        cache_built_engines=True,
        reuse_cached_engines=True,
    )

By default the cache lives at ``$TORCHTRT_HOME/engine/`` with a 5 GB size
limit. ``TORCHTRT_HOME`` defaults to ``$XDG_CACHE_HOME/torch_tensorrt``, or
``~/.cache/torch_tensorrt`` when ``XDG_CACHE_HOME`` is not set, in the same way as
``TORCH_HOME`` and ``HF_HOME``. Set ``TORCHTRT_HOME`` before importing
``torch_tensorrt`` to move every default cache at once.

Customize the cache location and size:

.. code-block:: python

    from torch_tensorrt._cache import DiskBlobStore

    my_cache = DiskBlobStore(
        directory="/data/trt_cache",
        max_size=20 * 1024**3,  # 20 GB
    )

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        cache_built_engines=True,
        reuse_cached_engines=True,
        custom_engine_cache=my_cache,
    )

----

What Gets Cached
-----------------

Each TRT subgraph is cached independently under a SHA-256 hash derived from three
components:

1. **Graph structure** — a canonicalized string of node ops and targets (placeholder
   names are normalized so renaming inputs does not bust the cache).
2. **Input specs** — the ``min/opt/max`` shapes and dtypes of each input tensor.
3. **Engine-invariant settings** — the subset of
   :class:`~torch_tensorrt.dynamo.CompilationSettings` that affect the compiled engine
   (see :ref:`engine-invariant-settings`). Settings like ``dryrun`` do not
   affect the cache key.

Each cache entry stores:

* The serialized TRT engine bytes.
* Input and output tensor names.
* The original input specs (for verification on reload).
* The weight name map (for refit support).
* Whether the engine requires an output allocator (data-dependent shape ops).

Cache entries are stored as ``{cache_dir}/engine/v1-{hash}.blob``. Entries written by older
releases as ``{cache_dir}/{hash}/blob.bin`` are not read; delete the old cache
directory after upgrading.

----

Cache Invalidation
-------------------

The cache is **automatically invalidated** when any engine-invariant setting changes.
The following changes always require a cache miss (engine rebuild):

* ``max_aux_streams``
* ``version_compatible`` / ``hardware_compatible``
* ``optimization_level``
* ``disable_tf32`` / ``sparse_weights``
* ``engine_capability``
* ``immutable_weights`` / ``refit_identical_engine_weights`` / ``enable_weight_streaming``
* ``tiling_optimization_level`` / ``l2_limit_for_tiling``
* All ``autocast_*`` settings except ``autocast_calibration_dataloader``

The key also covers the build environment: the Torch-TensorRT version, the TensorRT
product (TensorRT or TensorRT-RTX) and version, and the GPU (its compute capability and
name, since GPUs of one compute capability can differ in L2 size, clocks and SM count).
An engine built for another environment is a miss and is rebuilt under its own key, so a
cache shared across a TensorRT upgrade or between different GPUs, such as a shared home
directory on a cluster, stays correct. With ``hardware_compatible=True`` on TensorRT the
GPU is not part of the key, and with ``target_compute_capabilities`` the listed targets
replace the current GPU, since those engines are built to be reused across them.
``version_compatible`` does not remove the TensorRT version from the key, and
``hardware_compatible`` has no effect on TensorRT-RTX. With
``strip_engine_weights=False``, a cached engine that the current TensorRT runtime cannot
deserialize is also rebuilt and overwritten.

Changes to ``min_block_size``, ``torch_executed_ops``, ``dryrun``,
``pass_through_build_failures``, etc. do **not** invalidate cached engines.

----

Eviction
--------

When a new engine would exceed the configured ``engine_cache_size``,
``DiskEngineCache`` evicts the least-recently-used entries until enough space is
available. Each cache hit sets the entry's modification time to the current time, so
eviction follows use rather than creation and does not depend on the filesystem
recording access times (``relatime`` and ``noatime`` mounts do not). Used space is
measured from the directory on every save, so several processes can share one cache
directory. An engine larger than the total cache size is not cached, and a warning is
logged.

Each kind of artifact has its own subdirectory with its own size limit, and only the
``*.blob`` entries in it are counted or evicted. Engines are in ``engine/`` and CuTe DSL
PTX (``TORCH_TENSORRT_CUTEDSL_CACHE_DIR``) is in ``cutedsl-ptx/``, so the two can use
the same directory without evicting each other. ``engine_cache_size`` limits engines
only. For the engines' ``used_size``, ``available_size`` and ``clear_cache``, ask
``store.partition("engine")``. Stores of the same kind
that share a directory also share its entries, so the smallest of their limits applies.

To change what is evicted, subclass ``DiskBlobStore`` and override
``clear_cache(needed_min_size, directory, keep)``, which a save calls when a directory is
full.

Cache entries are read back with ``pickle``, so anyone who can write to the cache directory can run
code in every process that uses it. Use a directory that only you, or users you trust, can write to.

----

Timing Cache
-------------

Separate from the engine cache, TRT maintains a **timing cache** that records kernel
benchmark results. This speeds up subsequent engine builds for similar subgraphs even on
a cold engine cache, because TRT can skip re-benchmarking known-fast kernels.

The timing cache is always active and persisted at ``timing_cache_path``:

.. code-block:: python

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        timing_cache_path="/data/trt_cache/timing_cache.bin",
    )

The default path is ``$TORCHTRT_HOME/timing_cache.bin``.

.. note::

   The timing cache is **not used with TensorRT-RTX**, which does not perform
   autotuning. For TensorRT-RTX, see the *Runtime Cache* section below.

Runtime Cache (TensorRT-RTX)
-----------------------------

TensorRT-RTX uses JIT compilation at inference time. The **runtime cache** stores
these compilation results so that kernels and execution graphs are not recompiled
on subsequent runs. This is analogous to the timing cache but operates at inference
time rather than build time.

The runtime cache is automatically created when using TensorRT-RTX and can be
persisted to disk via ``runtime_cache_path``:

.. code-block:: python

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        runtime_cache_path="/data/trt_cache/runtime_cache.bin",
    )

The default path is ``$TORCHTRT_HOME/runtime_cache.bin``.

The cache is saved to disk when the module is destroyed (garbage collected) and
loaded on subsequent compilations with the same path. File locking is used to
prevent corruption when multiple processes share the same cache file.

----

Custom Cache Backends
-----------------------

To store engines in a location other than the local disk (e.g., a shared object store,
a database), implement the ``BlobStore`` interface:

.. code-block:: python

    from torch_tensorrt._cache import BlobStore
    from typing import Optional

    class S3EngineCache(BlobStore):
        def __init__(self, bucket: str, prefix: str = "trt_engines/"):
            import boto3
            self.s3 = boto3.client("s3")
            self.bucket = bucket
            self.prefix = prefix

        def save(self, hash: str, blob: bytes) -> None:
            key = f"{self.prefix}{hash}.blob"
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=blob)

        def load(self, hash: str) -> Optional[bytes]:
            key = f"{self.prefix}{hash}.blob"
            try:
                resp = self.s3.get_object(Bucket=self.bucket, Key=key)
                return resp["Body"].read()
            except self.s3.exceptions.NoSuchKey:
                return None

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        cache_built_engines=True,
        reuse_cached_engines=True,
        custom_engine_cache=S3EngineCache("my-model-cache-bucket"),
    )

The two methods you must implement:

``save(key: str, blob: bytes) -> None``
    Persist the blob under the given key, replacing any existing entry.

``load(key: str) -> Optional[bytes]``
    Return the blob for the given key, or ``None`` on a cache miss.
    Returning ``None`` causes a normal engine build and subsequent ``save`` call.

The store only sees bytes. Keys start with the kind of artifact and its format
version (``engine-v1-...``), so different kinds of artifact can share one store, and
entries in an older format are simply never read again. To keep the kinds apart, for
example to give each its own limit, override ``partition(name)`` to return the store for
one kind. The
engine key, format and checks live in ``torch_tensorrt.dynamo._engine_cache.EngineCache``,
which wraps the store you pass.

Custom caches that subclass the older ``BaseEngineCache`` and implement ``save`` and
``load`` keep working: ``BaseEngineCache`` is now a ``BlobStore``.

----

Weightless Engines (TRT ≥ 10.14)
-----------------------------------

On TRT 10.14 and later, engines can be serialized **without weights** using TRT's
``INCLUDE_REFIT`` flag. This significantly reduces cache storage for models where the
architecture is shared across many weight variants (e.g., different fine-tuned
checkpoints of the same base model):

.. code-block:: python

    trt_gm = torch_tensorrt.dynamo.compile(
        exported_program,
        arg_inputs=inputs,
        strip_engine_weights=True,
        cache_built_engines=True,
        reuse_cached_engines=True,
        immutable_weights=False,
    )

On a cache hit the weightless engine is loaded and refitted with the current weights
before inference. The ``strip_engine_weights`` setting is part of the engine-invariant
set on TRT < 10.14 (different cache key), but handled automatically by TRT itself on
10.14+.
