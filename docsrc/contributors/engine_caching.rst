.. _engine_caching_design:

Engine Caching
===============

.. note::

   This page documents the design for engine caching in Torch-TensorRT. The original
   design discussion is `RFC #2957 <https://github.com/pytorch/TensorRT/discussions/2957>`_.

Goal
----

Boost performance when calling ``torch.compile()`` or ``torch_tensorrt.compile()``
by reusing previously compiled TensorRT engines rather than recompiling the model
every time. Engine compilation (including kernel auto-tuning) can take minutes to
hours for large models; caching eliminates this overhead on subsequent runs.

High-Level Flow
----------------

After the partitioning phase, each TRT subgraph is hashed and looked up in the
cache before invoking the builder:

.. code-block:: text

    FX Graph
        │
        ▼
    Partition into TRT / PyTorch subgraphs
        │
        ▼  (per TRT subgraph)
    ┌──────────────────────────────────┐
    │  hash subgraph (architecture     │
    │  only — weights zeroed out)       │
    └───────────┬──────────────────────┘
                │
        ┌───────▼──────────┐
        │  cache hit?       │
        └───┬───────────┬──┘
           Yes           No
            │             │
            ▼             ▼
        load engine    build engine
        refit weights  save to cache
            │             │
            └──────┬───────┘
                   ▼
           serialized TRT engine

.. image:: https://github.com/pytorch/TensorRT/assets/29559374/f67aa8b3-ee43-4c46-a797-5da958e69a89
   :alt: Engine caching pipeline diagram

User API
---------

Engine caching is controlled by the ``cache_built_engines`` and
``reuse_cached_engines`` compilation settings:

.. code-block:: python

    import torch_tensorrt

    trt_gm = torch_tensorrt.compile(
        model,
        arg_inputs=inputs,
        cache_built_engines=True,   # save engines to disk after building
        reuse_cached_engines=True,  # load engines from disk on cache hit
    )

A higher-level wrapper, ``MutableTorchTensorRTModule``, enables engine caching
transparently alongside weight refit:

.. code-block:: python

    from torch_tensorrt.dynamo import MutableTorchTensorRTModule

    mutable = MutableTorchTensorRTModule(model, config=settings)
    # first call compiles and caches; subsequent calls reuse the cache

Design
-------

Graph Hashing
^^^^^^^^^^^^^

Two graphs are considered *isomorphic* if they share the same operator topology and
layer configuration. Weights are intentionally excluded — the cache key depends only
on architecture so that weight-updated variants of the same model still hit the cache.

Implementation:

1. All named parameters in the ``torch.fx.GraphModule`` are zeroed in-place.
2. PyTorch Inductor's ``FxGraphCachePickler`` hashes the resulting structure.

.. code-block:: python

    from torch._inductor.codecache import FxGraphCachePickler

    for name, param in gm.named_parameters():
        param.data.zero_()

    hash_val = FxGraphCachePickler.get_hash(gm)

Cache Operations
^^^^^^^^^^^^^^^^

Caching has two layers, in ``torch_tensorrt/_cache.py``:

* ``BlobStore`` — storage of bytes under string keys (``save(key, blob)``,
  ``load(key)``). Users implement it for remote storage.

  * ``DiskBlobStore`` — ``<directory>/<key>.blob`` files with LRU eviction. This is
    the default. Its size limit covers every ``*.blob`` directly in its directory,
    whichever cache wrote it, and nothing in subdirectories.
  * ``MemoryBlobStore`` — a ``dict``; useful for testing.

* ``ArtifactCache[T]`` — a typed cache of one kind of artifact on top of a store. A
  subclass sets ``namespace`` and ``version`` and implements ``encode`` and
  ``decode``. Keys are stored as ``<namespace>-v<version>-<key>``, so several caches
  share one store, and its size budget, and raising ``version`` makes old entries
  miss and age out. A cache that needs its own budget uses its own directory.
  Failures to decode or save are logged and treated as misses.

  * ``EngineCache`` (``dynamo/_engine_cache.py``) — weight-stripped engines and
    their metadata. ``get_hash`` covers the graph, input specs, engine-invariant
    settings, TensorRT product and version, Torch-TensorRT version, and GPU name and
    compute capability.
  * ``_PtxCache`` (``kernels/_cutedsl.py``) — CuTe DSL PTX, when
    ``TORCH_TENSORRT_CUTEDSL_CACHE_DIR`` is set. It keeps its entries in a
    ``cutedsl-ptx/`` subdirectory with its own 1 GiB limit, so that directory can
    also be the engine cache directory without either cache evicting the other.

``BaseEngineCache`` and ``DiskEngineCache`` remain as compatibility names: the first
is a ``BlobStore`` with the old ``get_hash``/``pack``/``insert``/``check`` helpers,
the second is a ``DiskBlobStore``.

Cache Eviction
^^^^^^^^^^^^^^

The ``DiskEngineCache`` uses a **Least Recently Used (LRU)** eviction strategy with
a configurable maximum cache directory size. When the limit is reached the least
recently used entry is removed first. ``load`` sets the entry's mtime on every hit, and
eviction orders entries by mtime, so recency does not depend on filesystem atime.

``save`` evicts through the private ``_evict(needed_min_size, keep)``, which never
removes the entry being overwritten, as its size is already credited to the save.
``clear_cache(needed_min_size)`` stays the public hook: if a subclass or an instance
overrides it, ``save`` calls the override instead, so custom eviction written against
the old ``DiskEngineCache`` still runs.

Weight Refit on Cache Hit
^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the hash ignores weights, a cache hit for a model with *updated* weights
requires re-applying the new weights to the loaded engine. This is done via the
:ref:`weight refit <weight_refit_design>` subsystem — the refit map constructed
during the original compilation is reused to copy new weight values into the cached
engine without rebuilding from scratch.

Cache Structure on Disk
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

    $TORCHTRT_HOME/                     (default ~/.cache/torch_tensorrt)
    ├── engine_cache/                   (engine_cache_dir)
    │   └── engine-v1-<hash>.blob       (packed TRT engine and metadata)
    ├── trtllm/                         (downloaded TensorRT-LLM plugin)
    ├── timing_cache.bin                (timing_cache_path)
    └── runtime_cache.bin               (runtime_cache_path, TensorRT-RTX)

Custom Cache Backends
^^^^^^^^^^^^^^^^^^^^^^

Users can supply their own cache backend by subclassing ``BaseEngineCache``:

.. code-block:: python

    from torch_tensorrt.dynamo import BaseEngineCache

    class MyS3Cache(BaseEngineCache):
        def save(self, hash, serialized_engine, ...):
            # upload to S3
            ...

        def load(self, hash):
            # download from S3 or return None
            ...

    trt_gm = torch_tensorrt.compile(
        model, arg_inputs=inputs,
        cache_built_engines=True,
        reuse_cached_engines=True,
        custom_engine_cache=MyS3Cache(),
    )

Related
-------

* :ref:`weight_refit_design` — weight refit is invoked on every cache hit.
* :ref:`execution` — the runtime module that executes compiled engines.
* `Examples: engine_caching_example.py <https://github.com/pytorch/TensorRT/blob/main/examples/dynamo/engine_caching_example.py>`_
* `Examples: engine_caching_bert_example.py <https://github.com/pytorch/TensorRT/blob/main/examples/dynamo/engine_caching_bert_example.py>`_
