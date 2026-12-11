# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import platform
import tempfile
from pathlib import Path

import torch
from torch_tensorrt._Device import Device
from torch_tensorrt._enums import EngineCapability, dtype
from torch_tensorrt._features import has_complex_decomposition


def _torchtrt_home() -> Path:
    """Root directory of Torch-TensorRT's persistent caches.

    Follows ``TORCH_HOME`` and ``HF_HOME``: ``$TORCHTRT_HOME`` if set, otherwise
    ``$XDG_CACHE_HOME/torch_tensorrt``, otherwise ``~/.cache/torch_tensorrt``.
    """
    if home := os.environ.get("TORCHTRT_HOME"):
        return Path(home).expanduser()
    if xdg_cache_home := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg_cache_home).expanduser() / "torch_tensorrt"
    return Path.home() / ".cache" / "torch_tensorrt"


TORCHTRT_HOME = _torchtrt_home()

DEVICE = None
DISABLE_TF32 = False
ASSUME_DYNAMIC_SHAPE_SUPPORT = False
DLA_LOCAL_DRAM_SIZE = 1073741824
DLA_GLOBAL_DRAM_SIZE = 536870912
DLA_SRAM_SIZE = 1048576
ENGINE_CAPABILITY = EngineCapability.STANDARD
WORKSPACE_SIZE = 0
MIN_BLOCK_SIZE = 5
PASS_THROUGH_BUILD_FAILURES = False
MAX_AUX_STREAMS = None
NUM_AVG_TIMING_ITERS = 1
VERSION_COMPATIBLE = False
OPTIMIZATION_LEVEL = None
SPARSE_WEIGHTS = False
TRUNCATE_DOUBLE = False
# When True, use PyTorch's upstream complex decomposition (pytorch/pytorch#169832)
# via complex_decomposition_adapter instead of the legacy hand-rolled
# complex_graph_detection pass (issue #4390).
#
# Defaults to whether upstream supports it (torch>=2.14.dev): on a supported
# torch the new path is used automatically, otherwise the legacy pass runs.
# Users can always override explicitly -- passing use_complex_decomposition to
# compile() wins over this default -- and the adapter re-checks the feature gate
# and falls back to the legacy pass if upstream is unavailable.
USE_COMPLEX_DECOMPOSITION = has_complex_decomposition()
USE_FAST_PARTITIONER = True
ENABLE_EXPERIMENTAL_DECOMPOSITIONS = False
REQUIRE_FULL_COMPILATION = False
DRYRUN = False
HARDWARE_COMPATIBLE = False
SUPPORTED_KERNEL_PRECISIONS = {
    dtype.f32,
    dtype.f16,
    dtype.bf16,
    dtype.i8,
    dtype.f8,
    dtype.f4,
}
TIMING_CACHE_PATH = str(TORCHTRT_HOME / "timing_cache.bin")
LAZY_ENGINE_INIT = False
CACHE_BUILT_ENGINES = False
REUSE_CACHED_ENGINES = False
ENGINE_CACHE_DIR = str(TORCHTRT_HOME / "engine_cache")
ENGINE_CACHE_SIZE = 5368709120  # 5GB
CUSTOM_ENGINE_CACHE = None
USE_FP32_ACC = False
REFIT_IDENTICAL_ENGINE_WEIGHTS = False
STRIP_ENGINE_WEIGHTS = False
IMMUTABLE_WEIGHTS = True
ENABLE_WEIGHT_STREAMING = False
ENABLE_CROSS_COMPILE_FOR_WINDOWS = False
TILING_OPTIMIZATION_LEVEL = "none"
L2_LIMIT_FOR_TILING = -1
TARGET_COMPUTE_CAPABILITIES = None
USE_DISTRIBUTED_MODE_TRACE = False
OFFLOAD_MODULE_TO_CPU = False
ENABLE_AUTOCAST = False
AUTOCAST_LOW_PRECISION_TYPE = None
AUTOCAST_EXCLUDED_NODES = set[str]()
AUTOCAST_EXCLUDED_NODE_NAMES = set[str]()
AUTOCAST_EXCLUDED_OPS = set[torch.fx.node.Target]()
AUTOCAST_MAX_OUTPUT_THRESHOLD = 512
AUTOCAST_MAX_DEPTH_OF_REDUCTION = None
AUTOCAST_CALIBRATION_DATALOADER = None
AUTOCAST_MODEL_REGIONS = "keep"
AUTOCAST_MODEL_CASTS = "keep"
ENABLE_RESOURCE_PARTITIONING = False
CPU_MEMORY_BUDGET = None
MAX_PARTITION_SIZE = None
DYNAMICALLY_ALLOCATE_RESOURCES = False
RELEASE_WEIGHTS_AFTER_BUILD = None
DECOMPOSE_ATTENTION = False
DISABLED_CONSTANT_FOLD_EXCLUSIONS = frozenset[str]()
ATTN_BIAS_IS_CAUSAL = True
FOLD_SHARED_KV_ATTENTION = False
STORE_REPEATED_CONSTANTS_ONCE = False
DEDUPLICATE_WEIGHTS = False
FALLBACK_DATA_DEPENDENT_OPS = False
FALLBACK_PYTORCH_PLUGIN_OPS = False
COLLAPSE_HIGH_RANK_PERMUTES = False
CONVERT_ANTIALIASED_RESIZE = None
GROUPED_MM_KERNEL = False
# Off, so a default compile keeps a statically shaped aten._grouped_mm in TensorRT.
GROUPED_MM_DENSE_MAX_MACS = None
REPLACE_INTERLEAVE_STACK_WITH_CAT = False
USE_FP32_POINTWISE = False

# Global Performance Tuning (TensorRT build-route knobs)
BUILD_ROUTE = None
TUNE_BUILD_ROUTES = None
TUNE_BUILD_ROUTE_FILE = None
TUNING_SEARCH = "mixed-fast"
TUNING_TIMEOUT_S = -1
TUNING_CACHE_FILE = None
TUNING_CONTINUE = False
TUNING_DRY_RUN = False
ACCURACY_THRESHOLD = None
ACCURACY_ALGORITHM = "l0"
ACCURACY_ATOL = 1e-5
ACCURACY_RTOL = 1e-5

if platform.system() == "Linux":
    import pwd

    try:
        current_user = pwd.getpwuid(os.getuid())[0]
    except KeyError:
        # A container can run under a uid that has no passwd entry.
        current_user = str(os.getuid())
else:
    import getpass

    current_user = getpass.getuser()

DEBUG_LOGGING_DIR = os.path.join(
    tempfile.gettempdir(), f"torch_tensorrt_{current_user}/debug_logs"
)

# ---------------------------------------------------------------------------
# Runtime-only knobs (see torch_tensorrt.runtime.RuntimeSettings). Defaults
# live here to mirror compilation-settings convention; the dataclass imports
# from this module.
# ---------------------------------------------------------------------------
DYNAMIC_SHAPES_KERNEL_SPECIALIZATION_STRATEGY = "lazy"
CUDA_GRAPH_STRATEGY = "disabled"
# Per-user, next to ENGINE_CACHE_DIR. Users can override via
# ``RuntimeSettings(runtime_cache="/different/path")`` or a runtime CM.
RUNTIME_CACHE_PATH = str(TORCHTRT_HOME / "runtime_cache.bin")


def default_device() -> Device:
    if not torch.cuda.is_available():
        return Device(gpu_id=0)
    return Device(gpu_id=torch.cuda.current_device())
