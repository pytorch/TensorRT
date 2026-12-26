# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import ctypes
import getpass
import logging
import os
import platform
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Optional, Tuple

import tensorrt as trt
import torch

logger = logging.getLogger(__name__)

_WHL_CPYTHON_VERSION = "cp310"
_TENSORRT_LLM_VERSION_ = "1.2.0"
# TensorRT major.minor that the TRT-LLM release above is compatible with.
# Checked in is_platform_supported_for_trtllm() before attempting to
# download/load the plugin, since a mismatch otherwise surfaces as an opaque
# "libnvinfer.so.<N>: cannot open shared object file" error at dlopen time.
_TENSORRT_LLM_REQUIRED_TENSORRT_MAJOR_MINOR_ = "10.14"

# The delegate links CUDA 13 libraries. The pinned ExecuTorch has only these CUDA 13 builds.
# The versions are a copy of the list in packaging/executorch_runtime_version.py, which an
# installed wheel does not have. A test asserts the two agree.
EXECUTORCH_CUDA_MAJOR = "13"
EXECUTORCH_CUDA_VERSIONS = ("13.2", "13.4")


def sanitized_torch_version() -> Any:
    return (
        torch.__version__
        if ".nv" not in torch.__version__
        else torch.__version__.split(".nv")[0]
    )


def executorch_install_channel() -> str | None:
    """Return the CUDA channel, such as cu132, matching the active PyTorch CUDA build, if supported.

    Names the channel matching the installed torch. It does not promise that channel exists,
    because PyTorch publishes a new CUDA minor before ExecuTorch fills it.
    """
    cuda_version = torch.version.cuda or ""
    major, _, minor = cuda_version.partition(".")
    if major != EXECUTORCH_CUDA_MAJOR or not minor.isdigit():
        return None
    return f"cu{major}{minor}"


def is_platform_supported_for_executorch() -> bool:
    return platform.system() == "Linux" or (
        platform.system() == "Windows"
        and platform.machine().lower() in {"amd64", "x86_64"}
    )


def _build_record(name: str) -> str:
    """Return a value the build wrote into _version.py, or an empty string if it wrote none."""
    from torch_tensorrt import _version

    return getattr(_version, name, "")


def _executorch_index_options(cuda: str) -> str:
    """Return the pip options naming the indexes with this wheel's delegate and pinned ExecuTorch.

    A development ExecuTorch build is only on the nightly index, a release candidate on the test
    index, and a release on the stable index.
    """
    # A version file older than this record was written by a source build pinning a development
    # ExecuTorch.
    executorch = _build_record("__executorch_channel__") or "nightly"
    delegate = executorch
    if _build_record("__executorch_runtime_version__"):
        # A PyPI wheel records pypi, or no channel on Windows or before that record existed. PyPI has
        # one delegate per platform at most, while the stable index keeps the release's delegate, and
        # the ExecuTorch release it pins, for every CUDA version ExecuTorch has a build for.
        delegate = _build_record("__executorch_runtime_channel__")
        if delegate in ("", "pypi"):
            delegate = ""
            if executorch == "test":
                executorch = ""
    indexes = [
        f"{channel}/{cuda}" if channel else cuda
        for channel in dict.fromkeys((delegate, executorch))
    ]
    return " ".join(
        f"--extra-index-url https://download.pytorch.org/whl/{index}"
        for index in indexes
    )


def _executorch_uses_rtx() -> bool:
    features = getattr(
        sys.modules.get("torch_tensorrt._features"), "ENABLED_FEATURES", None
    )
    return bool(getattr(features, "tensorrt_rtx", False))


def _executorch_companion_distribution() -> str:
    return (
        "torch-tensorrt-executorch-rtx-runtime"
        if _executorch_uses_rtx()
        else "torch-tensorrt-executorch-runtime"
    )


def _cuda_without_executorch() -> str:
    """Return this wheel's or PyTorch's CUDA 13 version if it has no ExecuTorch build."""
    for v in (_build_record("__cuda_version__"), torch.version.cuda or ""):
        if (
            v[:3] == f"{EXECUTORCH_CUDA_MAJOR}."
            and v[3:].isdigit()
            and v not in EXECUTORCH_CUDA_VERSIONS
        ):
            return v
    return ""


def executorch_install_command() -> str:
    """Return an install command, or guidance for an unsupported CUDA build.

    Adding this package's missing extra does not need a blanket --upgrade. Naming the installed
    version keeps pip from swapping in a different torch_tensorrt release to satisfy the extra.
    Naming the recorded delegate keeps the ExecuTorch build it pins where the extra leaves the
    delegate out. --pre permits prerelease candidates.
    """
    if _executorch_uses_rtx() or _cuda_without_executorch():
        return executorch_runtime_install_command()
    channel = executorch_install_channel()
    if channel is None or not is_platform_supported_for_executorch():
        return (
            f"This ExecuTorch integration requires Linux or Windows x86-64 with a PyTorch CUDA "
            f"{' or '.join(EXECUTORCH_CUDA_VERSIONS)} build. Use matching PyTorch, ExecuTorch and "
            "Torch-TensorRT wheels in a fresh environment."
        )
    delegate = _build_record("__executorch_runtime_version__")
    # The extra may require the delegate built for this wheel's CUDA channel, not torch's.
    cuda = delegate.partition("+")[2] or channel
    project = "torch_tensorrt_rtx" if _executorch_uses_rtx() else "torch_tensorrt"
    requirements = f'"{project}[executorch]=={_build_record("__version__")}" '
    if delegate:
        requirements += f'"{_executorch_companion_distribution()}=={delegate}" '
    return f"pip install --pre {requirements}" + _executorch_index_options(cuda)


def executorch_runtime_install_command() -> str:
    """Return the install command for the delegate built with this wheel, or why there is none.

    The build records the companion built beside this wheel. Where the executorch extra can find
    it, the extra requires exactly that version; otherwise a hand install has to name it.
    """
    if _executorch_uses_rtx():
        # The RTX project name is not reserved on PyPI yet. A recorded build version
        # does not make that name a trusted install source, including for release wheels.
        # TODO: Once torch-tensorrt-executorch-rtx-runtime is reserved and published on
        # PyPI, remove this fallback so the install command below names that distribution.
        return (
            "torch-tensorrt-executorch-rtx-runtime is not published for installation. "
            "Build it from source with TORCH_TENSORRT_EXECUTORCH_USE_RTX=1 and the CUDA "
            f"{' or '.join(EXECUTORCH_CUDA_VERSIONS)} wheels of PyTorch, ExecuTorch and "
            "Torch-TensorRT-RTX; see py/torch-tensorrt-executorch-runtime/README.md in the "
            "Torch-TensorRT repository."
        )
    if missing := _cuda_without_executorch():
        return (
            f"The pinned ExecuTorch has no CUDA {missing} build. Use the CUDA "
            f"{' or '.join(EXECUTORCH_CUDA_VERSIONS)} wheels of PyTorch, ExecuTorch and "
            "Torch-TensorRT in a fresh environment."
        )
    version = _build_record("__executorch_runtime_version__")
    if not version:
        return (
            "This Torch-TensorRT build has no matching delegate. The standard CUDA "
            f"{' and '.join(EXECUTORCH_CUDA_VERSIONS)} wheels for Linux (x86-64 and aarch64) and Windows x86-64 "
            "have one; other builds require a source-built delegate. For TensorRT-RTX, set "
            "TORCH_TENSORRT_EXECUTORCH_USE_RTX=1 when building the companion. To build it from "
            "source, see py/torch-tensorrt-executorch-runtime/README.md in the Torch-TensorRT "
            "repository."
        )
    cuda = version.partition("+")[2] or executorch_install_channel()
    if cuda is None:
        return executorch_install_command()
    return (
        f'pip install "{_executorch_companion_distribution()}=={version}" '
        + _executorch_index_options(cuda)
    )


def check_cross_compile_trt_win_lib() -> bool:
    # cross compile feature is only available on linux
    # build engine on linux and run on windows
    if sys.platform.startswith("linux"):
        import re

        import dllist

        loaded_libs = dllist.dllist()
        target_lib = ".*libnvinfer_builder_resource_win.so.*"
        return any(re.match(target_lib, lib) for lib in loaded_libs)
    return False


def is_tensorrt_rtx_version_supported(min_version: str) -> bool:
    """
    Check if the installed TensorRT-RTX version supports the specified minimum version.
    Args:
        min_version (str): Minimum required TensorRT-RTX version
    Returns:
        bool: True if TensorRT-RTX version is >= min_version, False otherwise
    """
    if trt._package_name != "tensorrt_rtx":
        return True

    from packaging.version import Version

    return bool(Version(trt.__version__) >= Version(min_version))


def is_tensorrt_version_supported(min_version: str) -> bool:
    """
    Check if the installed TensorRT version supports the specified minimum version.
    Args:
        min_version (str): Minimum required TensorRT version
    Returns:
        bool: True if TensorRT version is >= min_version, False otherwise
    Example:
        >>> if is_tensorrt_version_supported("10.8.0"):
        ...     # Use FP4 features
        ...     pass
    """
    try:
        if trt._package_name == "tensorrt_rtx":
            return True

        from packaging.version import Version

        module = sys.modules["tensorrt"]
        if module is not None and hasattr(module, "__version__"):
            return bool(Version(module.__version__) >= Version(min_version))
        # if cannot get from the modules, fall back to metadata
        from importlib import metadata

        return bool(Version(metadata.version("tensorrt")) >= Version(min_version))
    except (ImportError, ValueError):
        # If tensorrt is not installed or version cannot be determined
        return False


def is_tegra_platform() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() in [(8, 7), (7, 2)]:
        return True
    return False


def is_orin() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() in [(8, 7)]:
        return True
    return False


def is_thor() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() in [(11, 0)]:
        return True
    return False


def is_platform_supported_for_trtllm() -> bool:
    """
    Checks if the current platform supports TensorRT-LLM plugins for the NCCL backend.

    Returns:
        bool: True if supported, False otherwise.

    Unsupported:
        - Windows platforms
        - Jetson/Orin/Xavier (aarch64 architecture + 'tegra' in platform release)
        - Thor devices
        - PyTorch builds without CUDA support
        - CUDA 11 and older
        - Installed TensorRT version incompatible with the pinned TRT-LLM release
    """
    system = platform.system().lower()
    machine = platform.machine().lower()
    release = platform.release().lower()

    if "windows" in system:
        logger.info(
            "TensorRT-LLM plugins for NCCL backend are not supported on Windows."
        )
        return False

    if machine == "aarch64" and "tegra" in release or is_thor():
        logger.info(
            "TensorRT-LLM plugins for NCCL backend are not supported on Jetson/Orin/Xavier (Tegra) or Thor devices."
        )
        return False

    try:
        if torch.version.cuda is None:
            logger.error(
                "This pytorch build does not support CUDA, please reinstall pytorch with CUDA support"
            )
            return False

        cuda_major = int(torch.version.cuda.split(".", maxsplit=1)[0])
        if cuda_major < 12:
            logger.error(
                "CUDA 11 and older versions are obsolete for TRT-LLM plugins. "
                "Please install PyTorch with CUDA 12 or newer support."
            )
            return False

        installed_trt_major_minor = ".".join(trt.__version__.split(".")[:2])
        if installed_trt_major_minor != _TENSORRT_LLM_REQUIRED_TENSORRT_MAJOR_MINOR_:
            logger.info(
                f"TensorRT-LLM {_TENSORRT_LLM_VERSION_} requires TensorRT "
                f"{_TENSORRT_LLM_REQUIRED_TENSORRT_MAJOR_MINOR_}.x, but TensorRT "
                f"{trt.__version__} is installed. Skipping TensorRT-LLM plugin support."
            )
            return False

        return True

    except Exception as e:
        logger.info(f"Failed to detect CUDA version: {e}")
        return False


def _cache_root() -> Path:
    try:
        username = getpass.getuser()
    except (KeyError, OSError):
        # A container can run under a uid that has no passwd entry. Python
        # 3.13 and newer raise OSError here instead of KeyError.
        username = str(os.getuid())
    return Path(tempfile.gettempdir()) / f"torch_tensorrt_{username}"


def _extracted_dir_trtllm(platform_system: str, platform_machine: str) -> Path:
    return (
        _cache_root()
        / "trtllm"
        / f"{_TENSORRT_LLM_VERSION_}_{platform_system}_{platform_machine}"
    )


def download_and_get_plugin_lib_path() -> Optional[str]:
    """
    Returns the path to the TensorRT‑LLM shared library, downloading and extracting if necessary.

    Returns:
        Optional[str]: Path to shared library or None if operation fails.
    """
    platform_system = platform.system().lower()
    platform_machine = platform.machine().lower()
    wheel_filename = (
        f"tensorrt_llm-{_TENSORRT_LLM_VERSION_}-{_WHL_CPYTHON_VERSION}-"
        f"{_WHL_CPYTHON_VERSION}-{platform_system}_{platform_machine}.whl"
    )
    wheel_path = _cache_root() / wheel_filename
    extract_dir = _extracted_dir_trtllm(platform_system, platform_machine)
    # else will never be met though
    lib_filename = (
        "libnvinfer_plugin_tensorrt_llm.so"
        if "linux" in platform_system
        else "libnvinfer_plugin_tensorrt_llm.dll"
    )
    # eg: /tmp/torch_tensorrt_<username>/trtllm/<version>_linux_x86_64/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so
    plugin_lib_path = extract_dir / "tensorrt_llm" / "libs" / lib_filename

    if plugin_lib_path.exists():
        return str(plugin_lib_path)

    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    if not wheel_path.exists():
        base_url = "https://pypi.nvidia.com/tensorrt-llm/"
        download_url = base_url + wheel_filename
        try:
            logger.debug(f"Downloading {download_url} ...")
            urllib.request.urlretrieve(download_url, wheel_path)
            logger.debug("Download succeeded and TRT-LLM wheel is now present")
        except urllib.error.HTTPError as e:
            logger.error(
                f"HTTP error {e.code} when trying to download {download_url}: {e.reason}"
            )
        except urllib.error.URLError as e:
            logger.error(
                f"URL error when trying to download {download_url}: {e.reason}"
            )
        except OSError as e:
            logger.error(f"Local file write error: {e}")

    try:
        import zipfile
    except ImportError as e:
        raise ImportError(
            "zipfile module is required but not found. Please install zipfile"
        )
    try:
        with zipfile.ZipFile(wheel_path) as zip_ref:
            zip_ref.extractall(extract_dir)
            logger.debug(f"Extracted wheel to {extract_dir}")
    except FileNotFoundError as e:
        # This should capture the errors in the download failure above
        logger.error(f"Wheel file not found at {wheel_path}: {e}")
        raise RuntimeError(
            f"Failed to find downloaded wheel file at {wheel_path}"
        ) from e
    except zipfile.BadZipFile as e:
        logger.error(f"Invalid or corrupted wheel file: {e}")
        raise RuntimeError(
            "Downloaded wheel file is corrupted or not a valid zip archive"
        ) from e
    except Exception as e:
        logger.error(f"Unexpected error while extracting wheel: {e}")
        raise RuntimeError(
            "Unexpected error during extraction of TensorRT-LLM wheel"
        ) from e

    try:
        wheel_path.unlink(missing_ok=True)
        logger.debug(f"Deleted wheel file: {wheel_path}")
    except Exception as e:
        logger.info(f"Could not delete wheel file {wheel_path}: {e}")
    if not plugin_lib_path.exists():
        logger.error(
            f"Plugin library not found at expected location: {plugin_lib_path}"
        )
        return None

    return str(plugin_lib_path)


def load_and_initialize_trtllm_plugin(plugin_lib_path: str) -> bool:
    """
    Loads and initializes the TensorRT-LLM plugin from the given shared library path.

    Args:
        plugin_lib_path (str): Path to the shared TensorRT-LLM plugin library.

    Returns:
        bool: True if successful, False otherwise.
    """
    try:
        handle = ctypes.CDLL(plugin_lib_path)
        logger.info(f"Successfully loaded plugin library: {plugin_lib_path}")
    except OSError as e_os_error:
        if "libmpi" in str(e_os_error):
            logger.warning(
                f"Failed to load libnvinfer_plugin_tensorrt_llm.so from {plugin_lib_path}, got error {e_os_error} (hint: libmpi.so is a necessary dependency; ensure that OpenMPI or MPICH is installed on your system)",
                exc_info=e_os_error,
            )
        else:
            logger.warning(
                f"Failed to load libnvinfer_plugin_tensorrt_llm.so from {plugin_lib_path}. "
                f"Ensure the path is correct and the library is compatible.",
                exc_info=e_os_error,
            )
        return False

    try:
        handle.initTrtLlmPlugins.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        handle.initTrtLlmPlugins.restype = ctypes.c_bool
    except AttributeError as e_plugin_unavailable:
        logger.warning(
            "Unable to initialize the TensorRT-LLM plugin library",
            exc_info=e_plugin_unavailable,
        )
        return False

    try:
        if handle.initTrtLlmPlugins(None, b"tensorrt_llm"):
            logger.info("TensorRT-LLM plugin successfully initialized")
            return True
        else:
            logger.warning("TensorRT-LLM plugin library failed in initialization")
            return False
    except Exception as e_initialization_error:
        logger.warning(
            "Exception occurred during TensorRT-LLM plugin library initialization",
            exc_info=e_initialization_error,
        )
        return False
    return False


def check_native_trt_collectives(
    torchtrt_lib_path: Optional[str] = None,
    torchtrt_runtime_lib_path: Optional[str] = None,
) -> bool:
    """
    Check if native TRT collectives are available (TRT 10.16+ with NCCL).

    This function loads the torch_tensorrt runtime library to register torch ops,
    then calls NATIVE_TRT_COLLECTIVES_AVAIL() to check if the runtime was compiled
    with NCCL support and TensorRT 10.16+.

    Args:
        torchtrt_lib_path: Path to libtorchtrt.so (full library)
        torchtrt_runtime_lib_path: Path to libtorchtrt_runtime.so (runtime-only library)

    Returns:
        bool: True if native TRT collectives are available, False otherwise.
    """
    try:
        # Load the runtime library to register torch ops
        # Prefer full library if available, otherwise runtime-only
        if torchtrt_lib_path and os.path.isfile(torchtrt_lib_path):
            torch.ops.load_library(torchtrt_lib_path)
        elif torchtrt_runtime_lib_path and os.path.isfile(torchtrt_runtime_lib_path):
            torch.ops.load_library(torchtrt_runtime_lib_path)
        else:
            return False

        return bool(torch.ops.tensorrt.NATIVE_TRT_COLLECTIVES_AVAIL())
    except Exception:
        return False


def load_tensorrt_llm_for_nccl() -> bool:
    """
    Attempts to load the TensorRT-LLM plugin and initialize it.

    TRTLLM_PLUGINS_PATH can specify a user-provided plugin. Alternatively,
    USE_TRTLLM_PLUGINS can be set to one of (1, true, yes, on) to download
    the compatible TensorRT-LLM distribution and load its plugin.

    Returns:
        bool: True if the plugin was successfully loaded and initialized, False otherwise.
    """
    if not is_platform_supported_for_trtllm():
        return False
    plugin_lib_path = os.environ.get("TRTLLM_PLUGINS_PATH")

    if plugin_lib_path:
        return load_and_initialize_trtllm_plugin(plugin_lib_path)
    else:
        # this option can be used by user if TRTLLM_PLUGINS_PATH is not set by user
        use_trtllm_plugin = os.environ.get("USE_TRTLLM_PLUGINS", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if not use_trtllm_plugin:
            logger.info(
                "Neither TRTLLM_PLUGINS_PATH nor USE_TRTLLM_PLUGINS is set. "
                "Please set one of them to use TensorRT-LLM libraries in Torch-TensorRT."
            )
            return False

        plugin_lib_path = download_and_get_plugin_lib_path()
        if plugin_lib_path is None:
            return False
        return load_and_initialize_trtllm_plugin(plugin_lib_path)
    return False


# --- TensorRT-RTX architecture targeting -------------------------------------

TURING_COMPUTE_CAPABILITY = (7, 5)


def get_target_compute_capabilities(
    settings: Optional[Any] = None,
) -> Tuple[Tuple[int, int], ...]:
    """Compute capabilities this compilation targets: the declared targets, or the
    current device when none were declared.

    Capability validators key off this rather than the build host, so a module compiled
    on Ampere and shipped to Turing does not retain ops Turing cannot execute.
    """
    if settings and (targets := getattr(settings, "target_compute_capabilities", None)):
        return tuple((int(major), int(minor)) for major, minor in targets)
    return (torch.cuda.get_device_capability(),)


def trt_rtx_targets_turing(settings: Optional[Any] = None) -> bool:
    """True when TensorRT-RTX is in use and SM 7.5 is among the build targets.

    A single compiled artifact carries a single partitioning, so an op unsupported on
    *any* targeted architecture must fall back to PyTorch for all of them.
    """
    from torch_tensorrt._features import ENABLED_FEATURES

    if not ENABLED_FEATURES.tensorrt_rtx:
        return False
    return TURING_COMPUTE_CAPABILITY in get_target_compute_capabilities(settings)
