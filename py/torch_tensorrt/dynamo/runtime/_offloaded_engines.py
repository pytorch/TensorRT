# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""TensorRT engines kept in files instead of memory until the save.

Inside ``offload_engines_to_disk()``, ``convert_module`` writes each engine to a file in a per-user temporary
directory as soon as it is built, and gives its ``TorchTensorRTModule`` the file memory-mapped as the plan. The
engines built so far are then held neither on the GPU nor in host memory while the next ones build.
``compile_module`` leaves them in their files: an ExecuTorch save streams each file into the program, and
``compile_and_save`` loads them before any other save. The files are deleted when the block ends.
"""

import contextlib
import getpass
import logging
import os
import shutil
import stat
import tempfile
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import torch

logger = logging.getLogger(__name__)


def _offload_dir() -> Path:
    """Where offloaded engine files are written: scratch space under the temporary directory (``TMPDIR``).

    Not ``TORCHTRT_HOME``: the files are deleted when the block ends, and not the engine cache's directory,
    whose eviction removes the entries it finds there.
    """
    try:
        username = getpass.getuser()
    except (KeyError, OSError):
        # A container can run under a uid that has no passwd entry. Python
        # 3.13 and newer raise OSError here instead of KeyError.
        username = str(os.getuid())
    return (
        Path(tempfile.gettempdir()) / f"torch_tensorrt_{username}" / "offloaded_engines"
    )


# The engine files of the enclosing offload_engines_to_disk() block, each with its mapping once it is written.
# Holding the mapping keeps its address from naming another tensor until the block ends.
_offloaded_engine_files: ContextVar[Optional[Dict[str, Optional[torch.Tensor]]]] = (
    ContextVar("offloaded_engine_files", default=None)
)
_defer_engine_setup: ContextVar[bool] = ContextVar("defer_engine_setup", default=False)


def _writable_by_others(info: os.stat_result) -> bool:
    """Whether users other than its owner and root can rename what is in a folder with these stats."""
    if info.st_mode & stat.S_ISVTX:
        return False
    # With an ACL the group bits are its mask, so a group-writable folder can be writable by any user.
    return bool(info.st_mode & (stat.S_IWGRP | stat.S_IWOTH))


def prepare_engine_offload_dir(folder: Union[str, os.PathLike[str]]) -> Path:
    """Make ``engine_offload_dir`` if missing, owner only, check that only this user and root can change what is in
    it, and return it resolved."""
    resolved = Path(folder).expanduser().resolve()
    try:
        # Only the last level, so a mistyped parent fails instead of being created.
        resolved.mkdir(mode=0o700, exist_ok=True)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            e.errno,
            f"engine_offload_dir {resolved} is in {resolved.parent}, which does not exist. Only the folder itself is "
            "made, so set engine_offload_dir to a folder whose parent exists.",
        ) from e
    except OSError as e:
        raise OSError(
            e.errno,
            f"Could not make engine_offload_dir {resolved} ({e.strerror}); set engine_offload_dir to a writable folder.",
        ) from e
    if not os.access(resolved, os.W_OK | os.X_OK):
        raise PermissionError(
            errno.EACCES,
            f"engine_offload_dir {resolved} is not writable; set engine_offload_dir to a writable folder.",
        )
    # Another user who can rename what is in the folder, or in a folder above it, can put their own directory in
    # place of the private one. lstat, since a symlink here was made after resolve() and can be pointed elsewhere.
    for path in (resolved, *resolved.parents):
        info = path.lstat()
        if info.st_uid not in (0, os.geteuid()) or _writable_by_others(info):
            raise PermissionError(
                errno.EPERM,
                f"engine_offload_dir {resolved} can be changed by other users, who could replace the engine files, "
                f"since {path} belongs to another user or others can write to it. Set engine_offload_dir to a folder "
                "that, like every folder above it, belongs to you or root and only its owner can write to "
                "(chmod g-w,o-w), unless it has the sticky bit, as /tmp does.",
            )
    return resolved


@contextlib.contextmanager
def _keep_engines_in_files(
    defer_engine_setup: bool, folder: Optional[Union[str, os.PathLike[str]]]
) -> Iterator[None]:
    if _engine_files.get() is not None:
        # The inner block would hide the outer block's files, which would then be copied in memory.
        raise RuntimeError(
            "TensorRT engines are already kept in files by an enclosing block; open one block at a time."
        )
    resolved = prepare_engine_offload_dir(folder) if folder else None
    setting = "engine_offload_dir" if resolved else "engine_offload_dir (or TMPDIR)"
    try:
        directory = tempfile.mkdtemp(prefix="torch_tensorrt_engines_", dir=resolved)
    except OSError as e:
        raise OSError(
            e.errno,
            f"Could not make a directory for TensorRT engine files in {resolved or tempfile.gettempdir()} "
            f"({e.strerror}); set {setting} to a writable folder.",
        ) from e
    block = _EngineFiles(directory, setting)
    files_token = _engine_files.set(block)
    defer_token = _defer_engine_setup.set(defer_engine_setup)
    try:
        yield
    finally:
        _defer_engine_setup.reset(defer_token)
        _engine_files.reset(files_token)
        block.files.clear()
        try:
            shutil.rmtree(block.directory)
        except OSError as e:
            logger.warning(
                f"Could not remove {block.directory}, which holds TensorRT engine files: {e}"
            )


def offload_engines_to_disk(
    folder: Optional[Union[str, os.PathLike[str]]] = None,
) -> ContextManager[None]:
    """Keep the engines of the compilations inside the block in files in ``folder`` (default ``TMPDIR``), not set up,
    until it ends, then delete them."""
    return _keep_engines_in_files(defer_engine_setup=True, folder=folder)


def offload_engines_for_save(
    folder: Union[str, os.PathLike[str]],
) -> ContextManager[None]:
    """Let an ExecuTorch save inside the block write the engines it lowers to files in ``folder``, deleted when the
    block ends."""
    return _keep_engines_in_files(defer_engine_setup=False, folder=folder)


def defer_engine_setup_to_load() -> bool:
    """Whether engines built now stay in their files, not set up, until they are loaded. True inside
    ``offload_engines_to_disk()``."""
    return _defer_engine_setup.get()


def offload_engine(serialized_engine: bytes, name: str) -> torch.Tensor:
    """Write an engine to a file in the cache directory and return the file memory-mapped as a uint8 tensor."""
    files = _offloaded_engine_files.get()
    assert (
        files is not None
    ), "engines are offloaded only inside offload_engines_to_disk()"
    directory = _offload_dir()
    directory.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(
        suffix=".engine", prefix=f"{name or 'engine'}_", dir=directory
    )
    files[path] = None  # before the write, so a partly written file is deleted too
    try:
        fd, path = tempfile.mkstemp(
            suffix=".engine", prefix=f"{name or 'engine'}_", dir=block.directory
        )
        with os.fdopen(fd, "wb") as f:
            f.write(serialized_engine)
    except OSError as e:
        raise OSError(
            e.errno,
            f"Could not write the engine of {name} to {block.directory} ({e.strerror}). Every engine stays in a file until "
            f"the program is saved; set {block.setting} to a disk with room for all of them.",
        ) from e
    plan = torch.from_file(
        path, shared=False, size=os.path.getsize(path), dtype=torch.uint8
    )
    block.files[path] = plan
    logger.debug(f"Offloaded the engine of {name} to {path}")
    return plan


def get_offloaded_engine_path(tensor: Any) -> Optional[str]:
    """The path of the offloaded engine file ``tensor`` maps, or None if it maps none."""
    block = _engine_files.get()
    files = block.files if block is not None else {}
    if not files or not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
        return None
    return next(
        (
            path
            for path, plan in files.items()
            if plan.data_ptr() == tensor.data_ptr() and plan.numel() == tensor.numel()
        ),
        None,
    )
