# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys
import textwrap

import pytest
from torch_tensorrt._features import ENABLED_FEATURES


@pytest.mark.unit
@pytest.mark.skipif(
    not ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Requires the C++ runtime",
)
@pytest.mark.parametrize("temp_path_kind", ["missing", "file", "directory"])
def test_global_profiling_import_with_temp_directory(tmp_path, temp_path_kind):
    """An invalid profiling default must not abort library initialization."""
    temp_path = tmp_path / "temp"
    if temp_path_kind == "file":
        temp_path.write_text("not a directory")
    elif temp_path_kind == "directory":
        temp_path.mkdir()

    profile_path = tmp_path / "profiles"
    profile_path.mkdir()
    expected_default = str(temp_path) if temp_path_kind == "directory" else "."
    env = os.environ.copy()
    # Cover POSIX variables and Windows, including GetTempPath2 under SYSTEM.
    for name in ("TMPDIR", "TMP", "TEMP", "TEMPDIR", "SystemTemp"):
        env[name] = str(temp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import sys
                from pathlib import Path

                import torch
                import torch_tensorrt

                assert torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime
                assert not torch.ops.tensorrt.get_profile_execution()
                assert torch.ops.tensorrt.get_profile_format() == "perfetto"
                assert Path(torch.ops.tensorrt.get_profile_path_prefix()) == Path(sys.argv[1])

                # Change the profiling output directory after import.
                torch.ops.tensorrt.set_profile_path_prefix(sys.argv[2])
                assert torch.ops.tensorrt.get_profile_path_prefix() == sys.argv[2]
                """),
            expected_default,
            str(profile_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"Import with {temp_path_kind} temporary directory failed (exit {result.returncode}):\n"
        f"{result.stdout}\n{result.stderr}"
    )
