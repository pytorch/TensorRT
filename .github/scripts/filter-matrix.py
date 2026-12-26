#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any, Dict, List

# TensorRT does not yet support free-threaded Python 3.13+ or Python 3.15.
disabled_python_versions: List[str] = ["3.13t", "3.14t", "3.15", "3.15t"]
disabled_cuda_versions: List[str] = []

# TODO: remove jetpack in future, we use sbsa build instead
# jetpack 6.2 only officially supports python 3.10 and cu126
jetpack_python_versions: List[str] = ["3.10"]
jetpack_cuda_versions: List[str] = ["cu126"]
# CUDA 13 wheels are supported on x86_64 and Arm, including Windows Arm/AArch64.
x86_cuda_versions: List[str] = ["cu132", "cu134", "cu135"]
arm_cuda_versions: List[str] = ["cu132", "cu134", "cu135"]

# For PRs we build/test a single representative config to keep cycle time short.
# Full matrix runs on main / nightly / release branches.
PR_PYTHON_VERSION: str = "3.12"
PR_CUDA_VERSION: str = "cu134"

# The CUDA major the delegate links, read here by the ExecuTorch pin updater. Which rows get the
# delegate is in EXECUTORCH_CUDA_VERSIONS (packaging/executorch_runtime_version.py).
EXECUTORCH_CUDA_MAJOR: str = "13"

jetpack_container_image: str = "nvcr.io/nvidia/l4t-jetpack:r36.4.0"
sbsa_container_image: str = "quay.io/pypa/manylinux_2_39_aarch64"


def pick_pr_representative(includes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a single-item list for PR builds to keep cycle time short.

    Prefers PR_PYTHON_VERSION + PR_CUDA_VERSION, then any row with the
    preferred CUDA version. Falls back to the first available item so the
    matrix is never empty.
    """
    preferred = [
        item
        for item in includes
        if item.get("python_version") == PR_PYTHON_VERSION
        and item.get("desired_cuda") == PR_CUDA_VERSION
    ]
    if preferred:
        return preferred[:1]

    preferred_cuda = [
        item for item in includes if item.get("desired_cuda") == PR_CUDA_VERSION
    ]
    return preferred_cuda[:1] or includes[:1]


def validate_matrix(matrix_dict: Dict[str, Any]) -> None:
    """Validate the structure of the input matrix."""
    if not isinstance(matrix_dict, dict):
        raise ValueError("Matrix must be a dictionary")
    if "include" not in matrix_dict:
        raise ValueError("Matrix must contain 'include' key")
    if not isinstance(matrix_dict["include"], list):
        raise ValueError("Matrix 'include' must be a list")


def filter_matrix_item(
    item: Dict[str, Any],
    is_jetpack: bool,
    limit_pr_builds: bool,
    use_rtx: bool,
) -> bool:
    """Filter a single matrix item based on the build type and requirements."""
    if item["python_version"] in disabled_python_versions:
        # Skipping disabled Python version
        return False
    if item["desired_cuda"] in disabled_cuda_versions:
        # Skipping disabled CUDA version
        return False
    if is_jetpack:
        # pr build,matrix passed from test-infra is cu126,cu128 and cu130, python 3.10, filter to cu126, python 3.10
        # nightly/main build, matrix passed from test-infra is cu126, cu128 and cu130, all python versions, filter to cu126, python 3.10
        if (
            item["python_version"] in jetpack_python_versions
            and item["desired_cuda"] in jetpack_cuda_versions
        ):
            item["container_image"] = jetpack_container_image
            return True
        return False
    else:
        cuda_versions = (
            arm_cuda_versions
            if item["gpu_arch_type"] in {"cuda-aarch64", "cuda-arm64"}
            else x86_cuda_versions
        )
        if use_rtx:
            if item["desired_cuda"] not in cuda_versions:
                return False
        elif item["desired_cuda"] not in cuda_versions:
            return False
        if item["gpu_arch_type"] == "cuda-aarch64":
            # pytorch image:pytorch/manylinuxaarch64-builder:cuda12.8 comes with glibc2.28
            # however, TensorRT requires glibc2.31 on aarch64 platform
            # TODO: in future, if pytorch supports aarch64 with glibc2.31, we should switch to use the pytorch image
            item["container_image"] = sbsa_container_image
            return True
        return True


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matrix",
        help="matrix blob",
        type=str,
        default="",
    )

    parser.add_argument(
        "--jetpack",
        help="is jetpack",
        type=str,
        choices=["true", "false"],
        default="false",
    )

    parser.add_argument(
        "--limit-pr-builds",
        help="If it is a PR build",
        type=str,
        choices=["true", "false"],
        default=os.getenv("LIMIT_PR_BUILDS", "false"),
    )

    parser.add_argument(
        "--use-rtx",
        help="use rtx",
        type=str,
        choices=["true", "false"],
        default="false",
    )

    parser.add_argument(
        "--executorch-runtime",
        action="store_true",
        help="keep only the CUDA rows the pinned ExecuTorch has builds for",
    )

    options = parser.parse_args(args)
    if options.matrix == "":
        raise ValueError("--matrix needs to be provided")

    try:
        matrix_dict = json.loads(options.matrix)
        validate_matrix(matrix_dict)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in matrix: {e}")
    except ValueError as e:
        raise ValueError(f"Invalid matrix structure: {e}")

    includes = matrix_dict["include"]
    filtered_includes = []
    # The companion naming script owns the rows the pinned ExecuTorch has builds for.
    executorch_cuda_versions = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "packaging/executorch_runtime_version.py"
        )
    )["EXECUTORCH_CUDA_VERSIONS"]

    for item in includes:
        if (
            options.executorch_runtime
            and item["desired_cuda"] not in executorch_cuda_versions
        ):
            continue
        if filter_matrix_item(
            item,
            options.jetpack == "true",
            options.limit_pr_builds == "true",
            options.use_rtx == "true",
        ):
            filtered_includes.append(item)

    if options.limit_pr_builds == "true" and options.jetpack != "true":
        filtered_includes = pick_pr_representative(filtered_includes)

    filtered_matrix_dict = {"include": filtered_includes}
    print(json.dumps(filtered_matrix_dict))


if __name__ == "__main__":
    main(sys.argv[1:])
