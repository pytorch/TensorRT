# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import os

import torch


def quantization_available(package: str) -> bool:
    """Check optional test dependencies without importing their Torch extensions."""
    setting = (
        "INSTALL_MODELOPT_QUANTIZATION"
        if package == "modelopt"
        else "INSTALL_TORCHAO_QUANTIZATION"
    )
    if os.environ.get(setting) == "0" or importlib.util.find_spec(package) is None:
        return False
    # ModelOpt decorates a function with torch.jit.script on import, which PyTorch builds
    # without TorchScript lack.
    return package != "modelopt" or hasattr(torch.jit, "script")
