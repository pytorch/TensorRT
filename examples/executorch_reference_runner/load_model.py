# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import importlib
import importlib.util
from pathlib import Path

import torch
from executorch.runtime import Runtime


def register_delegate(backend):
    companions = {
        "tensorrt": "torch_tensorrt_executorch_runtime",
        "rtx": "torch_tensorrt_executorch_rtx_runtime",
    }
    if backend == "auto":
        installed = [
            name
            for name, package in companions.items()
            if importlib.util.find_spec(package) is not None
        ]
        if not installed:
            raise RuntimeError(
                "Install torch-tensorrt-executorch-runtime or "
                "torch-tensorrt-executorch-rtx-runtime to match the exported model."
            )
        if len(installed) != 1:
            raise RuntimeError(
                "Both TensorRT companions are installed. Select the exported model's "
                "engine family with --backend=tensorrt or --backend=rtx."
            )
        backend = installed[0]
    # Importing the selected companion registers its native delegate. Let any
    # dependency or ABI error propagate instead of falling back to another family.
    importlib.import_module(companions[backend])


parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_path",
    type=Path,
    required=True,
    help="Path to the ExecuTorch .pte model",
)
parser.add_argument("--num_runs", type=int, default=1)
parser.add_argument(
    "--backend",
    choices=("auto", "tensorrt", "rtx"),
    default="auto",
    help="Delegate family; auto selects the only installed TensorRT companion",
)
args = parser.parse_args()
if args.num_runs < 1:
    raise ValueError("--num_runs must be at least 1")

register_delegate(args.backend)

model_path = args.model_path
x = torch.ones((2, 3, 4, 4), dtype=torch.float32)

# The Runtime API backs device-tagged arenas with device memory.
program = Runtime.get().load_program(model_path)
if "forward" not in program.method_names:
    raise RuntimeError(f"{model_path} has no 'forward' method")
forward = program.load_method("forward")
for _ in range(args.num_runs):
    outputs = forward.execute((x,))
y = outputs[0]

expected = x + 1
torch.testing.assert_close(y.cpu(), expected)

print("methods:", sorted(program.method_names))
print("output shape:", tuple(y.shape))
print("output device:", y.device)
print("PASS: ExecuTorch TensorRT delegate output matches x + 1")
