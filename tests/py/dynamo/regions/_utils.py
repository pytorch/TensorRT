# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared region capture, compilation, serialization, and subprocess helpers."""

import os
import signal
import subprocess
import sys

import torch
import torch_tensorrt
from torch_tensorrt.dynamo.lowering._buffer_lifting import erase_export_guards
from torch_tensorrt.dynamo.region_compilation import (
    check_decomposed_regions,
    materialize_regions,
    normalize_region_scopes,
)


def capture_regions(model, *inputs):
    program = torch.export.export(model.eval(), inputs, strict=True)
    program = normalize_region_scopes(program)
    captured = program.graph_module
    program = program.run_decompositions()
    check_decomposed_regions(captured, program.graph_module)
    graph = materialize_regions(program.module(), captured)
    erase_export_guards(graph)
    graph.graph.lint()
    graph.recompile()
    return graph


def compile_regions(model, inputs, **overrides):
    options = dict(
        ir="dynamo", strict=True, offload_module_to_cpu=False, min_block_size=1
    )
    options.update(overrides)
    return torch_tensorrt.compile(model, inputs=list(inputs), **options)


def run_python(*args, timeout=120, cwd=None):
    """Run Python in a new process and return what it prints.

    faulthandler makes a process that crashes, or that has to be stopped, say
    where it was.
    """
    process = subprocess.Popen(
        [sys.executable, "-X", "faulthandler", *map(str, args)],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            # faulthandler prints the stack of every thread on this signal.
            process.send_signal(signal.SIGABRT)
        else:
            process.kill()
        try:
            stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
        raise AssertionError(
            f"No result after {timeout} seconds\n{stdout}{stderr}"
        ) from None
    assert process.returncode == 0, stdout + stderr
    return stdout
