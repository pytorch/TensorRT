# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

from ..testing_utilities import builder_config_for_current_gpu

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not ENABLED_FEATURES.torch_tensorrt_runtime, reason="Requires the C++ runtime"
    ),
]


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


@pytest.fixture
def profiling_setup(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device")
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = (
        0
        if ENABLED_FEATURES.tensorrt_rtx
        else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    network = builder.create_network(flags)
    tensor = network.add_input("input", trt.float32, (8, 16))
    output = network.add_activation(tensor, trt.ActivationType.RELU).get_output(0)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(
        network, builder_config_for_current_gpu(builder)
    )
    assert plan is not None
    modules = [
        TorchTensorRTModule(
            bytes(plan), ["input"], ["output"], name=f"profiling_engine_{i}"
        )
        for i in range(2)
    ]
    engines = [module.engine for module in modules]
    input_tensor = torch.randn(8, 16, device="cuda")
    global_dir = tmp_path / "global"
    local_dirs = [tmp_path / f"engine{i}" for i in range(2)]
    for directory in [global_dir, *local_dirs]:
        directory.mkdir()

    original_enabled = torch.ops.tensorrt.get_profile_execution()
    original_format = torch.ops.tensorrt.get_profile_format()
    original_path = torch.ops.tensorrt.get_profile_path_prefix()
    original_cudagraphs = torch.ops.tensorrt.get_cudagraphs_mode()
    try:
        torch.ops.tensorrt.set_cudagraphs_mode(0)
        torch.ops.tensorrt.set_profile_path_prefix(str(global_dir))
        torch.ops.tensorrt.set_profile_format("perfetto")
        torch.ops.tensorrt.set_profile_execution(False)
        yield modules, input_tensor, global_dir, local_dirs
    finally:
        for engine in engines:
            engine.disable_profiling()
        torch.ops.tensorrt.set_profile_execution(original_enabled)
        torch.ops.tensorrt.set_profile_format(original_format)
        torch.ops.tensorrt.set_profile_path_prefix(original_path)
        torch.ops.tensorrt.set_cudagraphs_mode(original_cudagraphs)


def _read_layer_trace(directory):
    traces = list(directory.glob("*_engine_execution_profile.trace"))
    assert len(traces) == 1
    events = json.loads(traces[0].read_text())
    assert events
    return events


def test_local_path_syncs_pending_global_settings(profiling_setup):
    modules, input_tensor, global_dir, local_dirs = profiling_setup
    engines = [module.engine for module in modules]
    expected_output = torch.relu(input_tensor)
    for engine, local_dir in zip(engines, local_dirs):
        engine.profile_path_prefix = str(local_dir)

    torch.ops.tensorrt.set_profile_execution(True)
    # No warm-up execution: assigning this engine's path must synchronize first.
    engines[0].profile_path_prefix = str(local_dirs[0])
    for _ in range(2):
        torch.testing.assert_close(modules[0](input_tensor), expected_output)
        assert engines[0].profile_path_prefix == str(local_dirs[0])
    assert all(event["ph"] == "X" for event in _read_layer_trace(local_dirs[0]))
    assert not list(global_dir.iterdir())

    # The other engine still applies the pending global update on execution.
    assert engines[1].profile_path_prefix == str(local_dirs[1])
    torch.testing.assert_close(modules[1](input_tensor), expected_output)
    assert engines[1].profile_path_prefix == str(global_dir)
    _read_layer_trace(global_dir)

    # A later global update still takes precedence over previous local settings.
    torch.ops.tensorrt.set_profile_format("trex")
    for module, engine in zip(modules, engines):
        torch.testing.assert_close(module(input_tensor), expected_output)
        assert engine.profile_path_prefix == str(global_dir)
    assert len(list(global_dir.glob("*_engine_execution_profile.trace"))) == 2


@pytest.mark.parametrize("local_enabled", [False, True])
def test_local_profiling_toggle_syncs_pending_global_settings(
    profiling_setup, local_enabled
):
    modules, input_tensor, global_dir, _ = profiling_setup
    module = modules[0]
    torch.ops.tensorrt.set_profile_execution(not local_enabled)
    if local_enabled:
        module.engine.enable_profiling()
    else:
        module.engine.disable_profiling()

    torch.testing.assert_close(module(input_tensor), torch.relu(input_tensor))
    assert (
        bool(list(global_dir.glob("*_engine_execution_profile.trace"))) == local_enabled
    )


@pytest.mark.parametrize("global_enabled", [False, True])
def test_local_format_syncs_pending_global_settings(profiling_setup, global_enabled):
    modules, input_tensor, global_dir, _ = profiling_setup
    module = modules[0]
    torch.ops.tensorrt.set_profile_execution(global_enabled)
    module.engine.set_profile_format("trex")
    if not global_enabled:
        # A format can be selected while disabled and used on local enablement.
        torch.testing.assert_close(module(input_tensor), torch.relu(input_tensor))
        assert not list(global_dir.iterdir())
        module.engine.enable_profiling()
    torch.testing.assert_close(module(input_tensor), torch.relu(input_tensor))
    assert all("averageMs" in event for event in _read_layer_trace(global_dir))


@pytest.mark.parametrize("recreate_context", [False, True])
def test_module_profiling_settings_before_first_execution(
    profiling_setup, recreate_context
):
    modules, input_tensor, global_dir, local_dirs = profiling_setup
    module = modules[0]
    module.enable_profiling(str(local_dirs[0]), profile_format="trex")
    if recreate_context:
        # Early profiling configuration must survive a later context rebuild.
        module.use_dynamically_allocated_resources(True)
    torch.testing.assert_close(module(input_tensor), torch.relu(input_tensor))
    assert module.engine.profile_path_prefix == str(local_dirs[0])
    assert all("averageMs" in event for event in _read_layer_trace(local_dirs[0]))
    assert not list(global_dir.iterdir())
