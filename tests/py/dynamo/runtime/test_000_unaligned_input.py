# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import logging
import os
import subprocess
import sys
from unittest import mock

import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase
from torch_tensorrt._features import ENABLED_FEATURES
from torch_tensorrt.dynamo.runtime._TRTEngine import TRTEngine

RUNTIMES = ["cpp", "python"] if ENABLED_FEATURES.torch_tensorrt_runtime else ["python"]


def _compile(runtime, model, *inputs, **kw):
    torch_tensorrt.runtime.set_cudagraphs_mode(False)  # Another test can leave it on.
    compiled = torch_tensorrt.compile(model, "dynamo", inputs, min_block_size=1, **kw)
    (module,) = (m for m in compiled.modules() if hasattr(m, "_pack_engine_info"))
    if runtime == "cpp":
        return module.engine, compiled
    # A build with the C++ runtime picks the C++ engine, so make the Python engine here.
    engine = TRTEngine(module._pack_engine_info())
    return engine, lambda *inputs: engine.execute(list(inputs))


def _run_on_view(runtime):
    # Without caching, a copy that is freed too early gives wrong values or an illegal access.
    os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    x = torch.randn((1 << 20) + 1, device="cuda")[1:]
    engine, run = _compile(runtime, torch.nn.ReLU(), x)
    for use_allocator in (False, True, False):
        engine.use_output_allocator_outputs = use_allocator
        torch.testing.assert_close(run(x.mul_(-2)), x.relu())


def _repeat_a_failed_call(runtime):
    n = 1 << 22
    shape = {"min_shape": (1, n), "opt_shape": (2, n), "max_shape": (4, n)}
    engine, run = _compile(runtime, torch.nn.ReLU(), torch_tensorrt.Input(**shape))
    engine.set_output_tensors_as_unowned(True)
    engine.use_pre_allocated_outputs = True
    x = torch.rand(4 * n + 32, device="cuda")[32:].view(4, n)
    cases = ((x, "", 4), (x, "graphs", 4), (x, "allocator", 4), (x.clone(), "", 1))
    for x, mode, rows in cases:  # The last one fails at the output, not at the copy.
        torch_tensorrt.runtime.set_cudagraphs_mode(mode != "")
        run(x[:1])
        engine.use_output_allocator_outputs = mode == "allocator"
        torch_tensorrt.runtime.set_cudagraphs_mode(mode == "graphs")
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.0)
        holders = sys.getrefcount(x) + x._use_count()
        TestCase().assertRaises(torch.OutOfMemoryError, run, x)
        # The engine gives the input back, but not in the allocator mode.
        assert mode == "allocator" or sys.getrefcount(x) + x._use_count() <= holders
        torch.cuda.set_per_process_memory_fraction(1.0)
        engine.use_output_allocator_outputs = False
        torch_tensorrt.runtime.set_cudagraphs_mode(mode != "")
        for _ in range(2):  # Not into the output of another shape
            torch.testing.assert_close(run(x[:rows]), x[:rows])


def _reuse_a_lost_output(runtime):
    class Model(torch.nn.Module):
        def forward(self, x):
            for _ in range(8):  # Slower than filling a tensor
                x = torch.tanh(x @ x)
            return x

    x = torch.rand(4096, 4096, device="cuda")
    engine, run = _compile(runtime, Model(), x)
    run(x)  # The first call can wait for the GPU, which would hide a fault.
    engine.use_pre_allocated_outputs = True
    torch.cuda.empty_cache()
    room = torch.cuda.memory_reserved() + 1.5 * x.nbytes  # For 1 output, not for 2
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(room / total)
    torch.cuda._sleep(2_000_000_000)  # The engine starts after the call has failed.
    TestCase().assertRaises(torch.OutOfMemoryError, run, x)
    zeros = torch.zeros_like(x)  # Takes the memory of the lost output
    torch.cuda.synchronize()
    assert not zeros.any()


def _run_whole_graph():
    class Model(torch.nn.Module):
        def forward(self, x):
            return x[1:].relu()

    x = torch.randn((1 << 20) + 1, device="cuda")
    ops = {"torch.ops.aten.slice.Tensor"}  # PyTorch hands the view to the engine.
    _, compiled = _compile("cpp", Model(), x, torch_executed_ops=ops)
    with torch_tensorrt.runtime.enable_cudagraphs(compiled) as run:
        assert type(run).__name__ == "CudaGraphsTorchTensorRTModule"
        with mock.patch.object(compiled, "forward", side_effect=torch.OutOfMemoryError):
            TestCase().assertRaises(torch.OutOfMemoryError, run, x)
        for y in (x, -x):  # A new recording, then a replay with other values
            torch.testing.assert_close(run(y), y[1:].relu())


def _update_in_place(runtime):
    class Model(torch.nn.Module):
        def forward(self, key, update, value):
            key[:, :, 3:4] = update
            value[:, :, 3:4] = update
            return key.sum() + value.sum()

    key, value = torch.zeros(2, 576, device="cuda")[:, 32:544].view(2, 1, 4, 16, 8)
    update = torch.ones(1, 4, 1, 8, device="cuda")
    _, run = _compile(runtime, Model(), key, update, value)
    torch_tensorrt.logging.set_level(logging.ERROR)
    # A hidden warning does not count. The wrong type ends this call before the engine runs.
    with contextlib.suppress(Exception):
        run(key, update, value.double())
    torch_tensorrt.logging.set_level(logging.WARNING)
    torch.cuda.reset_accumulated_memory_stats()
    with contextlib.suppress(Exception):
        run(key, update, value)
    print("allocated:", torch.cuda.memory_stats()["allocation.all.allocated"])
    run(key, update, value)


def _run_in_child(function, *args, **kw):
    # A bad address can break every later CUDA call of the process.
    code = f"import runpy; runpy.run_path({__file__!r})['{function}'](*{args})"
    return subprocess.run([sys.executable, "-uc", code], text=True, timeout=600, **kw)


class TestUnalignedInput(TestCase):
    @parameterized.expand(RUNTIMES)
    def test_view_is_copied(self, runtime):
        _run_in_child("_run_on_view", runtime, check=True)

    @parameterized.expand(RUNTIMES)
    def test_failed_call_can_be_repeated(self, runtime):
        _run_in_child("_repeat_a_failed_call", runtime, check=True)

    @parameterized.expand(RUNTIMES)
    def test_engine_does_not_write_to_a_lost_output(self, runtime):
        _run_in_child("_reuse_a_lost_output", runtime, check=True)

    @parameterized.expand(RUNTIMES)
    def test_later_calls_do_not_change_an_output(self, runtime):
        shape = {"min_shape": (1, 8), "opt_shape": (2, 8), "max_shape": (4, 8)}
        engine, run = _compile(runtime, torch.nn.ReLU(), torch_tensorrt.Input(**shape))
        # Rows of the input, P = pre-allocated outputs, A = output allocator, R = recorded
        calls = "1P 4 4P 4P 4PA 4P 4P 1 4PR 4P 4PR 4P".split()
        if ENABLED_FEATURES.tensorrt_rtx and runtime == "python":
            calls = calls[:8]  # TensorRT-RTX cannot be recorded by the Python runtime.
        for unowned in (False, True):  # Inside a model, or its last engine
            engine.set_output_tensors_as_unowned(unowned)
            graph, kept = None, []
            for call in calls:
                engine.use_pre_allocated_outputs = "P" in call
                engine.use_output_allocator_outputs = "A" in call
                x = torch.rand(int(call[0]), 8, device="cuda")
                if "R" in call:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        run(x.sin() + x.cos())  # The engine can get their memory.
                else:
                    kept.append((run(x), x))
                if graph:
                    graph.replay()
            torch.cuda.synchronize()
            for output, x in kept:
                self.assertEqual(output, x)

    @parameterized.expand(RUNTIMES)
    def test_old_pre_allocated_output_is_freed_first(self, runtime):
        x = torch.ones(128, device="cuda")  # 512 bytes, the smallest block of memory
        engine, run = _compile(runtime, torch.nn.ReLU(), x)
        engine.set_output_tensors_as_unowned(True)
        # The last call cannot use the output that the first one made.
        for pre_allocate in (True, False, True):
            engine.use_pre_allocated_outputs = pre_allocate
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run(x)
        self.assertEqual(torch.cuda.max_memory_allocated() - before, x.nbytes)

    def test_whole_graph_copies_a_view_after_a_failed_recording(self):
        if ENABLED_FEATURES.tensorrt_rtx and "cpp" not in RUNTIMES:
            self.skipTest("TensorRT-RTX cannot be recorded by the Python runtime")
        _run_in_child("_run_whole_graph", check=True)

    @parameterized.expand(RUNTIMES)
    def test_input_updated_in_place_is_not_copied(self, runtime):
        # The engine can crash on these addresses, so its result does not count.
        result = _run_in_child("_update_in_place", runtime, capture_output=True)
        # Only the output is allocated, and 2 calls with 2 caches give 2 warnings.
        self.assertIn("allocated: 1\n", result.stdout, msg=result.stderr)
        self.assertEqual(result.stderr.count("is updated in place"), 2)

    @parameterized.expand(RUNTIMES)
    def test_caller_may_free_a_view_before_the_copy_has_run(self, runtime):
        _, run = _compile(runtime, torch.nn.ReLU(), torch.ones(1 << 20, device="cuda"))
        for _ in range(3):  # The first call can wait for the GPU, too.
            buffer = torch.ones((1 << 20) + 32, device="cuda")
            torch.cuda.synchronize()
            with torch.cuda.stream(torch.cuda.Stream()):
                torch.cuda._sleep(200_000_000)
                output = run(buffer[32:])
            del buffer
            torch.zeros((1 << 20) + 32, device="cuda")  # Takes its memory, if free
            torch.cuda.synchronize()
            self.assertEqual(output.min().item(), 1)
