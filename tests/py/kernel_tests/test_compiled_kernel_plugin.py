# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the CompiledKernel plugin, which launches kernels that need more than 48 KiB of shared memory."""

import ctypes
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt
import torch
import torch_tensorrt  # noqa: F401  # loading its runtime library registers the plugin

from .conftest import skip_no_compiled_kernel, skip_no_cuda


def _creator():
    return trt.get_plugin_registry().get_creator(
        "CompiledKernel", "1", "torch_tensorrt"
    )


@skip_no_compiled_kernel
def test_runtime_library_registers_the_plugin():
    assert _creator() is not None


def _fields(
    nodes,
    ptx=".version 8.0",
    kernel_name="k",
    block=(32, 1, 1),
    shared_mem=0,
    data_type=trt.float16,
    grid=(0, 0, 0),
    int32_args=(),
):
    arrays = {
        "ptx": np.frombuffer(ptx.encode(), dtype=np.int8),
        "kernel_name": np.frombuffer(kernel_name.encode(), dtype=np.int8),
        "block": np.array(block, dtype=np.int32),
        "shared_mem": np.array([shared_mem], dtype=np.int32),
        "input_types": np.array([int(data_type)], dtype=np.int32),
        "output_types": np.array([int(data_type)], dtype=np.int32),
        "nodes": np.array(nodes, dtype=np.int64).reshape(-1),
        "output_dims": np.array([1, 0], dtype=np.int32),
        "grid": np.array(grid, dtype=np.int32),
        "int32_args": np.array(int32_args, dtype=np.int32),
        "null_args": np.array([0], dtype=np.int32),
    }
    types = {
        "ptx": trt.PluginFieldType.CHAR,
        "kernel_name": trt.PluginFieldType.CHAR,
        "nodes": trt.PluginFieldType.INT64,
    }
    fields = trt.PluginFieldCollection(
        [
            trt.PluginField(k, v, types.get(k, trt.PluginFieldType.INT32))
            for k, v in arrays.items()
        ]
    )
    # A PluginField points into its array without keeping it alive.
    return fields, arrays


@skip_no_compiled_kernel
def test_fields_are_validated():
    # Node 0 is dimension 0 of input 0.
    fields, _arrays = _fields([-2, 0, 0])
    assert _creator().create_plugin("valid", fields, trt.TensorRTPhase.BUILD)
    # Node 0 reads node 1, which comes after it.
    fields, _arrays = _fields([int(trt.DimensionOperation.SUM), 1, 1, -1, 1, 0])
    assert _creator().create_plugin("invalid", fields, trt.TensorRTPhase.BUILD) is None
    # A block whose thread count overflows int64, and one deeper than CUDA's 64.
    for block in ((2**21, 2**21, 2**22), (1, 1, 65)):
        fields, _arrays = _fields([-2, 0, 0], block=block)
        assert (
            _creator().create_plugin("block", fields, trt.TensorRTPhase.BUILD) is None
        )


# A kernel that copies n floats from x to y through its dynamic shared memory, and also through a static array when
# {static} declares one, and runs {extra} on each value. Its parameters are x, n and y unless {params} says otherwise.
_COPY_PTX = """.version 8.0
.target sm_80
.address_size 64
{static}
.extern .shared .align 16 .b8 dynamic[];
.visible .entry copy({params})
{{
 .reg .pred p; .reg .b32 r<8>; .reg .b64 d<6>; .reg .f32 f;
 ld.param.u64 d1, [x]; ld.param.u32 r1, [n]; ld.param.u64 d2, [y];
 mov.u32 r2, %tid.x; mov.u32 r3, %ctaid.x; mov.u32 r4, %ntid.x; mad.lo.u32 r3, r3, r4, r2;
 setp.ge.u32 p, r3, r1; @p bra done;
 mul.wide.u32 d3, r3, 4; add.u64 d4, d1, d3; ld.global.f32 f, [d4];
 shl.b32 r5, r2, 2; mov.u32 r6, dynamic; add.u32 r6, r6, r5;
 st.shared.f32 [r6], f; ld.shared.f32 f, [r6];
 {static_use}
 {extra}
 add.u64 d5, d2, d3; st.global.f32 [d5], f;
done:
 ret;
}}
"""
_COPY_PARAMS = ".param .u64 x, .param .u32 n, .param .u64 y"

_INPUT_DIM = -2
_CONSTANT = -1
_OP = trt.DimensionOperation
# Node 0 is n, the length of x. The grid is (ceil(n / 256), 1, 1) and the int32 argument is n.
_COPY_NODES = [
    (_INPUT_DIM, 0, 0),
    (_CONSTANT, 256, 0),
    (int(_OP.CEIL_DIV), 0, 1),
    (_CONSTANT, 1, 0),
]


def _ptx(params=_COPY_PARAMS, static=False, extra=""):
    return _COPY_PTX.format(
        params=params,
        extra=extra,
        static=".shared .align 16 .b8 fixed[16384];" if static else "",
        static_use=(
            "mov.u32 r7, fixed; add.u32 r7, r7, r5; st.shared.f32 [r7], f; ld.shared.f32 f, [r7];"
            if static
            else ""
        ),
    )


def _copy_engine(
    ptx,
    shared_mem,
    nodes=_COPY_NODES,
    grid=(2, 3, 3),
    int32_args=(0,),
    input_type=trt.float32,
):
    """An engine of one copy layer for x of 0 to 1024 floats, or None if TensorRT cannot build it."""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    x = network.add_input("x", input_type, (-1,))
    fields, _arrays = _fields(
        nodes,
        ptx=ptx,
        kernel_name="copy",
        block=(256, 1, 1),
        shared_mem=shared_mem,
        data_type=trt.float32,
        grid=grid,
        int32_args=int32_args,
    )
    plugin = _creator().create_plugin("copy", fields, trt.TensorRTPhase.BUILD)
    y = network.add_plugin_v3([x], [], plugin).get_output(0)
    y.name = "y"
    network.mark_output(y)
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape("x", (0,), (256,), (1024,))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    return None if plan is None else trt.Runtime(logger).deserialize_cuda_engine(plan)


def _copy(context, n, dtype=torch.float32):
    """Runs the copy layer on n values: whether TensorRT ran it, and whether y came out equal to x."""
    # TensorRT wants an address even for an empty tensor, and an empty PyTorch tensor has none.
    x = torch.arange(max(n, 1), device="cuda", dtype=dtype)
    y = torch.full((max(n, 1),), float("nan"), device="cuda")
    context.set_input_shape("x", (n,))
    context.set_tensor_address("x", x.data_ptr())
    context.set_tensor_address("y", y.data_ptr())
    ran = context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return ran, torch.equal(x[:n].float(), y[:n])


def _in_child(case, *args):
    """Runs the module function case in a fresh process, so that a crash fails the test instead of pytest."""
    code = textwrap.dedent("""
        import importlib
        import sys
        sys.path.insert(0, sys.argv[1])
        tests = importlib.import_module(sys.argv[2])
        getattr(tests, sys.argv[3])(*sys.argv[4:])
        """)
    here = Path(__file__).resolve()
    return subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(here.parents[1]),
            f"{here.parent.name}.{here.stem}",
            case,
            *args,
        ],
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )


def _overflowing_expressions():
    # Node 16, which the launch does not use, divides INT64_MIN by -1 when n is 5. When n is 7, node 8 multiplies
    # INT64_MAX by 2, which wraps to -2, so the kernel's n argument, min(node 8, n), would pass the int32 range check.
    i64 = np.iinfo(np.int64)
    nodes = _COPY_NODES + [
        (_CONSTANT, 7, 0),
        (int(_OP.EQUAL), 0, 4),
        (int(_OP.SUM), 5, 3),
        (_CONSTANT, int(i64.max), 0),
        (int(_OP.PROD), 7, 6),
        (int(_OP.MIN), 8, 0),
        (_CONSTANT, 5, 0),
        (int(_OP.EQUAL), 0, 10),
        (_CONSTANT, 2, 0),
        (int(_OP.PROD), 12, 11),
        (int(_OP.SUB), 3, 13),
        (_CONSTANT, int(i64.min), 0),
        (int(_OP.FLOOR_DIV), 15, 14),
    ]
    context = _copy_engine(
        _ptx(), 64 * 1024, nodes, int32_args=(9,)
    ).create_execution_context()
    for n in (16, 7, 5):
        print(n, _copy(context, n)[0], flush=True)


def _constant_overflow(op):
    # Node 6 divides the constant INT64_MIN by the constant -1, which TensorRT folds when it builds the engine.
    nodes = _COPY_NODES + [
        (_CONSTANT, int(np.iinfo(np.int64).min), 0),
        (_CONSTANT, -1, 0),
        (int(getattr(_OP, op)), 4, 5),
    ]
    engine = _copy_engine(_ptx(), 64 * 1024, nodes)
    print("built" if engine is not None else "refused", flush=True)


def _report_run(ptx, shared_mem):
    engine = _copy_engine(ptx, shared_mem)
    ran = engine is not None and _copy(engine.create_execution_context(), 16)[0]
    print("ran" if ran else "refused", flush=True)


def _mismatched_parameters(params):
    _report_run(_ptx(params), 64 * 1024)


def _more_shared_memory_than_the_device_allows():
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    _report_run(_ptx(), limit + 16)


def _broken_ptx():
    _report_run(_ptx(extra="this is not PTX;"), 64 * 1024)


def _two_contexts(ordinal):
    # The first execution context opts the kernel in within PyTorch's CUDA context on device 0. The second runs in a
    # CUDA context of its own on device ordinal, with the same loaded kernel, which the first one's plugin keeps alive.
    # An opt-in does not carry over to another device, nor, with the CUDA 12 runtime, to another context.
    engine = _copy_engine(_ptx(), 64 * 1024)
    first = engine.create_execution_context()
    assert _copy(first, 256) == (True, True)
    plan = engine.serialize()

    cuda = ctypes.CDLL("libcuda.so.1")
    device, context, stream = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    x, y = ctypes.c_uint64(), ctypes.c_uint64()
    host_x = np.arange(256, dtype=np.float32)
    host_y = np.full(256, np.nan, dtype=np.float32)
    size = ctypes.c_size_t(host_x.nbytes)
    assert cuda.cuDeviceGet(ctypes.byref(device), int(ordinal)) == 0
    assert cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device) == 0
    try:
        assert cuda.cuStreamCreate(ctypes.byref(stream), 0) == 0
        assert cuda.cuMemAlloc_v2(ctypes.byref(x), size) == 0
        assert cuda.cuMemAlloc_v2(ctypes.byref(y), size) == 0
        assert (
            cuda.cuMemcpyHtoD_v2(x, host_x.ctypes.data_as(ctypes.c_void_p), size) == 0
        )
        second_engine = trt.Runtime(
            trt.Logger(trt.Logger.ERROR)
        ).deserialize_cuda_engine(plan)
        second = second_engine.create_execution_context()
        second.set_input_shape("x", (256,))
        second.set_tensor_address("x", x.value)
        second.set_tensor_address("y", y.value)
        ran = second.execute_async_v3(stream.value)
        assert cuda.cuStreamSynchronize(stream) == 0
        assert (
            cuda.cuMemcpyDtoH_v2(host_y.ctypes.data_as(ctypes.c_void_p), y, size) == 0
        )
        print("second context", ran, np.array_equal(host_x, host_y), flush=True)
        del second, second_engine
    finally:
        cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
        cuda.cuCtxDestroy_v2(context)


@skip_no_cuda
@skip_no_compiled_kernel
class TestCompiledKernelLaunch:

    def test_kernel_with_static_shared_memory_is_opted_in(self):
        # 16 KiB static and 40 KiB dynamic shared memory: less than 48 KiB dynamic, but more than a kernel may use
        # without opting in, which is 48 KiB minus its static shared memory.
        engine = _copy_engine(_ptx(static=True), 40 * 1024)
        assert _copy(engine.create_execution_context(), 300) == (True, True)

    def test_empty_input_launches_nothing(self):
        context = _copy_engine(_ptx(), 64 * 1024).create_execution_context()
        assert _copy(context, 0) == (True, True)
        assert _copy(context, 300) == (True, True)

    def test_division_rounds_like_tensorrt(self):
        # n - (-7 // 2 + 4) - (cdiv(-7, -2) - 4) - (7 // -2 + 4) - (cdiv(7, 2) - 4) is n only when FLOOR_DIV rounds
        # down and CEIL_DIV rounds up, for either sign. Otherwise the kernel copies too few values.
        nodes = list(_COPY_NODES)

        def node(op, a, b):
            nodes.append((op, a, b))
            return len(nodes) - 1

        def const(value):
            return node(_CONSTANT, value, 0)

        result = 0
        for x, y, op, quotient in (
            (-7, 2, _OP.FLOOR_DIV, -4),
            (-7, -2, _OP.CEIL_DIV, 4),
            (7, -2, _OP.FLOOR_DIV, -4),
            (7, 2, _OP.CEIL_DIV, 4),
        ):
            error = node(
                int(_OP.SUB), node(int(op), const(x), const(y)), const(quotient)
            )
            result = node(int(_OP.SUB), result, error)
        engine = _copy_engine(_ptx(), 64 * 1024, nodes, int32_args=(result,))
        assert _copy(engine.create_execution_context(), 300) == (True, True)

    def test_grid_limits_are_checked(self, capfd):
        nodes = _COPY_NODES + [(_CONSTANT, 65536, 0)]
        engine = _copy_engine(_ptx(), 64 * 1024, nodes, grid=(2, 4, 3))
        assert _copy(engine.create_execution_context(), 300)[0] is False
        assert "grid dimension 1 is 65536, outside 0 to 65535" in "".join(
            capfd.readouterr()
        )

    def test_input_types_are_checked(self):
        # The kernel reads float32. TensorRT converts a float16 network input for it, or refuses to build.
        engine = _copy_engine(_ptx(), 64 * 1024, input_type=trt.float16)
        if engine is not None:
            context = engine.create_execution_context()
            assert _copy(context, 300, dtype=torch.float16) == (True, True)

    def test_kernels_with_the_same_name_keep_their_own_code(self):
        copy = _copy_engine(_ptx(), 64 * 1024).create_execution_context()
        plus_one = _copy_engine(_ptx(extra="add.f32 f, f, 0f3F800000;"), 64 * 1024)
        plus_one = plus_one.create_execution_context()
        assert _copy(copy, 300) == (True, True)
        assert _copy(plus_one, 300) == (True, False)

    def test_first_launch_of_a_new_context_can_be_captured(self):
        context = _copy_engine(_ptx(), 64 * 1024).create_execution_context()
        x = torch.arange(300, device="cuda", dtype=torch.float32)
        y = torch.full_like(x, float("nan"))
        context.set_input_shape("x", (300,))
        context.set_tensor_address("x", x.data_ptr())
        context.set_tensor_address("y", y.data_ptr())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(x, y)

    def test_expressions_that_overflow_fail_the_launch(self):
        result = _in_child("_overflowing_expressions")
        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert ["16 True", "7 False", "5 False"] == [
            line for line in result.stdout.splitlines() if line[:1].isdigit()
        ]
        assert "overflows int64" in output

    @pytest.mark.parametrize("op", ["FLOOR_DIV", "CEIL_DIV"])
    def test_constant_expressions_that_overflow_are_refused(self, op):
        result = _in_child("_constant_overflow", op)
        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert "refused" in result.stdout.split()
        assert "overflows int64" in output

    @pytest.mark.parametrize(
        "params",
        [
            _COPY_PARAMS + ", .param .u64 extra",
            ".param .u64 x, .param .align 8 .b8 n[8], .param .u64 y",
        ],
        ids=["more_parameters", "wider_parameter"],
    )
    def test_parameters_that_do_not_match_the_kernel_are_refused(self, params):
        result = _in_child("_mismatched_parameters", params)
        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert "refused" in result.stdout.split()
        assert "which do not match the fields" in output

    def test_more_shared_memory_than_the_device_allows_is_refused(self):
        result = _in_child("_more_shared_memory_than_the_device_allows")
        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert "refused" in result.stdout.split()
        assert "the device allows a block" in output

    def test_ptx_that_does_not_compile_is_refused(self):
        result = _in_child("_broken_ptx")
        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert "refused" in result.stdout.split()

    @pytest.mark.parametrize("ordinal", [0, 1], ids=["same_device", "second_device"])
    def test_every_cuda_context_is_opted_in(self, ordinal):
        if ordinal >= torch.cuda.device_count():
            pytest.skip("needs a second GPU")
        result = _in_child("_two_contexts", str(ordinal))
        assert result.returncode == 0, result.stdout + result.stderr
        assert "second context True True" in result.stdout
