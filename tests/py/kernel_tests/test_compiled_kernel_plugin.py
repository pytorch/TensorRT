# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the CompiledKernel plugin and the triton_op kernels above 48 KiB of shared memory that it launches."""

import ctypes
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt
import torch
import torch_tensorrt
import torch_tensorrt.kernels as ttk
from torch_tensorrt.kernels import _common, _native

from .conftest import (
    skip_no_compiled_kernel,
    skip_no_cuda,
    skip_no_qdp,
    skip_no_triton,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only without Triton
    triton = None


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


def test_expressions_record_trt_dimension_operations():
    expressions = _native._Expressions()
    m = _native._Expr(expressions, expressions.node(_native._INPUT_DIM, 0, 0))
    grid = (m + 127) // 128 * 2 - 1
    ceil = grid._op(trt.DimensionOperation.CEIL_DIV, 3)
    assert expressions.nodes == [
        (_native._INPUT_DIM, 0, 0),
        (_native._CONSTANT, 127, 0),
        (int(trt.DimensionOperation.SUM), 0, 1),
        (_native._CONSTANT, 128, 0),
        (int(trt.DimensionOperation.FLOOR_DIV), 2, 3),
        (_native._CONSTANT, 2, 0),
        (int(trt.DimensionOperation.PROD), 4, 5),
        (_native._CONSTANT, 1, 0),
        (int(trt.DimensionOperation.SUB), 6, 7),
        (_native._CONSTANT, 3, 0),
        (int(trt.DimensionOperation.CEIL_DIV), 8, 9),
    ]
    assert ceil.node == 10
    reflected = 7 - m
    assert expressions.nodes[reflected.node] == (int(trt.DimensionOperation.SUB), 11, 0)
    with pytest.raises(TypeError, match="trtp.SymInt32"):
        expressions.of(object())


def test_operations_on_constants_are_constants():
    expressions = _native._Expressions()
    output = _native._ShapeExprs(
        _native._Expr(expressions, expressions.of(size)) for size in (16, 64)
    )
    blocks = output.numel()._op(trt.DimensionOperation.CEIL_DIV, 64)
    assert blocks.is_constant and blocks.constant_value() == 16


@skip_no_qdp
def test_expressions_answer_constant_queries_and_name_unsupported_forms():
    import tensorrt.plugin as trtp

    expressions = _native._Expressions()
    m = _native._Expr(expressions, expressions.node(_native._INPUT_DIM, 0, 0))
    block = _native._Expr(expressions, expressions.of(64))
    assert not m.is_fake and not m.is_constant
    assert block.is_constant and block.constant_value() == 64
    ceil = trtp.cdiv(m, 64)
    assert expressions.nodes[ceil.node] == (int(trt.DimensionOperation.CEIL_DIV), 0, 1)
    with pytest.raises(TypeError, match=r"trtp\.cdiv\(x, 64\)"):
        expressions.of(trtp.cdiv(64, m))
    with pytest.raises(TypeError, match="trtp.SymInt32 wrappers"):
        expressions.of(trtp.SymInt32(m))


def _input_desc(expressions, rank, index=0):
    return _native._TensorDesc(
        [
            _native._Expr(expressions, expressions.node(_native._INPUT_DIM, index, dim))
            for dim in range(rank)
        ],
        trt.float16,
    )


def test_output_shapes_follow_floor_division_and_sym_max_and_min():
    def meta(a):
        return a.new_empty(
            a.shape[0] // 2, torch.sym_max(a.shape[1], 64), torch.sym_min(a.shape[1], 8)
        )

    expressions = _native._Expressions()
    desc = _input_desc(expressions, 2)
    [[rows, wide, narrow]] = _native._output_shapes(
        meta, [desc], [torch.float16], expressions
    )
    m, k = (dim.node for dim in desc.shape_expr)
    op = trt.DimensionOperation
    assert expressions.nodes[rows.node] == (int(op.FLOOR_DIV), m, expressions.of(2))
    # MAX and MIN take their operands in either order.
    for dim, operation, constant in ((wide, op.MAX, 64), (narrow, op.MIN, 8)):
        code, a, b = expressions.nodes[dim.node]
        assert code == int(operation) and {a, b} == {k, expressions.of(constant)}


def test_output_shapes_may_square_a_size():
    def meta(a):
        return a.new_empty(a.shape[0] * a.shape[0])

    expressions = _native._Expressions()
    desc = _input_desc(expressions, 1)
    [[square]] = _native._output_shapes(meta, [desc], [torch.float16], expressions)
    m = desc.shape_expr[0].node
    assert expressions.nodes[square.node] == (int(trt.DimensionOperation.PROD), m, m)


def test_output_shapes_that_hold_only_under_a_condition_are_refused():
    def meta(a):
        return a.new_empty(min(a.shape[0], 64), 8)

    expressions = _native._Expressions()
    with pytest.raises(ValueError, match="holds only where.*torch._check"):
        _native._output_shapes(
            meta, [_input_desc(expressions, 1)], [torch.float16], expressions
        )


def test_output_shapes_may_follow_checks_of_the_inputs():
    def meta(a, b):
        torch._check(a.shape[1] == b.shape[0])
        return a.new_empty(a.shape[0], b.shape[1])

    expressions = _native._Expressions()
    a, b = _input_desc(expressions, 2), _input_desc(expressions, 2, index=1)
    [[rows, cols]] = _native._output_shapes(
        meta, [a, b], [torch.float16] * 2, expressions
    )
    assert (rows.node, cols.node) == (a.shape_expr[0].node, b.shape_expr[1].node)


def test_ptx_parameter_types_are_read():
    ptx = b""".visible .entry k(
\t.param .u64 k_param_0,
\t.param .u32 k_param_1,
\t.param .u64 k_param_2,
\t.param .u64 k_param_3 // was .param .u32
)
{ ret; }
"""
    assert _native._ptx_param_types(ptx, "k") == ["u64", "u32", "u64", "u64"]


@pytest.mark.parametrize(
    "grid, args, match",
    [
        ((0,), [1], "grid dimension 0 must be between 1 and 2147483647; got 0"),
        ((1, 65536), [1], "grid dimension 1 must be between 1 and 65535; got 65536"),
        ((1,), [2**31], "value 0 for 'n' is outside the signed i32 range"),
    ],
    ids=["zero_grid", "grid_y_over_65535", "argument_over_int32"],
)
def test_constant_launch_values_are_range_checked(grid, args, match):
    from torch_tensorrt.kernels import _triton

    ptx = b""".visible .entry k(.param .u64 x, .param .u32 n, .param .u64 out)
{ ret; }
"""
    launch = _native.TritonKernelLaunch(
        "ttk_ck_test::copy",
        _triton.CompiledTritonArtifact(ptx, "k", 4, 64 * 1024, None, 90),
        _triton.analyze_signature({"x": "*fp16", "n": "i32", "out": "*fp16"}, (1, 1)),
        lambda inputs, outputs: grid,
        lambda inputs, outputs: args,
    )
    with pytest.raises(ValueError, match=match):
        launch.plugin_fields(lambda x: x.new_empty(x.shape), [(None,)])


if triton is not None:

    @triton.jit
    def _matmul_kernel(
        a_ptr,
        b_ptr,
        M,
        N,
        K,
        c_ptr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(N, BLOCK_N)
        rows = (pid // tiles_n) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = (pid % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
        ks = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_mask = ks < K - k * BLOCK_K
            a = tl.load(
                a_ptr + rows[:, None] * K + k * BLOCK_K + ks[None, :],
                mask=(rows[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + (k * BLOCK_K + ks)[:, None] * N + cols[None, :],
                mask=k_mask[:, None] & (cols[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a, b.to(a.dtype), acc)
        tl.store(
            c_ptr + rows[:, None] * N + cols[None, :],
            acc.to(tl.float16),
            mask=(rows[:, None] < M) & (cols[None, :] < N),
        )


def _signature(b_type="*fp16"):
    return {
        "a_ptr": "*fp16",
        "b_ptr": b_type,
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "c_ptr": "*fp16",
    }


# Tiles whose A and B blocks need 64 KiB and 96 KiB of shared memory in fp16.
_TILES = {
    64: {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128},
    96: {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 128},
}
_NUM_WARPS = 8
# One stage keeps a single copy of each block. Triton's own launch would otherwise pipeline the loop with more copies
# than the device holds.
_NUM_STAGES = 1


def _matmul_meta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty(a.shape[0], b.shape[1])


def _tile_grid(tile):
    block_m, block_n = tile["BLOCK_M"], tile["BLOCK_N"]
    return lambda inputs, outputs: (
        ((inputs[0].shape_expr[0] + block_m - 1) // block_m)
        * ((inputs[1].shape_expr[1] + block_n - 1) // block_n),
    )


def _cdiv_grid(inputs, outputs):
    import tensorrt.plugin as trtp

    return (
        trtp.cdiv(inputs[0].shape_expr[0], 128)
        * trtp.cdiv(inputs[1].shape_expr[1], 128),
    )


def _plus_127_grid(inputs, outputs):
    return (
        (inputs[0].shape_expr[0] + 127)
        // 128
        * ((inputs[1].shape_expr[1] + 127) // 128),
    )


def _sizes(inputs, outputs):
    return [inputs[0].shape_expr[0], inputs[1].shape_expr[1], inputs[0].shape_expr[1]]


def _sizes_with_constant_k(inputs, outputs):
    return [inputs[0].shape_expr[0], inputs[1].shape_expr[1], 512]


def _register_matmul(
    op_name, tile, grid=None, extra_args_fn=_sizes, b_type="*fp16", **kwargs
):
    ttk.triton_op(
        op_name,
        _matmul_kernel,
        _signature(b_type),
        tile,
        grid=grid or _tile_grid(tile),
        meta_fn=kwargs.pop("meta_fn", _matmul_meta),
        extra_args_fn=extra_args_fn,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        **kwargs,
    )


def _symint32_sizes(inputs, outputs):
    import tensorrt.plugin as trtp

    return [trtp.SymInt32(size) for size in _sizes(inputs, outputs)]


def _sizes_with_k_256_for_one_row(inputs, outputs):
    m, n, k = _sizes(inputs, outputs)
    return [m, n, 256 if m == 1 else k]


def _asserting_matmul_meta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape[1] == b.shape[0]
    return a.new_empty(a.shape[0], b.shape[1])


def _matmul_meta_branching_on_k(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Both branches agree at the smallest shapes, so only a static K of 1 recorded as a constant picks the right one.
    return a.new_empty(a.shape[0] if b.shape[0] == 1 else b.shape[0], b.shape[1])


def _broadcasting_matmul_meta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # One row of a gives every row of b its own copy of the result.
    return a.new_empty(b.shape[0] if a.shape[0] == 1 else a.shape[0], b.shape[1])


def _broadcasting_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = a @ b
    return c.expand(b.shape[0], -1).contiguous() if a.shape[0] == 1 else c


def _direct_matmul(a: torch.Tensor, b: torch.Tensor, tile) -> torch.Tensor:
    """The same kernel through Triton's own launcher."""
    c = torch.empty(a.shape[0], b.shape[1], device="cuda", dtype=torch.float16)
    grid = (
        triton.cdiv(a.shape[0], tile["BLOCK_M"])
        * triton.cdiv(b.shape[1], tile["BLOCK_N"]),
    )
    _matmul_kernel[grid](
        a,
        b,
        a.shape[0],
        b.shape[1],
        a.shape[1],
        c,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        **tile,
    )
    return c


def _shared_mem(tile, b_type="*fp16"):
    from torch_tensorrt.kernels import _triton

    return _triton.compile_triton_to_ptx(
        _matmul_kernel,
        _signature(b_type),
        tile,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    ).shared_mem


def _device_limit():
    return torch.cuda.get_device_properties(0).shared_memory_per_block_optin


def _skip_unless_native_and_fits(shared_mem):
    if shared_mem <= _common.AOT_MAX_SHARED_MEM:
        pytest.skip(f"the kernel needs only {shared_mem} bytes of shared memory here")
    if shared_mem > _device_limit():
        pytest.skip(
            f"the GPU allows {_device_limit()} bytes of shared memory per block"
        )


class _Matmul(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, a, b):
        return self.op(a, b)


def _compile(op, a, b, min_rows=2):
    m = torch.export.Dim("m", min=min_rows, max=1024)
    exported = torch.export.export(_Matmul(op), (a, b), dynamic_shapes=({0: m}, None))
    return torch_tensorrt.dynamo.compile(
        exported,
        arg_inputs=[
            torch_tensorrt.Input(
                min_shape=(min_rows, a.shape[1]),
                opt_shape=tuple(a.shape),
                max_shape=(1024, a.shape[1]),
                dtype=torch.float16,
            ),
            b,
        ],
        min_block_size=1,
    )


def _engine_bytes(compiled) -> bytes:
    engines = [
        module.serialized_engine
        for name, module in compiled.named_modules()
        if name.startswith("_run_on_acc_")
    ]
    assert len(engines) == 1
    return bytes(engines[0])


@skip_no_cuda
@skip_no_qdp
@skip_no_triton
class TestCompiledKernelPlugin:

    @skip_no_compiled_kernel
    @pytest.mark.parametrize("has_eager_fn", [False, True])
    def test_kernel_above_the_gpus_shared_memory_fails_registration(self, has_eager_fn):
        tile = {"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 256}
        if _shared_mem(tile) <= _device_limit():
            pytest.skip("the GPU fits the largest tile of this test")
        name = f"matmul_too_big_{has_eager_fn}"
        eager_fn = torch.matmul if has_eager_fn else None
        with pytest.raises(
            ValueError, match=f"at most {_device_limit()} bytes.*the GPU's limit"
        ):
            _register_matmul(f"ttk_ck_test::{name}", tile, eager_fn=eager_fn)
        assert not hasattr(torch.ops.ttk_ck_test, name)

    @skip_no_compiled_kernel
    @pytest.mark.parametrize(
        "kwargs, reason",
        [
            ({"extra_args_fn": _symint32_sizes}, "trtp.SymInt32"),
            ({"extra_args_fn": _sizes_with_k_256_for_one_row}, "compare a shape"),
        ],
        ids=["symint32_argument", "comparing_argument"],
    )
    def test_launch_the_plugin_cannot_record_runs_through_the_eager_fn(
        self, request, caplog, kwargs, reason
    ):
        tile = _TILES[64]
        _skip_unless_native_and_fits(_shared_mem(tile))
        name = f"matmul_{request.node.callspec.id}"
        _register_matmul(f"ttk_ck_test::{name}", tile, eager_fn=torch.matmul, **kwargs)
        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 384, device="cuda", dtype=torch.float16)
        with caplog.at_level("WARNING", logger=_native.__name__):
            compiled = _compile(getattr(torch.ops.ttk_ck_test, name), a, b)
        assert any(
            node.op == "call_function" and name in str(node.target)
            for node in compiled.graph.nodes
        )
        assert "runs through its eager_fn" in caplog.text and reason in caplog.text
        with torch.no_grad():
            torch.testing.assert_close(compiled(a, b), a @ b, rtol=0, atol=0)

    @skip_no_compiled_kernel
    def test_launch_the_plugin_cannot_record_fails_conversion_without_an_eager_fn(
        self,
    ):
        tile = _TILES[64]
        _skip_unless_native_and_fits(_shared_mem(tile))
        _register_matmul(
            "ttk_ck_test::matmul_no_eager_fn", tile, extra_args_fn=_symint32_sizes
        )
        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 384, device="cuda", dtype=torch.float16)
        with pytest.raises(TypeError, match="trtp.SymInt32"):
            _compile(torch.ops.ttk_ck_test.matmul_no_eager_fn, a, b)

    @skip_no_compiled_kernel
    def test_meta_fn_that_compares_a_size_with_1_runs_through_the_eager_fn(
        self, caplog
    ):
        tile = _TILES[64]
        _skip_unless_native_and_fits(_shared_mem(tile))
        _register_matmul(
            "ttk_ck_test::matmul_broadcasting",
            tile,
            meta_fn=_broadcasting_matmul_meta,
            eager_fn=_broadcasting_matmul,
        )
        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 384, device="cuda", dtype=torch.float16)
        with caplog.at_level("WARNING", logger=_native.__name__):
            compiled = _compile(
                torch.ops.ttk_ck_test.matmul_broadcasting, a, b, min_rows=1
            )
        with torch.no_grad():
            for rows in (300, 1):
                x = a[:rows].contiguous()
                torch.testing.assert_close(
                    compiled(x, b), _broadcasting_matmul(x, b), rtol=0, atol=0
                )
        assert "compares a size with 0 or 1" in caplog.text

    @skip_no_compiled_kernel
    @pytest.mark.parametrize(
        "meta_fn, k",
        [(_asserting_matmul_meta, 512), (_matmul_meta_branching_on_k, 1)],
        ids=["asserting_static_k", "branching_on_static_k"],
    )
    def test_meta_fn_sees_static_sizes(self, request, meta_fn, k):
        tile = _TILES[64]
        _skip_unless_native_and_fits(_shared_mem(tile))
        name = f"matmul_{request.node.callspec.id}"
        _register_matmul(f"ttk_ck_test::{name}", tile, meta_fn=meta_fn)
        a = torch.randn(300, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, 384, device="cuda", dtype=torch.float16)
        compiled = _compile(getattr(torch.ops.ttk_ck_test, name), a, b, min_rows=1)
        with torch.no_grad():
            for rows in (300, 8):
                x = a[:rows].contiguous()
                torch.testing.assert_close(
                    compiled(x, b), _direct_matmul(x, b, tile), rtol=0, atol=0
                )

    def test_kernel_of_exactly_48_kib_takes_the_aot_path(self, monkeypatch):
        tile = {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}
        if _shared_mem(tile) != _common.AOT_MAX_SHARED_MEM:
            pytest.skip("this tile does not need exactly 48 KiB on this GPU")

        def refuse(*args, **kwargs):
            raise AssertionError("a 48 KiB kernel went to the CompiledKernel plugin")

        # As if the plugin were registered, so the boundary is checked on every build.
        monkeypatch.setattr(_native, "available", lambda: True)
        monkeypatch.setattr(_native, "register_triton_kernel", refuse)
        _register_matmul("ttk_ck_test::matmul_48k", tile)

    @skip_no_compiled_kernel
    @pytest.mark.parametrize("kib", sorted(_TILES))
    def test_engine_matches_triton(self, kib):
        tile = _TILES[kib]
        _skip_unless_native_and_fits(_shared_mem(tile))
        _register_matmul(f"ttk_ck_test::matmul_{kib}k", tile)
        op = getattr(torch.ops.ttk_ck_test, f"matmul_{kib}k")

        torch.manual_seed(0)
        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 384, device="cuda", dtype=torch.float16)
        compiled = _compile(op, a, b)
        with torch.no_grad():
            for rows in (300, 17):
                x = a[:rows].contiguous()
                torch.testing.assert_close(
                    compiled(x, b), _direct_matmul(x, b, tile), rtol=0, atol=0
                )

    @skip_no_compiled_kernel
    @pytest.mark.parametrize(
        "grid, extra_args_fn",
        [
            (_cdiv_grid, _sizes),
            (_plus_127_grid, _sizes),
            (None, _sizes_with_constant_k),
        ],
        ids=["cdiv_grid", "plus_127_grid", "constant_argument"],
    )
    def test_launch_expressions_may_add_constants(self, request, grid, extra_args_fn):
        tile = _TILES[64]
        _skip_unless_native_and_fits(_shared_mem(tile))
        name = f"matmul_{request.node.callspec.id}"
        _register_matmul(f"ttk_ck_test::{name}", tile, grid, extra_args_fn)
        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 384, device="cuda", dtype=torch.float16)
        compiled = _compile(getattr(torch.ops.ttk_ck_test, name), a, b)
        with torch.no_grad():
            torch.testing.assert_close(
                compiled(a, b), _direct_matmul(a, b, tile), rtol=0, atol=0
            )

    @skip_no_compiled_kernel
    def test_int8_constant_input(self):
        tile = _TILES[96]
        _skip_unless_native_and_fits(_shared_mem(tile, "*i8"))
        _register_matmul("ttk_ck_test::matmul_int8", tile, b_type="*i8")
        b = torch.randint(-8, 8, (512, 384), device="cuda", dtype=torch.int8)

        class WithWeight(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("b", b)

            def forward(self, a):
                return torch.ops.ttk_ck_test.matmul_int8(a, self.b)

        a = torch.randn(300, 512, device="cuda", dtype=torch.float16)
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(WithWeight(), (a,)), arg_inputs=[a], min_block_size=1
        )
        with torch.no_grad():
            torch.testing.assert_close(
                compiled(a), _direct_matmul(a, b, tile), rtol=0, atol=0
            )

    @skip_no_compiled_kernel
    def test_serialized_engine_runs_in_a_fresh_process_without_triton(self, tmp_path):
        tile = _TILES[96]
        _skip_unless_native_and_fits(_shared_mem(tile))
        _register_matmul("ttk_ck_test::matmul_fresh", tile)
        a = torch.randn(64, 512, device="cuda", dtype=torch.float16)
        b = torch.randn(512, 128, device="cuda", dtype=torch.float16)
        compiled = _compile(torch.ops.ttk_ck_test.matmul_fresh, a, b)
        engine_path = tmp_path / "matmul.plan"
        engine_path.write_bytes(_engine_bytes(compiled))
        torch.save(
            (a.cpu(), b.cpu(), _direct_matmul(a, b, tile).cpu()), tmp_path / "data.pt"
        )

        # Loading Torch-TensorRT's runtime library registers the plugin, with Triton blocked. The new execution
        # context's first launch is captured in a CUDA graph.
        child = textwrap.dedent("""
            import sys
            sys.modules["triton"] = None
            import tensorrt as trt
            import torch
            import torch_tensorrt

            a, b, expected = (t.cuda() for t in torch.load(sys.argv[2]))
            runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
            engine = runtime.deserialize_cuda_engine(open(sys.argv[1], "rb").read())
            context = engine.create_execution_context()
            names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
            c = torch.empty_like(expected)
            context.set_input_shape(names[0], tuple(a.shape))
            for name, tensor in zip(names, (a, b, c)):
                assert context.set_tensor_address(name, tensor.data_ptr())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(c, expected)
            print("fresh-ok")
            """)
        result = subprocess.run(
            [sys.executable, "-c", child, str(engine_path), str(tmp_path / "data.pt")],
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "fresh-ok" in result.stdout
