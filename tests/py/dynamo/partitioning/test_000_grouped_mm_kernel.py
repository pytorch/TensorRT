# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import torch
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo.conversion import aten_ops_converters, impl

from ..testing_utilities import grouped_mm_kernel_requirements_missing


class Experts(torch.nn.Module):
    """Two grouped matmuls around an activation, as in a mixture-of-experts layer."""

    def __init__(self, experts, k, n, dtype):
        super().__init__()
        self.up = torch.nn.Parameter(torch.randn(experts, k, n, dtype=dtype) * 0.05)
        self.down = torch.nn.Parameter(torch.randn(experts, n, k, dtype=dtype) * 0.05)

    def forward(self, x, offs):
        h = torch.ops.aten._grouped_mm.default(torch.relu(x), self.up, offs)
        return torch.ops.aten._grouped_mm.default(torch.relu(h), self.down, offs)


class GroupedMM(torch.nn.Module):
    def __init__(self, groups, k, n):
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.randn(groups, k, n, dtype=torch.bfloat16) * 0.05
        )

    def forward(self, x, offs):
        return torch.ops.aten._grouped_mm.default(x, self.w, offs)


def _offsets(counts):
    return torch.cumsum(torch.tensor(counts), 0).to(torch.int32).cuda()


def _kernel_spy():
    """Counts the ops the grouped GEMM kernel converter takes."""
    return mock.patch.object(
        impl.moe, "grouped_mm_kernel", wraps=impl.moe.grouped_mm_kernel
    )


def _in_pytorch(compiled):
    graphs = [compiled.graph] + [
        sub.graph
        for name, sub in compiled.named_children()
        if name.startswith("_run_on_gpu")
    ]
    return [
        node.target
        for graph in graphs
        for node in graph.nodes
        if node.op == "call_function"
    ]


# Runs the engine in a fresh process that loads only TensorRT and PyTorch, as a deployed
# engine would, so an engine that needed Triton or the plugin's Python registration fails.
_EXECUTE = textwrap.dedent("""
    import sys

    import tensorrt as trt
    import torch

    engine_path, io_path, out_path = sys.argv[1:]
    io = torch.load(io_path)
    guard, x_all, out_all = io["guard"], io["x_all"].cuda(), io["out_all"].cuda()
    x, out = (t[guard : t.shape[0] - guard] for t in (x_all, out_all))
    offs = io["offs"].cuda()
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        context = runtime.deserialize_cuda_engine(f.read()).create_execution_context()
    context.set_input_shape("x", tuple(x.shape))
    for name, tensor in (("x", x), ("offs", offs), ("out", out)):
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.save(out_all.cpu(), out_path)
    assert "triton" not in sys.modules and "torch_tensorrt" not in sys.modules
    """)


def _run_engine(model, x_all, offs, out_all, guard=0, max_rows=None):
    """Builds an engine-only export of model and runs it with _EXECUTE.

    x and the output are the rows of x_all and out_all between guard rows at either end.
    With max_rows, the engine takes 1 to max_rows rows and is built from 16 rows of x.
    Returns how many ops the grouped GEMM kernel converter took, and out_all after the run.
    """
    x = x_all[guard : x_all.shape[0] - guard]
    example, inputs, dynamic_shapes = x, [x, offs], None
    if max_rows is not None:
        example = x[:16]
        k = x.shape[1]
        inputs = [
            torch_tensorrt.Input(
                min_shape=(1, k),
                opt_shape=(16, k),
                max_shape=(max_rows, k),
                dtype=x.dtype,
            ),
            offs,
        ]
        dynamic_shapes = ({0: torch.export.Dim("rows", min=1, max=max_rows)}, None)
    with _kernel_spy() as spy:
        serialized = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                torch.export.export(
                    model, (example, offs), dynamic_shapes=dynamic_shapes
                ),
                arg_inputs=inputs,
                min_block_size=1,
                grouped_mm_kernel=True,
                arg_input_binding_names=("x", "offs"),
                output_binding_names="out",
            )
        )
    with tempfile.TemporaryDirectory() as tmp:
        engine, io, out = (os.path.join(tmp, f) for f in ("engine", "io.pt", "out.pt"))
        with open(engine, "wb") as f:
            f.write(serialized)
        torch.save(
            {
                "guard": guard,
                "x_all": x_all.cpu(),
                "offs": offs.cpu(),
                "out_all": out_all.cpu(),
            },
            io,
        )
        subprocess.run([sys.executable, "-c", _EXECUTE, engine, io, out], check=True)
        return spy.call_count, torch.load(out).cuda()


class TestGroupedMMKernel(TestCase):
    def setUp(self):
        # Decided at run time, not at collection, as tests/py/dynamo/executorch/test_export.py
        # explains: remote GPU runners can collect off the GPU host.
        reason = grouped_mm_kernel_requirements_missing()
        if reason is not None:
            self.skipTest(f"the grouped GEMM kernel is unavailable: {reason}")

    def test_kernel_is_available_where_its_requirements_are_met(self):
        # The other tests skip on the requirements alone, so a check that wrongly
        # declines fails here instead of skipping them all.
        self.assertIsNone(aten_ops_converters._grouped_mm_kernel_unavailable())

    @parameterized.expand(
        [
            # From sm_90 on, the kernel gets the code that ran on A100.
            ("hopper", 90),
            ("blackwell", 100),
        ]
    )
    def test_code_for_newer_gpus_fits_a_plugin_launch(self, _, arch):
        # Compiles for each target on whatever GPU runs the test.
        import triton
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel
        from torch_tensorrt.kernels import _common, _triton
        from triton.backends.compiler import GPUTarget

        # PTX ISA 8.6 (CUDA 12.8) is the first that can target sm_100.
        driver_isa = _triton._driver_max_ptx_version()
        if arch >= 100 and driver_isa is not None and driver_isa < 86:
            self.skipTest("the CUDA driver cannot load PTX for sm_100")

        def build(target):
            # The PTX ISA cap reads the device, so it is mocked as well: the ptxas for
            # sm_80 cannot assemble the newer ISA of the ptxas for sm_90 on.
            with (
                mock.patch.object(
                    triton.runtime.driver.active,
                    "get_current_target",
                    return_value=GPUTarget("cuda", target, 32),
                ),
                mock.patch.object(_triton, "_device_arch", return_value=target),
            ):
                artifact = _grouped_mm_kernel._build("*bf16", 16, 2048, 768, target)
            self.assertIn(f".target sm_{target}".encode(), artifact.ptx)
            self.assertLessEqual(artifact.shared_mem, _common.AOT_MAX_SHARED_MEM)
            # Without the header, which names the PTX ISA and the GPU.
            return artifact.ptx.split(b"\n.target")[1].split(b"\n", 1)[1]

        self.assertEqual(build(arch), build(80))

    def test_kernel_pipelines_its_loads(self):
        # TensorRT allocates the tensors inside an engine aligned, so the kernel is
        # compiled for 16-byte aligned pointers there, which lets Triton copy tiles
        # with cp.async.
        import triton
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        capability = triton.runtime.driver.active.get_current_target().arch
        artifact = _grouped_mm_kernel._build("*bf16", 16, 2048, 768, capability)
        self.assertIn(b"cp.async", artifact.ptx)

    def test_kernel_too_big_for_a_plugin_launch_does_not_build(self):
        import triton
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        capability = triton.runtime.driver.active.get_current_target().arch
        with (
            mock.patch.object(_grouped_mm_kernel, "_BLOCK_K", 256),
            self.assertRaisesRegex(RuntimeError, "shared memory"),
        ):
            _grouped_mm_kernel._build("*bf16", 16, 2048, 768, capability)

    def test_kernel_over_the_driver_limit_does_not_build(self):
        # Static shared arrays lower the driver's limit below 48 KiB, so the kernel is
        # checked against the limit the driver reports for it.
        import triton
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel
        from torch_tensorrt.kernels import _common

        capability = triton.runtime.driver.active.get_current_target().arch
        _common._read_max_shared_mem.cache_clear()
        self.addCleanup(_common._read_max_shared_mem.cache_clear)
        with (
            mock.patch.object(_common, "load_ptx", return_value=(0, 4080)),
            self.assertRaisesRegex(RuntimeError, "at most 4080 bytes"),
        ):
            _grouped_mm_kernel._build("*bf16", 16, 2048, 768, capability)

    def test_dynamic_rows_stay_in_one_engine(self):
        dtype = torch.bfloat16
        experts, k, n = 16, 128, 256
        model = Experts(experts, k, n, dtype).eval().cuda()
        offs = _offsets([50] * 14 + [0, 0])
        x = torch.randn(700, k, dtype=dtype).cuda()
        rows = torch.export.Dim("rows", min=1, max=4096)
        ep = torch.export.export(model, (x, offs), dynamic_shapes=({0: rows}, None))
        compiled = torch_tensorrt.dynamo.compile(
            ep,
            arg_inputs=[
                torch_tensorrt.Input(
                    min_shape=(1, k),
                    opt_shape=(700, k),
                    max_shape=(4096, k),
                    dtype=dtype,
                ),
                torch_tensorrt.Input(shape=(experts,), dtype=torch.int32),
            ],
            min_block_size=1,
            grouped_mm_kernel=True,
        )
        submodules = [name for name, _ in compiled.named_children()]
        self.assertEqual(submodules, ["_run_on_acc_0"])

        # Other row counts and routings, with empty groups first, last and in between.
        for counts in (
            [0, 3, 0, 1000, 0, 1, 129, 0, 2, 0, 0, 7, 0, 0, 900, 0],
            [1] + [0] * 15,
        ):
            offs = _offsets(counts)
            x = torch.randn(int(offs[-1]), k, dtype=dtype).cuda()
            with torch.no_grad():
                torch.testing.assert_close(
                    compiled(x, offs), model(x, offs), rtol=1e-2, atol=1e-2
                )

    @parameterized.expand(
        [
            ("four_groups", [70, 0, 130, 100]),
            # The only case the kernel takes with one group.
            ("one_group", [300]),
        ]
    )
    def test_dynamic_rows_engine_runs_without_triton(self, _, counts):
        # The plugin's output shape, launch grid and row count argument come from the
        # saved engine, here at a row count other than the one it was built from.
        groups, k, n, rows = len(counts), 64, 128, sum(counts)
        model = GroupedMM(groups, k, n).eval().cuda()
        x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        out = torch.full((rows, n), 7.0, dtype=torch.bfloat16, device="cuda")
        offs = _offsets(counts)
        kernel_ops, out = _run_engine(model, x, offs, out, max_rows=1024)
        self.assertEqual(kernel_ops, 1)
        with torch.no_grad():
            torch.testing.assert_close(out, model(x, offs), rtol=1e-2, atol=1e-2)

    @parameterized.expand([("static_rows", False), ("dynamic_rows", True)])
    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit,
        "Refit feature is not supported in Python 3.13 or higher",
    )
    def test_refit(self, _, dynamic):
        # Refit converts the new weights module again, so it builds the kernel too.
        groups, k, n, rows = 4, 64, 128, 300
        x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        offs = _offsets([70, 0, 130, rows - 200])
        dynamic_shapes, inputs = None, [x, offs]
        if dynamic:
            dynamic_shapes = ({0: torch.export.Dim("rows", min=1, max=1024)}, None)
            inputs = [
                torch_tensorrt.Input(
                    min_shape=(1, k),
                    opt_shape=(rows, k),
                    max_shape=(1024, k),
                    dtype=torch.bfloat16,
                ),
                offs,
            ]

        def export(model):
            return torch.export.export(
                model.eval().cuda(), (x, offs), dynamic_shapes=dynamic_shapes
            )

        with _kernel_spy() as spy:
            compiled = torch_tensorrt.dynamo.compile(
                export(GroupedMM(groups, k, n)),
                arg_inputs=inputs,
                min_block_size=1,
                grouped_mm_kernel=True,
                immutable_weights=False,
            )
            new_model = GroupedMM(groups, k, n)
            torch_tensorrt.dynamo.refit_module_weights(
                compiled, export(new_model), in_place=True
            )
        if dynamic:
            offs = _offsets([50, 0, 100, 50])
            x = x[:200]
        with torch.no_grad():
            torch.testing.assert_close(
                compiled(x, offs), new_model(x, offs), rtol=1e-2, atol=1e-2
            )
        self.assertEqual(spy.call_count, 2)

    @parameterized.expand(
        [
            # The last offset counts 300 rows; mat1 has 200.
            (
                "past_the_rows",
                200,
                [60, 60, 160, 300],
                ((0, 60, 0), (60, 160, 2), (160, 200, 3)),
            ),
            # Group 1 starts 300 rows before mat1, and rows 100 on are past the last offset.
            ("negative", 200, [-300, 100, 100, 100], ((0, 100, 1),)),
            # Group 1 ends 400 rows, more than 2 row tiles, below where it starts.
            ("going_down", 600, [500, 100, 600, 600], ((0, 500, 0), (500, 600, 2))),
            # The offsets end at row 50, so 350 rows, more than 2 row tiles, are zeroed.
            ("ending_early", 400, [10, 20, 30, 50], ((0, 10, 0), (30, 50, 3))),
        ]
    )
    def test_invalid_offsets_stay_in_bounds(self, _, rows, offsets, row_groups):
        # Such offsets are invalid, but they must not make the engine's kernel write
        # outside the output, which the guard rows before and after it would show. A
        # read outside mat1 only feeds rows that are never stored, and here it lands in
        # the guard rows of a_all, so this test cannot catch it.
        # Rows past the largest offset belong to no group, and the kernel zeroes them
        # instead of leaving stale memory; the output starts as 7.0 to show either.
        groups, k, n, guard = 4, 64, 128, 128

        model = GroupedMM(groups, k, n).eval().cuda()
        a_all = torch.randn(
            guard + rows + guard, k, dtype=torch.bfloat16, device="cuda"
        )
        c_all = torch.full(
            (guard + rows + guard, n), 7.0, dtype=torch.bfloat16, device="cuda"
        )
        offs = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        kernel_ops, c_all = _run_engine(model, a_all, offs, c_all, guard)
        self.assertEqual(kernel_ops, 1)
        self.assertTrue(torch.all(c_all[:guard] == 7.0))
        self.assertTrue(torch.all(c_all[guard + rows :] == 7.0))
        a, c = a_all[guard : guard + rows], c_all[guard : guard + rows]
        self.assertEqual(
            torch.count_nonzero(c[min(max(*offsets, 0), rows) :]).item(), 0
        )
        for start, end, group in row_groups:
            torch.testing.assert_close(
                c[start:end],
                a[start:end] @ model.w[group].detach(),
                rtol=1e-2,
                atol=1e-2,
            )

    def test_row_index_does_not_wrap_near_2_31_rows(self):
        # In int32 the first row of a tile at 2**31 rows wraps negative, passes the row
        # mask and is written in front of the output.
        import triton
        import triton.language as tl
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        tile_rows = _grouped_mm_kernel._tile_rows

        @triton.jit
        def rows_of(out_ptr, start, tile, first_tile, BLOCK_M: tl.constexpr):
            rows = tile_rows(start, tile, first_tile, BLOCK_M)
            tl.store(out_ptr + tl.arange(0, BLOCK_M), rows)

        out = torch.empty(128, dtype=torch.int64, device="cuda")
        rows_of[(1,)](out, 5, 2**31 // 128 + 1, 1, BLOCK_M=128)
        torch.testing.assert_close(out.cpu(), 2**31 + 5 + torch.arange(128))

    def test_weight_offset_does_not_wrap_for_a_wide_n(self):
        # In int32 a K lane times a wide N wraps negative and reads another group's
        # weight.
        import triton
        import triton.language as tl
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        weight_offsets = _grouped_mm_kernel._weight_offsets

        @triton.jit
        def offsets_of(out_ptr, group, K, N, BLOCK_K: tl.constexpr):
            ks = tl.arange(0, BLOCK_K)
            cols = tl.arange(0, 16)
            offsets = weight_offsets(group, ks, cols, K, N)
            tl.store(out_ptr + ks[:, None] * 16 + cols[None, :], offsets)

        k, n = 32, 69273672
        out = torch.empty(k, 16, dtype=torch.int64, device="cuda")
        # Group 2, since Triton compiles an argument equal to 1 as a constant.
        offsets_of[(1,)](out, 2, k, n, BLOCK_K=k)
        expected = 2 * k * n + torch.arange(k)[:, None] * n + torch.arange(16)
        torch.testing.assert_close(out.cpu(), expected)

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit,
        "Refit feature is not supported in Python 3.13 or higher",
    )
    def test_engine_cache_keeps_engines_of_both_converters(self):
        # Whether the kernel takes the op depends on the machine, for example on
        # cuda-python being installed. An engine cached while the kernel did not
        # build must not be refitted with the kernel's converter, which fails.
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        model = Experts(4, 64, 64, torch.float16).eval().cuda()
        offs = _offsets([10, 0, 90, 28])
        x = torch.randn(128, 64, dtype=torch.float16).cuda()
        _grouped_mm_kernel._compile_for.cache_clear()
        self.addCleanup(_grouped_mm_kernel._compile_for.cache_clear)

        def compile(cache_dir):
            return torch_tensorrt.compile(
                model,
                ir="dynamo",
                inputs=[x, offs],
                min_block_size=1,
                grouped_mm_kernel=True,
                immutable_weights=False,
                cache_built_engines=True,
                reuse_cached_engines=True,
                engine_cache_dir=cache_dir,
            )

        with tempfile.TemporaryDirectory() as cache_dir:
            with mock.patch.object(
                _grouped_mm_kernel, "_build", side_effect=RuntimeError("no kernel")
            ):
                compile(cache_dir)
            with _kernel_spy() as spy:
                compiled = compile(cache_dir)
            self.assertEqual(spy.call_count, 2)
            with torch.no_grad():
                torch.testing.assert_close(
                    compiled(x, offs), model(x, offs), rtol=1e-2, atol=1e-2
                )

    def test_offsets_need_no_alignment(self):
        # offs computed outside the engine can be a view that is not 16-byte aligned,
        # which PyTorch accepts. From 256 groups a vectorized load of it would fault
        # and leave the CUDA context unusable, so the run is in a fresh process.
        child = textwrap.dedent("""
            from unittest import mock

            import torch
            import torch_tensorrt
            from torch_tensorrt.dynamo.conversion import impl

            groups, rows = 256, 1024

            class GroupedMM(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w = torch.nn.Parameter(
                        torch.randn(groups, 64, 64, dtype=torch.bfloat16) * 0.05
                    )

                def forward(self, x, offs):
                    return torch.ops.aten._grouped_mm.default(x, self.w, offs)

            model = GroupedMM().eval().cuda()
            x = torch.randn(rows, 64, dtype=torch.bfloat16, device="cuda")
            counts = torch.full((groups,), rows // groups, dtype=torch.int32)
            buffer = torch.zeros(groups + 1, dtype=torch.int32, device="cuda")
            buffer[1:] = torch.cumsum(counts, 0).cuda()
            offs = buffer[1:]
            assert offs.data_ptr() % 16 == 4
            with mock.patch.object(
                impl.moe, "grouped_mm_kernel", wraps=impl.moe.grouped_mm_kernel
            ) as spy:
                compiled = torch_tensorrt.compile(
                    model,
                    ir="dynamo",
                    inputs=[x, offs],
                    min_block_size=1,
                    grouped_mm_kernel=True,
                )
            assert spy.call_count == 1
            with torch.no_grad():
                torch.testing.assert_close(
                    compiled(x, offs), model(x, offs), rtol=1e-2, atol=1e-2
                )
            """)
        subprocess.run([sys.executable, "-c", child], check=True)

    def test_misaligned_engine_input(self):
        # An engine input can be a view off a 16-byte boundary, and TensorRT may run
        # a reshape of it in place. The kernel reads it without vector loads, which
        # would fault and leave the CUDA context unusable, so the run is in a fresh
        # process. A matrix the engine computes keeps them.
        child = textwrap.dedent("""
            import sys
            from unittest import mock

            import torch
            import torch_tensorrt
            from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

            class Experts(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.up = torch.nn.Parameter(
                        torch.randn(4, 64, 128, dtype=torch.bfloat16) * 0.05
                    )
                    self.down = torch.nn.Parameter(
                        torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.05
                    )

                def forward(self, x, offs):
                    # A mixture-of-experts layer flattens its tokens first.
                    tokens = x.flatten(0, 1)
                    h = torch.ops.aten._grouped_mm.default(tokens, self.up, offs)
                    return torch.ops.aten._grouped_mm.default(h, self.down, offs)

            model = Experts().eval().cuda()
            offs = torch.tensor([32, 64, 96, 128], dtype=torch.int32, device="cuda")
            x = torch.randn(3 + 128 * 64, dtype=torch.bfloat16, device="cuda")[3:]
            x = x.view(2, 64, 64)
            assert x.data_ptr() % 16 == 6
            built = []
            compile_kernel = _grouped_mm_kernel._compile

            def spy(pointer, groups, k, n, aligned=_grouped_mm_kernel._ALIGNED):
                # The validator compiles every variant; record what the build uses.
                if sys._getframe(1).f_code.co_name == "_aot_impl":
                    built.append((k, aligned))
                return compile_kernel(pointer, groups, k, n, aligned)

            with mock.patch.object(_grouped_mm_kernel, "_compile", spy):
                compiled = torch_tensorrt.compile(
                    model,
                    ir="dynamo",
                    inputs=[x.clone(), offs],
                    min_block_size=1,
                    grouped_mm_kernel=True,
                )
            assert (64, ("b_ptr", "c_ptr")) in built, built
            assert all("a_ptr" in aligned for k, aligned in built if k == 128), built
            with torch.no_grad():
                # PyTorch itself raises for a matrix off a 16-byte boundary.
                torch.testing.assert_close(
                    compiled(x, offs), model(x.clone(), offs), rtol=1e-2, atol=1e-2
                )
            """)
        subprocess.run([sys.executable, "-c", child], check=True)

    def test_torch_compile(self):
        model = Experts(4, 64, 128, torch.bfloat16).eval().cuda()
        offs = _offsets([70, 0, 130, 100])
        x = torch.randn(300, 64, dtype=torch.bfloat16).cuda()
        with _kernel_spy() as spy, torch.no_grad():
            compiled = torch.compile(
                model,
                backend="tensorrt",
                dynamic=False,
                options={"min_block_size": 1, "grouped_mm_kernel": True},
            )
            torch.testing.assert_close(
                compiled(x, offs), model(x, offs), rtol=1e-2, atol=1e-2
            )
        torch._dynamo.reset()
        self.assertEqual(spy.call_count, 2)

    # x is an engine input, so the build uses the variant that does not align a_ptr.
    @parameterized.expand(
        [("every_variant", None), ("engine_input_variant", ("b_ptr", "c_ptr"))]
    )
    def test_compile_failure_falls_back(self, _, failing):
        # A kernel that does not build, for example under a new Triton or GPU,
        # declines the op, so the dense lowering keeps it in TensorRT. Each compile,
        # refit and engine conversion tries the kernel once, in case the failure was
        # temporary, and warns with its cause.
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        model = GroupedMM(4, 64, 64).eval().cuda()
        offs = _offsets([10, 0, 90, 28])
        x = torch.randn(128, 64, dtype=torch.bfloat16).cuda()
        _grouped_mm_kernel._compile_for.cache_clear()
        self.addCleanup(_grouped_mm_kernel._compile_for.cache_clear)
        build_kernel = _grouped_mm_kernel._build
        failures = []

        def build(pointer, groups, k, n, capability, aligned):
            if failing in (None, aligned):
                failures.append(aligned)
                raise RuntimeError("no kernel")
            return build_kernel(pointer, groups, k, n, capability, aligned)

        with (
            mock.patch.object(_grouped_mm_kernel, "_build", build),
            _kernel_spy() as spy,
            self.assertLogs(aten_ops_converters.__name__, level="WARNING") as logs,
        ):
            compiled = torch_tensorrt.compile(
                model,
                ir="dynamo",
                inputs=[x, offs],
                min_block_size=1,
                grouped_mm_kernel=True,
                pass_through_build_failures=True,
                immutable_weights=False,
            )
            program = torch.export.export(model, (x, offs))
            torch_tensorrt.dynamo.refit_module_weights(compiled, program, in_place=True)
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                program, arg_inputs=[x, offs], min_block_size=1, grouped_mm_kernel=True
            )
        spy.assert_not_called()
        self.assertEqual(len(failures), 3)
        warnings = [line for line in logs.output if "not used" in line]
        self.assertEqual(len(warnings), 3)
        self.assertIn("no kernel", warnings[0])
        self.assertTrue(
            any(name.startswith("_run_on_acc") for name, _ in compiled.named_children())
        )
        self.assertNotIn(torch.ops.aten._grouped_mm.default, _in_pytorch(compiled))
        with torch.no_grad():
            torch.testing.assert_close(
                compiled(x, offs), model(x, offs), rtol=1e-2, atol=1e-2
            )

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit,
        "Refit feature is not supported in Python 3.13 or higher",
    )
    def test_refit_with_another_converter_says_why(self):
        # The compile left the op to the dense lowering because the kernel did not
        # build; refit, where it builds, cannot put the weights into that engine.
        from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

        model = Experts(4, 64, 64, torch.float16).eval().cuda()
        offs = _offsets([10, 0, 90, 28])
        x = torch.randn(128, 64, dtype=torch.float16).cuda()
        _grouped_mm_kernel._compile_for.cache_clear()
        self.addCleanup(_grouped_mm_kernel._compile_for.cache_clear)
        with mock.patch.object(
            _grouped_mm_kernel, "_build", side_effect=RuntimeError("no kernel")
        ):
            compiled = torch_tensorrt.compile(
                model,
                ir="dynamo",
                inputs=[x, offs],
                min_block_size=1,
                grouped_mm_kernel=True,
                immutable_weights=False,
            )
        program = torch.export.export(model, (x, offs))
        with self.assertRaisesRegex(AssertionError, "converted differently"):
            torch_tensorrt.dynamo.refit_module_weights(compiled, program, in_place=True)

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit,
        "Refit feature is not supported in Python 3.13 or higher",
    )
    def test_refit_error_names_the_kernel_only_for_a_grouped_mm(self):
        from torch_tensorrt.dynamo import _refit

        model = torch.nn.Linear(16, 16).eval().cuda()
        x = torch.randn(4, 16).cuda()
        program = torch.export.export(model, (x,))
        compiled = torch_tensorrt.dynamo.compile(
            program,
            arg_inputs=[x],
            min_block_size=1,
            grouped_mm_kernel=True,
            immutable_weights=False,
        )
        with (
            mock.patch.object(_refit, "construct_refit_mapping", return_value={}),
            self.assertRaisesRegex(
                AssertionError, "not found in weight mapping"
            ) as raised,
        ):
            torch_tensorrt.dynamo.refit_module_weights(compiled, program, in_place=True)
        self.assertNotIn("grouped GEMM", str(raised.exception))

    def test_failed_plugin_registration_is_retried(self):
        # In a fresh process, since the plugin registers once per process.
        child = textwrap.dedent("""
            from unittest import mock

            import tensorrt.plugin as trtp
            from torch_tensorrt.dynamo.conversion.impl import _grouped_mm_kernel

            with mock.patch.object(trtp, "aot_impl", side_effect=RuntimeError("once")):
                try:
                    _grouped_mm_kernel.plugin()
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("the registration did not fail")
            _grouped_mm_kernel.plugin()
            """)
        subprocess.run([sys.executable, "-c", child], check=True)


if __name__ == "__main__":
    run_tests()
