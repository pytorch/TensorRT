# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import os
import subprocess
import sys
import textwrap
import unittest
from dataclasses import dataclass

import torch
import torch_tensorrt
from torch.testing._internal.common_utils import TestCase, run_tests

from ..testing_utilities import DECIMALS_OF_AGREEMENT

INPUT_SIZE = (3, 16, 16)
TRIALS = 5


@dataclass
class _GraphOutput:
    pair: tuple[torch.Tensor, torch.Tensor]
    y: torch.Tensor


torch.export.register_dataclass(_GraphOutput)


class _TensorDict(dict):
    # Registered as transformers' exporter registers its cache classes: the tensors
    # are the leaves and anything else goes into the context
    pass


def _flatten_tensor_dict(d):
    tensors = {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}
    others = {k: v for k, v in d.items() if k not in tensors}
    return list(tensors.values()), (list(tensors), others)


def _flatten_tensor_dict_with_keys(d):
    values, context = _flatten_tensor_dict(d)
    keyed = [(torch.utils._pytree.MappingKey(k), v) for k, v in zip(context[0], values)]
    return keyed, context


torch.utils._pytree.register_pytree_node(
    _TensorDict,
    _flatten_tensor_dict,
    lambda values, context: _TensorDict(zip(context[0], values), **context[1]),
    flatten_with_keys_fn=_flatten_tensor_dict_with_keys,
)


@torch.library.custom_op(
    "torchtrt_cudagraphs_test::accumulate_", mutates_args=("cache",)
)
def _accumulate_(cache: torch.Tensor, x: torch.Tensor) -> None:
    cache.add_(x)


@_accumulate_.register_fake
def _(cache, x):
    return None


@unittest.skipIf(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    "Torch-TensorRT runtime is not available",
)
class TestCudagraphsCPP(TestCase):
    def setUp(self):
        # Ensure a clean cudagraphs state regardless of prior test ordering
        torch_tensorrt.runtime.set_cudagraphs_mode(False)

    def tearDown(self):
        # Reset to default cuda graph mode after each test
        torch_tensorrt.runtime.set_cudagraphs_mode(False)

    def test_cudagraphs_on(self):
        torch_tensorrt.runtime.set_cudagraphs_mode(True)
        self.assertTrue(torch.ops.tensorrt.get_cudagraphs_mode())

    def test_cudagraphs_off(self):
        torch_tensorrt.runtime.set_cudagraphs_mode(False)
        self.assertFalse(torch.ops.tensorrt.get_cudagraphs_mode())

    def test_cudagraphs_context(self):
        class SampleModel(torch.nn.Module):
            def forward(self, input):
                return torch.ops.aten.abs.default(input)

        fx_graph = torch.fx.symbolic_trace(SampleModel())
        inputs = [torch.randn((2, 3), dtype=torch.float).cuda()]
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs,
            min_block_size=1,
        )
        with torch_tensorrt.runtime.enable_cudagraphs(optimized_model) as _:
            self.assertTrue(torch.ops.tensorrt.get_cudagraphs_mode())
        self.assertFalse(torch.ops.tensorrt.get_cudagraphs_mode())

    def test_engine_with_captured_graph_destroys_graph_first(self):
        if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx:
            self.skipTest(
                "On TensorRT-RTX the C++ runtime does not capture a CUDA graph of its own."
            )
        # A wrong teardown order can crash the process, so the engine is destroyed in a child.
        # The profiler records runtime calls but not the driver's module unloads, so the
        # first cudaFree, cudaFreeAsync or cudaStreamDestroy stands in for the start of
        # TensorRT's teardown.
        child = textwrap.dedent("""
            import gc
            import torch
            import torch_tensorrt
            from torch.profiler import ProfilerActivity, profile

            model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU()).eval().cuda()
            x = torch.randn(1, 3, 32, 32, device="cuda")
            trt_model = torch_tensorrt.compile(model, ir="dynamo", inputs=[x], min_block_size=1)
            torch_tensorrt.runtime.set_cudagraphs_mode(True)
            trt_model(x)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                del trt_model
                gc.collect()
                torch.cuda.synchronize()
            events = sorted(prof.events(), key=lambda e: e.time_range.start)
            print("CUDA_CALLS=" + ",".join(e.name for e in events))
            """)
        result = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        line = next(
            l for l in result.stdout.splitlines() if l.startswith("CUDA_CALLS=")
        )
        calls = line[len("CUDA_CALLS=") :].split(",")
        self.assertIn("cudaGraphExecDestroy", calls, msg=calls)
        teardown = [
            i
            for i, c in enumerate(calls)
            if c in ("cudaFree", "cudaFreeAsync", "cudaStreamDestroy")
        ]
        self.assertTrue(
            teardown, msg=f"no free or stream destroy was recorded: {calls}"
        )
        self.assertLess(
            calls.index("cudaGraphExecDestroy"),
            teardown[0],
            msg=f"the graph was destroyed after TensorRT started freeing: {calls}",
        )

    def test_dropping_execution_context_releases_captured_graph(self):
        if torch_tensorrt.ENABLED_FEATURES.tensorrt_rtx:
            self.skipTest(
                "On TensorRT-RTX the C++ runtime does not capture a CUDA graph of its own."
            )
        # Replaying a graph captured on a dropped context can crash, so this runs in a child process.
        # A stale replay does not always crash, so the child also checks that the drop itself
        # destroys the graph.
        child = textwrap.dedent("""
            import torch
            import torch_tensorrt
            from torch.profiler import ProfilerActivity, profile

            class Attention(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.qkv = torch.nn.Linear(64, 192)
                    self.out = torch.nn.Linear(64, 64)

                def forward(self, x):
                    q, k, v = self.qkv(x).unflatten(-1, (3, 4, 16)).permute(2, 0, 3, 1, 4)
                    y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                    return self.out(y.transpose(1, 2).flatten(2))

            model = Attention().eval().cuda()
            x = torch.randn(2, 128, 64, device="cuda")
            trt_model = torch_tensorrt.compile(model, ir="dynamo", inputs=[x], min_block_size=1)
            engines = [
                m
                for m in trt_model.modules()
                if isinstance(m, torch_tensorrt.runtime.TorchTensorRTModule)
            ]
            assert engines
            torch_tensorrt.runtime.set_cudagraphs_mode(True)
            with torch.no_grad():
                expected = model(x)
                for name, drop_context in (
                    ("disable_profiling", lambda m: m.disable_profiling()),
                    ("use_dynamically_allocated_resources", lambda m: m.use_dynamically_allocated_resources(True)),
                ):
                    trt_model(x)
                    trt_model(x)
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        for m in engines:
                            drop_context(m)
                    calls = [e.name for e in prof.events()]
                    assert "cudaGraphExecDestroy" in calls, f"{name} kept the graph: {calls}"
                    torch.testing.assert_close(trt_model(x), expected, rtol=1e-2, atol=1e-2)
            """)
        result = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_cudagraphs_whole_graph_kwargs_order_cpp(self):
        # A graph break puts the whole module under one CUDA graph. Keyword arguments
        # in another order than at export must still reach the right inputs
        class SampleModel(torch.nn.Module):
            def forward(self, x, y):
                return torch.relu((x + 2) * 0.5) - y

        model = SampleModel().eval().cuda()
        kwargs = {
            "x": torch.randn(*INPUT_SIZE).cuda(),
            "y": torch.randn(*INPUT_SIZE).cuda(),
        }
        optimized_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (), kwargs),
            arg_inputs=(),
            kwarg_inputs=kwargs,
            min_block_size=1,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for _ in range(TRIALS):
                x, y = torch.randn(*INPUT_SIZE).cuda(), torch.randn(*INPUT_SIZE).cuda()
                ref = model(x, y)
                torch.testing.assert_close(cudagraphs_module(y=y, x=x), ref)
                torch.testing.assert_close(cudagraphs_module(x, y), ref)
                torch.testing.assert_close(cudagraphs_module(x, y=y), ref)

        torch._dynamo.reset()

    def test_cudagraphs_enabled_inference_cpp(self):
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                return torch.softmax((x + 2) * 7, dim=0)

        inputs = [torch.randn(*INPUT_SIZE).cuda() for _ in range(TRIALS)]
        fx_graph = torch.fx.symbolic_trace(SampleModel())

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs[0],
            min_block_size=1,
            pass_through_build_failures=True,
        )

        result_samples = []
        torch_results_samples = []
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for i in inputs:
                result_samples.append(cudagraphs_module(i).detach().cpu())
                torch_results_samples.append(fx_graph(i).detach().cpu())

        for i, (optimized_model_results, torch_model_results) in enumerate(
            zip(result_samples, torch_results_samples)
        ):
            max_diff = float(
                torch.max(torch.abs(optimized_model_results - torch_model_results))
            )
            self.assertAlmostEqual(
                max_diff,
                0,
                DECIMALS_OF_AGREEMENT,
                msg=f"CUDA Graph C++ TRT outputs don't match with the original model. (trial: {i})",
            )

        torch._dynamo.reset()

    def test_cudagraphs_enabled_inference_cpp_cpu_offload(self):
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                return torch.softmax((x + 2) * 7, dim=0)

        inputs = [torch.randn(*INPUT_SIZE).cuda() for _ in range(TRIALS)]
        fx_graph = torch.fx.symbolic_trace(SampleModel())

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs[0],
            min_block_size=1,
            pass_through_build_failures=True,
            offload_module_to_cpu=True,
        )
        optimized_model.cuda()

        result_samples = []
        torch_results_samples = []
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for i in inputs:
                result_samples.append(cudagraphs_module(i).detach().cpu())
                torch_results_samples.append(fx_graph(i).detach().cpu())

        for i, (optimized_model_results, torch_model_results) in enumerate(
            zip(result_samples, torch_results_samples)
        ):
            max_diff = float(
                torch.max(torch.abs(optimized_model_results - torch_model_results))
            )
            self.assertAlmostEqual(
                max_diff,
                0,
                DECIMALS_OF_AGREEMENT,
                msg=f"CUDA Graph C++ TRT outputs don't match with the original model. (trial: {i})",
            )

        torch._dynamo.reset()

    def test_cudagraphs_enabled_fallback_inference_cpp(self):
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                return torch.relu((x + 2) * 0.5)

        inputs = [torch.randn(*INPUT_SIZE).cuda() for _ in range(TRIALS)]
        fx_graph = torch.fx.symbolic_trace(SampleModel())

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs[0],
            min_block_size=1,
            pass_through_build_failures=True,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )

        result_samples = []
        torch_results_samples = []
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for i in inputs:
                result_samples.append(cudagraphs_module(i).detach().cpu())
                torch_results_samples.append(fx_graph(i).detach().cpu())

        for i, (optimized_model_results, torch_model_results) in enumerate(
            zip(result_samples, torch_results_samples)
        ):
            max_diff = float(
                torch.max(torch.abs(optimized_model_results - torch_model_results))
            )
            self.assertAlmostEqual(
                max_diff,
                0,
                DECIMALS_OF_AGREEMENT,
                msg=f"CUDA Graph Python TRT outputs don't match with the original model. (trial: {i})",
            )

        torch._dynamo.reset()

    def test_cudagraphs_enabled_fallback_inference_cpp_cpu_offload(self):
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                return torch.relu((x + 2) * 0.5)

        inputs = [torch.randn(*INPUT_SIZE).cuda() for _ in range(TRIALS)]
        fx_graph = torch.fx.symbolic_trace(SampleModel())

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs[0],
            min_block_size=1,
            pass_through_build_failures=True,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
            offload_module_to_cpu=True,
        )
        optimized_model.cuda()

        result_samples = []
        torch_results_samples = []
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for i in inputs:
                result_samples.append(cudagraphs_module(i).detach().cpu())
                torch_results_samples.append(fx_graph(i).detach().cpu())

        for i, (optimized_model_results, torch_model_results) in enumerate(
            zip(result_samples, torch_results_samples)
        ):
            max_diff = float(
                torch.max(torch.abs(optimized_model_results - torch_model_results))
            )
            self.assertAlmostEqual(
                max_diff,
                0,
                DECIMALS_OF_AGREEMENT,
                msg=f"CUDA Graph Python TRT outputs don't match with the original model. (trial: {i})",
            )

        torch._dynamo.reset()

    def test_cudagraphs_whole_graph_nested_outputs_cpp(self):
        # A graph break puts the whole module under one CUDA graph. Its outputs must
        # keep their structure, as an exported Hugging Face model's ModelOutput does
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                y = torch.relu((x + 2) * 0.5)
                return _GraphOutput((y + 1, y - 1), y)

        model = SampleModel().eval().cuda()
        x = torch.randn(*INPUT_SIZE).cuda()
        optimized_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=(x,),
            min_block_size=1,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            from torch.utils._pytree import tree_flatten, tree_map

            out = cudagraphs_module(x)
            ref = model(x)
            leaves, spec = tree_flatten(out)
            ref_leaves, ref_spec = tree_flatten(ref)
            self.assertIsInstance(out, _GraphOutput)
            self.assertEqual(spec, ref_spec)
            torch.testing.assert_close(leaves, ref_leaves)
            snapshot = tree_map(torch.clone, out)
            cudagraphs_module(torch.randn_like(x))
            torch.testing.assert_close(tree_flatten(out)[0], tree_flatten(snapshot)[0])

        torch._dynamo.reset()

    def test_cudagraphs_whole_graph_custom_pytree_input_cpp(self):
        # Warm-up rebuilds the inputs from the input spec, which here includes a
        # container whose pytree leaves can only be tensors
        class SampleModel(torch.nn.Module):
            def forward(self, x, cache):
                return torch.relu((x + cache["key"]) * 0.5) + cache["value"]

        def make_inputs():
            k, v = torch.randn(*INPUT_SIZE).cuda(), torch.randn(*INPUT_SIZE).cuda()
            return torch.randn(*INPUT_SIZE).cuda(), _TensorDict(key=k, value=v)

        model = SampleModel().eval().cuda()
        inputs = make_inputs()
        optimized_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, inputs),
            arg_inputs=inputs,
            min_block_size=1,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for _ in range(TRIALS):
                inputs = make_inputs()
                torch.testing.assert_close(cudagraphs_module(*inputs), model(*inputs))

        torch._dynamo.reset()

    def test_cudagraphs_whole_graph_input_updated_in_place_cpp(self):
        # The op without a converter puts the module under one CUDA graph. Its write
        # to the cache must land in the caller's tensor at every replay
        class SampleModel(torch.nn.Module):
            def forward(self, x, cache):
                torch.ops.torchtrt_cudagraphs_test.accumulate_(cache, x)
                return torch.relu(cache * 0.5)

        model = SampleModel().eval().cuda()
        x = torch.randn(*INPUT_SIZE).cuda()
        optimized_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x, torch.zeros(*INPUT_SIZE).cuda())),
            arg_inputs=(x, torch.zeros(*INPUT_SIZE).cuda()),
            min_block_size=1,
        )
        cache, expected = (
            torch.zeros(*INPUT_SIZE).cuda(),
            torch.zeros(*INPUT_SIZE).cuda(),
        )
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for _ in range(TRIALS):
                x = torch.randn(*INPUT_SIZE).cuda()
                out = cudagraphs_module(x, cache)
                torch.testing.assert_close(out, model(x, expected))
                torch.testing.assert_close(cache, expected)

        torch._dynamo.reset()

    @unittest.skipIf(
        os.environ.get("CI_BUILD") == "1",
        "Skipping test due to CI resource constraints",
    )
    def test_cudagraphs_recapture_cpp(self):
        class SampleModel(torch.nn.Module):
            def forward(self, x):
                return torch.relu((x + 2) * 0.5)

        inputs = [
            TRIALS * [torch.randn(*(2 * (i + 1), 2 * (i + 1))).cuda()]
            for i in range(TRIALS)
        ]
        inputs = list(itertools.chain.from_iterable(inputs))
        fx_graph = torch.fx.symbolic_trace(SampleModel())

        # Validate that the results between Torch and Torch-TRT are similar
        optimized_model = torch_tensorrt.compile(
            fx_graph,
            "torch_compile",
            inputs[0],
            min_block_size=1,
            pass_through_build_failures=True,
            torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        )

        result_samples = []
        torch_results_samples = []
        with torch_tensorrt.runtime.enable_cudagraphs(
            optimized_model
        ) as cudagraphs_module:
            for i in inputs:
                result_samples.append(cudagraphs_module(i).detach().cpu())
                torch_results_samples.append(fx_graph(i).detach().cpu())

        for i, (optimized_model_results, torch_model_results) in enumerate(
            zip(result_samples, torch_results_samples)
        ):
            max_diff = float(
                torch.max(torch.abs(optimized_model_results - torch_model_results))
            )
            self.assertAlmostEqual(
                max_diff,
                0,
                DECIMALS_OF_AGREEMENT,
                msg=f"CUDA Graph Python TRT outputs don't match with the original model. (trial: {i})",
            )


if __name__ == "__main__":
    run_tests()
