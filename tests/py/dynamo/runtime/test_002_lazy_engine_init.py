# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
import importlib
import io
import os
import tempfile
import unittest

import torch
import torch_tensorrt
import torch_tensorrt as torchtrt
from torch.testing._internal.common_utils import TestCase
from torch_tensorrt.dynamo import CompilationSettings
from torch_tensorrt.dynamo.utils import (
    COSINE_THRESHOLD,
    cosine_similarity,
    get_model_device,
)
from torch_tensorrt.runtime import TorchTensorRTModule

from ..testing_utilities import convertible_gemm_dtype

assertions = unittest.TestCase()

if importlib.util.find_spec("torchvision"):
    import torchvision.models as models


def assert_close(outputs, ref_outputs):
    if type(outputs) not in (list, tuple):
        outputs = [outputs]

    if type(ref_outputs) not in (
        list,
        tuple,
        torch.return_types.max,
        torch.return_types.min,
    ):
        ref_outputs = [ref_outputs]

    for out, ref in zip(outputs, ref_outputs):
        if not isinstance(ref, torch.Tensor):
            if len(out.shape) == 0:
                ref = torch.tensor(ref)
            else:
                ref = torch.tensor([ref])
        ref = ref.cpu()  # to_dtype test has cases with gpu output
        # Near 1.0, one FP16 step is about 1e-3, so FP16 needs a wider tolerance.
        tolerance = 1e-02 if ref.dtype == torch.float16 else 1e-03
        torch.testing.assert_close(
            out.cpu(),
            ref.cpu(),
            rtol=tolerance,
            atol=tolerance,
            equal_nan=True,
            check_dtype=True,
        )


class TestLazyEngineInit(TestCase):
    def test_lazy_engine_init_py(self):
        class Test(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        # Prepare the input data
        input_data_0, input_data_1 = torch.randn((2, 4)), torch.randn((2, 4))

        # Create a model
        model = Test()
        exp_program = torch.export.export(model, (input_data_0, input_data_1))

        # Convert to TensorRT engine
        trt_engine_str = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                exp_program, inputs=(input_data_0, input_data_1)
            )
        )

        # Inference on TRT Engine
        trt_module = TorchTensorRTModule(
            trt_engine_str,
            ["a", "b"],
            ["output0"],
            settings=CompilationSettings(lazy_engine_init=True),
        )

        assertions.assertTrue(
            trt_module.engine is None,
            msg="Engine was proactively instantiated even though lazy engine loading was enabled",
        )

        with assertions.assertRaises(Exception):
            trt_output = trt_module(input_data_0, input_data_1).cpu()

        trt_module.setup_engine()
        assertions.assertTrue(trt_module.engine is not None, msg="Engine was not setup")

        trt_output = trt_module(input_data_0, input_data_1).cpu()

        # Inference on PyTorch model
        model_output = model(input_data_0, input_data_1)

        assert_close(trt_output, model_output)

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    def test_lazy_engine_init_py_cpu_offload(self):
        class Test(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn((2, 4)))

            def forward(self, x):
                return torch.add(self.w, x)

        # Prepare the input data
        input_data = torch.randn((2, 4)).cuda()

        # Create a model
        model = Test().cuda()
        exp_program = torch.export.export(model, (input_data,))

        # Convert to TensorRT engine
        trt_engine_str = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                exp_program,
                inputs=(input_data,),
                offload_module_to_cpu=True,
            )
        )
        assert get_model_device(model).type == "cpu"
        model.cuda()
        # Inference on TRT Engine
        trt_module = TorchTensorRTModule(
            trt_engine_str,
            ["x"],
            ["output0"],
            settings=CompilationSettings(lazy_engine_init=True),
        )

        assertions.assertTrue(
            trt_module.engine is None,
            msg="Engine was proactively instantiated even though lazy engine loading was enabled",
        )

        with assertions.assertRaises(Exception):
            trt_output = trt_module(input_data).cpu()

        trt_module.setup_engine()
        assertions.assertTrue(trt_module.engine is not None, msg="Engine was not setup")

        trt_output = trt_module(input_data).cpu()

        # Inference on PyTorch model

        model_output = model(input_data)

        assert_close(trt_output, model_output)

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    def test_lazy_engine_init_cpp(self):
        class Test(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        # Prepare the input data
        input_data_0, input_data_1 = torch.randn((2, 4)), torch.randn((2, 4))

        # Create a model
        model = Test()
        exp_program = torch.export.export(model, (input_data_0, input_data_1))

        # Convert to TensorRT engine
        trt_engine_str = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                exp_program, inputs=(input_data_0, input_data_1)
            )
        )

        # Inference on TRT Engine
        trt_module = TorchTensorRTModule(
            trt_engine_str,
            ["a", "b"],
            ["output0"],
            settings=CompilationSettings(lazy_engine_init=True),
        )

        assertions.assertTrue(
            trt_module.engine is None,
            msg="Engine was proactively instantiated even though lazy engine loading was enabled",
        )

        with assertions.assertRaises(Exception):
            trt_output = trt_module(
                input_data_0.to("cuda"), input_data_1.to("cuda")
            ).cpu()

        trt_module.setup_engine()
        assertions.assertTrue(trt_module.engine is not None, msg="Engine was not setup")

        trt_output = trt_module(input_data_0.to("cuda"), input_data_1.to("cuda")).cpu()

        # Inference on PyTorch model
        model_output = model(input_data_0, input_data_1)

        assert_close(trt_output, model_output)

    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"),
        "torchvision is not installed",
    )
    def test_lazy_engine_init_py_e2e(self):
        model = models.resnet18(pretrained=True).eval().to("cuda")
        input = torch.randn((1, 3, 224, 224)).to("cuda")

        compile_spec = {
            "inputs": [
                torchtrt.Input(
                    input.shape, dtype=torch.float, format=torch.contiguous_format
                )
            ],
            "device": torchtrt.Device("cuda:0"),
            "pass_through_build_failures": True,
            "optimization_level": 1,
            "min_block_size": 1,
            "ir": "dynamo",
            "lazy_engine_init": True,
            "cache_built_engines": False,
            "reuse_cached_engines": False,
        }

        trt_mod = torchtrt.compile(model, **compile_spec)
        cos_sim = cosine_similarity(model(input), trt_mod(input))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"Resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        # Clean up model env
        torch._dynamo.reset()

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"),
        "torchvision is not installed",
    )
    def test_lazy_engine_init_cpp_e2e(self):
        model = models.resnet18(pretrained=False).eval().to("cuda")
        input = torch.randn((1, 3, 224, 224)).to("cuda")

        compile_spec = {
            "inputs": [
                torchtrt.Input(
                    input.shape, dtype=torch.float, format=torch.contiguous_format
                )
            ],
            "device": torchtrt.Device("cuda:0"),
            "pass_through_build_failures": True,
            "optimization_level": 1,
            "min_block_size": 1,
            "ir": "dynamo",
            "lazy_engine_init": True,
            "cache_built_engines": False,
            "reuse_cached_engines": False,
        }

        trt_mod = torchtrt.compile(model, **compile_spec)
        cos_sim = cosine_similarity(model(input), trt_mod(input))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"Resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

        # Clean up model env
        torch._dynamo.reset()

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    @unittest.skipIf(
        not importlib.util.find_spec("torchvision"),
        "torchvision is not installed",
    )
    def test_lazy_engine_init_cpp_serialization(self):
        model = models.resnet18(pretrained=False).eval().to("cuda")
        input = torch.randn((1, 3, 224, 224)).to("cuda")

        compile_spec = {
            "inputs": [
                torchtrt.Input(
                    input.shape, dtype=torch.float, format=torch.contiguous_format
                )
            ],
            "device": torchtrt.Device("cuda:0"),
            "pass_through_build_failures": True,
            "optimization_level": 1,
            "min_block_size": 1,
            "ir": "dynamo",
            "lazy_engine_init": True,
            "cache_built_engines": False,
            "reuse_cached_engines": False,
        }

        trt_mod = torchtrt.compile(model, **compile_spec)

        with tempfile.TemporaryDirectory() as tmpdir:
            torch_tensorrt.save(
                trt_mod, os.path.join(tmpdir, "tmp_trt_mod.ep"), arg_inputs=(input,)
            )
            # Load from memory so archive readers cannot keep the temporary
            # file open and prevent its deletion on Windows.
            with open(os.path.join(tmpdir, "tmp_trt_mod.ep"), "rb") as f:
                buffer = io.BytesIO(f.read())
            new_trt_mod = torch.export.load(buffer)

        loaded_trt_mod = new_trt_mod.module()
        cos_sim = cosine_similarity(model(input), trt_mod(input))
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"Resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )
        # Clean up model env
        torch._dynamo.reset()

    def test_lazy_engine_init_py_hybrid_graph(self):
        class Test(torch.nn.Module):
            def forward(self, a, b):
                w = torch.add(a, b)
                x = 2 * b
                y = torch.sub(w, a)
                z = torch.add(y, x)
                return w, x, y, z

        # Prepare the input data
        input_data_0, input_data_1 = torch.randn((2, 4)).to("cuda"), torch.randn(
            (2, 4)
        ).to("cuda")

        # Create a model
        model = Test()
        exp_program = torch.export.export(model, (input_data_0, input_data_1))

        compile_spec = {
            "inputs": (input_data_0, input_data_1),
            "device": torchtrt.Device("cuda:0"),
            "pass_through_build_failures": True,
            "optimization_level": 1,
            "min_block_size": 1,
            "lazy_engine_init": True,
            "torch_executed_ops": {"torch.ops.aten.sub.Tensor"},
            "cache_built_engines": False,
            "reuse_cached_engines": False,
        }

        trt_mod = torchtrt.dynamo.compile(exp_program, **compile_spec)
        assert_close(
            trt_mod(input_data_0, input_data_1), model(input_data_0, input_data_1)
        )

        # Clean up model env
        torch._dynamo.reset()

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
        "Torch-TensorRT Runtime is not available",
    )
    def test_lazy_engine_init_cpp_hybrid_graph(self):
        class Test(torch.nn.Module):
            def forward(self, a, b):
                x = torch.add(a, b)
                y = torch.sub(x, 2 * b)
                z = torch.add(y, b)
                return z

        # Prepare the input data
        input_data_0, input_data_1 = torch.randn((2, 4)).to("cuda"), torch.randn(
            (2, 4)
        ).to("cuda")

        # Create a model
        model = Test()
        exp_program = torch.export.export(model, (input_data_0, input_data_1))

        compile_spec = {
            "inputs": (input_data_0, input_data_1),
            "device": torchtrt.Device("cuda:0"),
            "pass_through_build_failures": True,
            "optimization_level": 1,
            "min_block_size": 1,
            "lazy_engine_init": True,
            "torch_executed_ops": {"torch.ops.aten.sub.Tensor"},
            "cache_built_engines": False,
            "reuse_cached_engines": False,
        }

        trt_mod = torchtrt.dynamo.compile(exp_program, **compile_spec)
        assert_close(
            trt_mod(input_data_0, input_data_1), model(input_data_0, input_data_1)
        )

        # Clean up model env
        torch._dynamo.reset()

    def test_lazy_engine_init_require_full_compilation(self):
        """require_full_compilation converts a fully supported graph into one engine, without partitioning,
        and returns that engine's module."""
        dtype = convertible_gemm_dtype()
        model = (
            torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU())
            .eval()
            .cuda()
            .to(dtype)
        )
        x = torch.randn(4, 64, device="cuda", dtype=dtype)
        trt_mod = torchtrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=[x],
            min_block_size=1,
            require_full_compilation=True,
            lazy_engine_init=True,
        )
        assertions.assertIsInstance(trt_mod, TorchTensorRTModule)
        assertions.assertIsNotNone(trt_mod.engine)
        with torch.no_grad():
            assert_close(trt_mod(x), model(x))

    def test_lazy_engine_init_with_layer_info(self):
        """The debugger reads each engine's layers as soon as it is built, so that engine is set up then."""
        dtype = convertible_gemm_dtype()
        model = (
            torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU())
            .eval()
            .cuda()
            .to(dtype)
        )
        x = torch.randn(4, 64, device="cuda", dtype=dtype)
        with torchtrt.dynamo.Debugger(
            save_layer_info=True, logging_dir=tempfile.mkdtemp()
        ):
            trt_mod = torchtrt.dynamo.compile(
                torch.export.export(model, (x,)),
                arg_inputs=[x],
                min_block_size=1,
                lazy_engine_init=True,
                torch_executed_ops={"torch.ops.aten.relu.default"},
            )
        assertions.assertTrue(
            any(isinstance(m, TorchTensorRTModule) for m in trt_mod.modules())
        )
        with torch.no_grad():
            assert_close(trt_mod(x), model(x))
