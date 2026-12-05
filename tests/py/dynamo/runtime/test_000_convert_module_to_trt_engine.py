# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import pytest
import torch
import torch_tensorrt
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.dynamo.utils import COSINE_THRESHOLD, cosine_similarity

pytestmark = [pytest.mark.trt_api]


class TestConvertModuleToTrtEngine(unittest.TestCase):
    def test_convert_module(self):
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
        py_trt_module = TorchTensorRTModule(trt_engine_str, ["a", "b"], ["output0"])
        trt_output = py_trt_module(input_data_0, input_data_1).cpu()

        # Inference on PyTorch model
        model_output = model(input_data_0, input_data_1)

        cos_sim = cosine_similarity(model_output, trt_output)
        self.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    def test_dynamic_batch_from_one(self):
        # Export records Dim(min=1) as min=2, but this engine takes the Input range as
        # given, so batch 1 runs and nothing should warn that the minimum becomes 2.
        class Test(torch.nn.Module):
            def forward(self, x):
                return x * 2 + 1

        model = Test().eval().cuda()
        x = torch.randn(4, 3).cuda()
        exp_program = torch.export.export(
            model, (x,), dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=8)},)
        )
        with self.assertLogs("torch_tensorrt.dynamo._compiler", "INFO") as logs:
            trt_engine_str = (
                torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                    exp_program,
                    inputs=[
                        torch_tensorrt.Input(
                            min_shape=(1, 3), opt_shape=(4, 3), max_shape=(8, 3)
                        )
                    ],
                    min_block_size=1,
                )
            )
        self.assertFalse(any("min will be 2" in line for line in logs.output))
        py_trt_module = TorchTensorRTModule(trt_engine_str, ["x"], ["output0"])
        torch.testing.assert_close(py_trt_module(x[:1]), model(x[:1]))

    def test_input_range_past_export(self):
        # This engine takes the Input range as given, so it runs sizes outside the
        # exported range. The warning must not say that it cannot.
        class Test(torch.nn.Module):
            def forward(self, x):
                return x * 2 + 1

        model = Test().eval().cuda()
        x = torch.randn(16, 3).cuda()
        exp_program = torch.export.export(
            model,
            (x[:4],),
            dynamic_shapes=({0: torch.export.Dim("batch", min=4, max=8)},),
        )
        with self.assertLogs("torch_tensorrt.dynamo._compiler", "WARNING") as logs:
            trt_engine_str = (
                torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                    exp_program,
                    inputs=[
                        torch_tensorrt.Input(
                            min_shape=(2, 3), opt_shape=(4, 3), max_shape=(16, 3)
                        )
                    ],
                    min_block_size=1,
                )
            )
        self.assertTrue(
            any("exported for this range only" in line for line in logs.output)
        )
        self.assertFalse(any("cannot accept" in line for line in logs.output))
        py_trt_module = TorchTensorRTModule(trt_engine_str, ["x"], ["output0"])
        for batch in (2, 16):
            torch.testing.assert_close(py_trt_module(x[:batch]), model(x[:batch]))


if __name__ == "__main__":
    unittest.main()
