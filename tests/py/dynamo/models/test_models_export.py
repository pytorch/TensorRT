# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
import copy
import importlib
import platform
import unittest
from importlib import metadata

import pytest
import torch
import torch_tensorrt as torchtrt
from torch_tensorrt._utils import is_tensorrt_rtx_version_supported
from torch_tensorrt.dynamo.utils import COSINE_THRESHOLD, cosine_similarity

from ..quantization_utils import quantization_available

if importlib.util.find_spec("torchvision"):
    import torchvision.models as models

if importlib.util.find_spec("timm"):
    import timm

assertions = unittest.TestCase()


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"), "torchvision not installed"
)
def test_resnet18(ir):
    model = models.resnet18(pretrained=True).eval().to("cuda")
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "device": torchtrt.Device("cuda:0"),
        "ir": ir,
        "pass_through_build_failures": True,
        "optimization_level": 1,
        "min_block_size": 8,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    trt_mod = torchtrt.compile(model, **compile_spec)
    cos_sim = cosine_similarity(model(input), trt_mod(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"Resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    not importlib.util.find_spec("torchvision"), "torchvision not installed"
)
@pytest.mark.unit
def test_mobilenet_v2(ir):
    model = models.mobilenet_v2(pretrained=True).eval().to("cuda")
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "device": torchtrt.Device("cuda:0"),
        "ir": ir,
        "pass_through_build_failures": True,
        "optimization_level": 1,
        "min_block_size": 8,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    trt_mod = torchtrt.compile(model, **compile_spec)
    cos_sim = cosine_similarity(model(input), trt_mod(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"Mobilenet v2 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    # Clean up model env
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("timm") or not importlib.util.find_spec("torchvision"),
    "timm or torchvision not installed",
)
def test_efficientnet_b0(ir):
    model = timm.create_model("efficientnet_b0", pretrained=True).eval().to("cuda")
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "device": torchtrt.Device("cuda:0"),
        "ir": ir,
        "pass_through_build_failures": True,
        "optimization_level": 1,
        "min_block_size": 8,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    trt_mod = torchtrt.compile(model, **compile_spec)
    cos_sim = cosine_similarity(model(input), trt_mod(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"EfficientNet-B0 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    # Clean up model env
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("transformers"),
    "transformers is required to run this test",
)
def test_bert_base_uncased(ir):
    from transformers import BertModel

    model = (
        BertModel.from_pretrained("bert-base-uncased", return_dict=False).cuda().eval()
    )
    input = torch.randint(0, 2, (1, 14), dtype=torch.int32).to("cuda")
    input2 = torch.randint(0, 2, (1, 14), dtype=torch.int32).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape,
                dtype=input.dtype,
                format=torch.contiguous_format,
            ),
            torchtrt.Input(
                input.shape,
                dtype=input.dtype,
                format=torch.contiguous_format,
            ),
        ],
        "device": torchtrt.Device("cuda:0"),
        "truncate_double": True,
        "ir": ir,
        "min_block_size": 10,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
        "attn_bias_is_causal": False,  # BERT uses bidirectional self-attention instead of causal
    }
    trt_mod = torchtrt.compile(model, **compile_spec)
    model_outputs = model(input, input2)
    trt_model_outputs = trt_mod(input, input2)
    assertions.assertTrue(
        len(model_outputs) == len(trt_model_outputs),
        msg=f"Number of outputs for BERT model compilation is different with Pytorch {len(model_outputs)} and TensorRT {len(trt_model_outputs)}. Please check the compilation.",
    )

    for index in range(len(model_outputs)):
        out, trt_out = model_outputs[index], trt_model_outputs[index]
        cos_sim = cosine_similarity(out, trt_out)
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"HF BERT base-uncased TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    not importlib.util.find_spec("torchvision"), "torchvision not installed"
)
@pytest.mark.unit
def test_resnet18_half(ir):
    model = models.resnet18(pretrained=True).eval().to("cuda").half()
    input = torch.randn((1, 3, 224, 224)).to("cuda").half()

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.half, format=torch.contiguous_format
            )
        ],
        "device": torchtrt.Device("cuda:0"),
        "ir": ir,
        "pass_through_build_failures": True,
        "optimization_level": 1,
        "min_block_size": 8,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    trt_mod = torchtrt.compile(model, **compile_spec)
    cos_sim = cosine_similarity(model(input), trt_mod(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"Resnet18 Half TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    torch.cuda.get_device_capability() < (10, 0),
    "FP4 quantization requires compute capability 10.0 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@pytest.mark.unit
def test_base_fp4_dynamic_shapes(ir):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    dtype = torch.float16

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super(SimpleNetwork, self).__init__()
            self.linear1 = torch.nn.Linear(
                in_features=64, out_features=32, bias=True, dtype=dtype
            )

        def forward(self, x):
            x = self.linear1(x)
            return x

    def calibrate_loop(model):
        """Simple calibration function for testing."""
        model(dummy_inputs)

    BATCH_SIZE = torch.export.Dim("BATCH_SIZE", min=16, max=128)
    batch_size = 64
    dummy_inputs = torch.ones(batch_size, 64, dtype=dtype).cuda()

    model = SimpleNetwork().eval().cuda()

    quant_cfg = mtq.NVFP4_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)
    # model has qdq nodes at this point
    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(
                model, (dummy_inputs,), strict=False, dynamic_shapes=({0: BATCH_SIZE},)
            )

            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[dummy_inputs],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            batch_size = 128
            input_tensor = torch.ones(batch_size, 64, dtype=dtype).cuda()
            expected_output = model(input_tensor)
            outputs_trt = trt_model(input_tensor)
            abs_diff = torch.abs(expected_output - outputs_trt)
            print(f"max/mean abs_diff: {abs_diff.max().item()=} {abs_diff.mean()=}")
            assert torch.allclose(expected_output, outputs_trt, rtol=0.3, atol=0.3)


@unittest.skipIf(
    torch.cuda.get_device_capability() < (10, 0),
    "FP4 quantization requires compute capability 10.0 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@pytest.mark.unit
def test_base_fp4_static_shapes(ir):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    dtype = torch.float16

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super(SimpleNetwork, self).__init__()
            self.linear1 = torch.nn.Linear(
                in_features=64, out_features=32, bias=True, dtype=dtype
            )

        def forward(self, x):
            x = self.linear1(x)
            return x

    def calibrate_loop(model):
        """Simple calibration function for testing."""
        model(input_tensor)

    input_tensor = torch.randn(128, 64, dtype=dtype).cuda()

    model = SimpleNetwork().eval().cuda()
    quant_cfg = mtq.NVFP4_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)
    # model has qdq nodes at this point
    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            from torch.fx import passes

            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            expected_output = model(input_tensor)
            outputs_trt = trt_model(input_tensor)
            abs_diff = torch.abs(expected_output - outputs_trt)
            print(f"max/mean abs_diff: {abs_diff.max().item()=} {abs_diff.mean()=}")
            assert torch.allclose(expected_output, outputs_trt, rtol=0.3, atol=0.3)


@unittest.skipIf(
    torch.cuda.get_device_capability() < (10, 0),
    "FP4 quantization requires compute capability 10.0 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@pytest.mark.unit
def test_nvfp4_nd_input_quantizer(ir):
    """Regression test for #4201: dynamic_block_quantize must handle N-D (>3D)
    input tensors that arise when a reshape precedes the input_quantizer."""
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    dtype = torch.float16

    class PatchEmbedLike(torch.nn.Module):
        """Mimics the reshape->linear pattern from Qwen3-VL patch_embed.proj
        that triggered the original crash: input is reshaped to 5-D before
        the FP4 input_quantizer fires."""

        def __init__(self) -> None:
            super().__init__()
            # kernel decomposition: (C, kH, kW) -> embed_dim
            self.proj = torch.nn.Linear(
                in_features=3 * 2 * 16,  # C * kH * kW = 96
                out_features=32,
                bias=False,
                dtype=dtype,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N, 3, 2, 16) — already 4-D from an upstream reshape
            x = x.reshape(x.shape[0], -1)  # (N, 96)
            return self.proj(x)

    def calibrate_loop(model: torch.nn.Module) -> None:
        model(input_tensor)

    # 4-D input: (batch, C, kH, kW) where C*kH*kW must be divisible by
    # the FP4 block size (16).
    input_tensor = torch.randn(64, 3, 2, 16, dtype=dtype).cuda()
    model = PatchEmbedLike().eval().cuda()

    quant_cfg = mtq.NVFP4_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            expected = model(input_tensor)
            outputs_trt = trt_model(input_tensor)
            abs_diff = torch.abs(expected - outputs_trt)
            assert torch.allclose(
                expected, outputs_trt, rtol=0.3, atol=0.3
            ), f"max abs diff: {abs_diff.max().item()}"


@unittest.skipIf(
    torch.cuda.get_device_capability() < (8, 9),
    "FP8 quantization requires compute capability 8.9 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@pytest.mark.unit
def test_fp8_and_input_quantizer(ir):
    """FP8 analogue of ``test_fp4_and_input_quantizer``: the input_quantizer must
    handle N-D (>3D) input tensors flowing through a reshape into a Linear."""
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    dtype = torch.float16

    class PatchEmbedLike(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(
                in_features=3 * 2 * 16,
                out_features=32,
                bias=False,
                dtype=dtype,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N, 3, 2, 16) — 4-D from an upstream reshape
            x = x.reshape(x.shape[0], -1)
            return self.proj(x)

    def calibrate_loop(model: torch.nn.Module) -> None:
        model(input_tensor)

    input_tensor = torch.randn(64, 3, 2, 16, dtype=dtype).cuda()
    model = PatchEmbedLike().eval().cuda()

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=calibrate_loop)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            expected = model(input_tensor)
            outputs_trt = trt_model(input_tensor)
            abs_diff = torch.abs(expected - outputs_trt)
            assert torch.allclose(
                expected, outputs_trt, rtol=5e-2, atol=5e-2
            ), f"max abs diff: {abs_diff.max().item()}"


@unittest.skipIf(
    torch.cuda.get_device_capability() < (8, 9),
    "FP8 quantization requires compute capability 8.9 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@pytest.mark.unit
def test_base_fp8(ir):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super(SimpleNetwork, self).__init__()
            self.linear1 = torch.nn.Linear(in_features=10, out_features=5)
            self.linear2 = torch.nn.Linear(in_features=5, out_features=1)

        def forward(self, x):
            x = self.linear1(x)
            x = torch.nn.ReLU()(x)
            x = self.linear2(x)
            return x

    def calibrate_loop(model):
        """Simple calibration function for testing."""
        model(input_tensor)

    input_tensor = torch.randn(1, 10).cuda()
    model = SimpleNetwork().eval().cuda()
    quant_cfg = mtq.FP8_DEFAULT_CFG

    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)
    # model has FP8 qdq nodes at this point
    output_pyt = model(input_tensor)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            outputs_trt = trt_model(input_tensor)
            assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "quant, dtype, calib_value, dynamic_amax, run_input",
    [
        ("fp8", torch.float32, 0.0, False, "random"),
        ("int8", torch.float32, 0.0, False, "random"),
        ("fp8", torch.float32, 0.0, True, "zeros"),
        ("fp8", torch.float32, 0.0, True, "random"),
        ("fp8", torch.float16, 1e-5, False, "tiny"),
        ("fp8", torch.float16, 0.0, True, "tiny"),
    ],
    ids=[
        "fp8",
        "int8",
        "fp8_dynamic_amax",
        "fp8_dynamic_amax_random_input",
        "fp8_fp16_tiny_amax",
        "fp8_fp16_dynamic_tiny_amax",
    ],
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
def test_zero_amax(ir, quant, dtype, calib_value, dynamic_amax, run_input):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    if quant == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 quantization requires compute capability 8.9 or later")
    # Some results sit close to the tolerance, so fix the random data.
    torch.manual_seed(0)

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(in_features=10, out_features=5)
            self.linear2 = torch.nn.Linear(in_features=10, out_features=5)

        def forward(self, x, y):
            return self.linear1(x) + self.linear2(y)

    x = torch.randn(2, 10, dtype=dtype).cuda()
    # The input quantizer of linear2 sees only this value, so its amax is 0 or tiny.
    calib = torch.full((2, 10), calib_value, dtype=dtype).cuda()
    model = SimpleNetwork().eval().cuda().to(dtype)
    quant_cfg = mtq.INT8_DEFAULT_CFG if quant == "int8" else mtq.FP8_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=lambda model: model(x, calib))
    if dynamic_amax:
        # Without a calibrated amax, the engine computes it from the input.
        model.linear2.input_quantizer.reset_amax()
    if run_input == "random":
        y = torch.randn(2, 10, dtype=dtype).cuda()
    else:
        y = torch.zeros(2, 10, dtype=dtype).cuda()
        if run_input == "tiny":
            # In FP16, a scale that rounds to 0 turns the zeros into NaN.
            y[:, 0] = 1e-5
    output_pyt = model(x, y)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (x, calib), strict=False)
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[x, calib],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            outputs_trt = trt_model(x, y)
            assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
def test_base_int8(ir, dtype):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super(SimpleNetwork, self).__init__()
            self.linear1 = torch.nn.Linear(in_features=10, out_features=5)
            self.linear2 = torch.nn.Linear(in_features=5, out_features=1)

        def forward(self, x):
            x = self.linear1(x)
            x = torch.nn.ReLU()(x)
            x = self.linear2(x)
            return x

    def calibrate_loop(model):
        """Simple calibration function for testing."""
        model(input_tensor)

    input_tensor = torch.randn(1, 10).cuda().to(dtype)
    model = SimpleNetwork().eval().cuda().to(dtype)
    quant_cfg = mtq.INT8_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)
    # model has INT8 qdq nodes at this point
    output_pyt = model(input_tensor)
    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            with torchtrt.logging.debug():
                trt_model = torchtrt.dynamo.compile(
                    exp_program,
                    inputs=[input_tensor],
                    min_block_size=1,
                    cache_built_engines=False,
                    reuse_cached_engines=False,
                    truncate_double=True,
                )
            outputs_trt = trt_model(input_tensor)
            assert output_pyt.dtype == outputs_trt.dtype
            assert outputs_trt.dtype == dtype
            assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@unittest.skipIf(
    # RTX only supports INT8 weights-only quantization, not the activations+weights
    # default. The prior workaround that disabled ``*input_quantizer`` via
    # ``INT8_DEFAULT_CFG["quant_cfg"]["*input_quantizer"]`` broke when modelopt
    # changed ``quant_cfg`` to a list rather than a dict of glob → config; rather
    # than re-deriving the right schema for RTX, skip the test there.
    torchtrt.ENABLED_FEATURES.tensorrt_rtx,
    "INT8 default (weights + activations) quantization is not supported on TensorRT-RTX",
)
def test_base_int8_dynamic_shape(ir, dtype):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    class SimpleNetwork(torch.nn.Module):
        def __init__(self):
            super(SimpleNetwork, self).__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3)
            self.linear = torch.nn.Linear(222, 222)

        def forward(self, x):
            return self.linear(self.conv(x))

    def calibrate_loop(model):
        """Simple calibration function for testing."""
        model(input_tensor)

    BATCH_SIZE = torch.export.Dim("BATCH_SIZE", min=2, max=16)
    batch_size = 8
    input_tensor = torch.randn(batch_size, 3, 224, 224, dtype=dtype).cuda()
    model = SimpleNetwork().eval().cuda().to(dtype)

    quant_cfg = mtq.INT8_DEFAULT_CFG
    mtq.quantize(model, quant_cfg, forward_loop=calibrate_loop)

    # model has INT8 qdq nodes at this point
    output_pyt = model(input_tensor)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(
                model, (input_tensor,), strict=False, dynamic_shapes=({0: BATCH_SIZE},)
            )
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
                truncate_double=True,
            )
            outputs_trt = trt_model(input_tensor)
            assert torch.allclose(output_pyt, outputs_trt, rtol=5e-2, atol=5e-2)


# TensorRT-RTX cannot build an INT4 dequantize into a matmul on Turing (SM 7.5).
_skip_int4_on_trt_rtx_turing = unittest.skipIf(
    torchtrt.ENABLED_FEATURES.tensorrt_rtx
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (7, 5),
    "INT4 dequantize into a matmul is not supported on TensorRT-RTX for Turing (SM 7.5)",
)


def _pytorch_ops(trt_model):
    return [
        node.target
        for name, submodule in trt_model.named_children()
        if name.startswith("_run_on_gpu")
        for node in submodule.graph.nodes
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "dtype, in_features",
    [(torch.float16, 1024), (torch.bfloat16, 1024), (torch.bfloat16, 1000)],
)
@unittest.skipIf(
    not importlib.util.find_spec("modelopt") or not hasattr(torch.jit, "script"),
    "ModelOpt is required to run this test, and it needs torch.jit.script",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@_skip_int4_on_trt_rtx_turing
def test_int4_blockwise_weight_only(ir, dtype, in_features):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    # Wide, so that the kernels in the engines are small next to the weights.
    model = torch.nn.Linear(in_features, 2048).eval().cuda().to(dtype)
    # A block of zeros has an amax of 0.
    model.weight.data[:, :128] = 0
    dense_model = copy.deepcopy(model)
    input_tensor = torch.randn(4, in_features, dtype=dtype).cuda()
    mtq.quantize(
        model,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        forward_loop=lambda model: model(input_tensor),
    )
    output_pyt = model(input_tensor)

    with torch.no_grad():
        with export_torch_mode():
            exp_program = torch.export.export(model, (input_tensor,), strict=False)
            trt_model = torchtrt.dynamo.compile(
                exp_program,
                inputs=[input_tensor],
                min_block_size=1,
                cache_built_engines=False,
                reuse_cached_engines=False,
            )
            outputs_trt = trt_model(input_tensor)
    assert torch.ops.tensorrt.quantize_op.default not in _pytorch_ops(trt_model)
    assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=1e-2)

    # The engine keeps the weights in 4 bits, so it is smaller than the engine of the
    # unquantized layer by more than half the size of the 16-bit weights.
    with torch.no_grad():
        dense_trt_model = torchtrt.dynamo.compile(
            torch.export.export(dense_model, (input_tensor,), strict=False),
            inputs=[input_tensor],
            min_block_size=1,
            cache_built_engines=False,
            reuse_cached_engines=False,
        )
    engine_size = len(trt_model._run_on_acc_0.serialized_engine)
    dense_engine_size = len(dense_trt_model._run_on_acc_0.serialized_engine)
    weight_size = model.weight.numel() * dtype.itemsize
    assert engine_size < dense_engine_size - weight_size / 2


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("modelopt") or not hasattr(torch.jit, "script"),
    "ModelOpt is required to run this test, and it needs torch.jit.script",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
@_skip_int4_on_trt_rtx_turing
def test_int4_blockwise_weight_only_refittable(ir):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode
    from torch_tensorrt.dynamo import refit_module_weights

    input_tensor = torch.randn(4, 1024, dtype=torch.bfloat16).cuda()

    def quantized_linear():
        model = torch.nn.Linear(1024, 512).eval().cuda().to(torch.bfloat16)
        mtq.quantize(
            model,
            mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
            forward_loop=lambda model: model(input_tensor),
        )
        return model

    model = quantized_linear()
    output_pyt = model(input_tensor)
    with torch.no_grad(), export_torch_mode():
        exp_program = torch.export.export(model, (input_tensor,), strict=False)
        trt_model = torchtrt.dynamo.compile(
            exp_program,
            inputs=[input_tensor],
            min_block_size=1,
            immutable_weights=False,
            cache_built_engines=False,
            reuse_cached_engines=False,
        )
        outputs_trt = trt_model(input_tensor)
    assert torch.ops.tensorrt.quantize_op.default not in _pytorch_ops(trt_model)
    assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=5e-2)

    # Refit, which a cached engine also goes through, loads new INT4 weights.
    model = quantized_linear()
    output_pyt = model(input_tensor)
    with torch.no_grad(), export_torch_mode():
        exp_program = torch.export.export(model, (input_tensor,), strict=False)
        trt_model = refit_module_weights(
            trt_model, exp_program, arg_inputs=(input_tensor,)
        )
        outputs_trt = trt_model(input_tensor)
    assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=5e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "layer, weight_cfg",
    [
        (lambda: torch.nn.Conv2d(16, 32, 3), {}),
        (lambda: torch.nn.Linear(1024, 512), {"unsigned": True}),
    ],
)
@unittest.skipIf(
    not importlib.util.find_spec("modelopt") or not hasattr(torch.jit, "script"),
    "ModelOpt is required to run this test, and it needs torch.jit.script",
)
@unittest.skipIf(
    platform.system() != "Linux",
    "modelopt is only supported on Linux",
)
def test_int4_blockwise_weight_only_unsupported_runs_in_pytorch(ir, layer, weight_cfg):
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.utils import export_torch_mode

    quant_cfg = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    if isinstance(quant_cfg["quant_cfg"], dict):
        pytest.skip("Needs ModelOpt 0.44.0 or later, where quant_cfg is a list")
    for entry in quant_cfg["quant_cfg"]:
        if entry.get("quantizer_name") == "*weight_quantizer":
            entry["cfg"] = {**entry["cfg"], **weight_cfg}
    model = layer().eval().cuda().to(torch.bfloat16)
    # ModelOpt's unsigned quantization asserts on negative values.
    model.weight.data.abs_()
    if isinstance(model, torch.nn.Conv2d):
        input_tensor = torch.randn(1, 16, 8, 8, dtype=torch.bfloat16).cuda()
    else:
        input_tensor = torch.randn(4, 1024, dtype=torch.bfloat16).cuda()
    mtq.quantize(model, quant_cfg, forward_loop=lambda model: model(input_tensor))
    output_pyt = model(input_tensor)

    with torch.no_grad(), export_torch_mode():
        exp_program = torch.export.export(model, (input_tensor,), strict=False)
        trt_model = torchtrt.dynamo.compile(
            exp_program,
            inputs=[input_tensor],
            min_block_size=1,
            cache_built_engines=False,
            reuse_cached_engines=False,
        )
        outputs_trt = trt_model(input_tensor)
    assert torch.ops.tensorrt.quantize_op.default in _pytorch_ops(trt_model)
    assert torch.allclose(output_pyt, outputs_trt, rtol=5e-3, atol=1e-2)


@unittest.skipIf(
    not quantization_available("modelopt"),
    "ModelOpt not installed or quantization tests disabled",
)
@pytest.mark.unit
def test_fp8_mha_softmax_quantizer_annotation(ir):
    """Regression test for #4200: annotate_fp8_sdpa must tag an SDPA node whose
    Q, K, V inputs are all FP8-quantized via ``tensorrt.quantize_op``.

    This matches the FX pattern emitted by modelopt's
    ``register_attention_for_kv_quant`` when ``NVFP4_FP8_MHA_CONFIG`` is applied:
    the attention module's ``F.scaled_dot_product_attention`` call has its Q,
    K, V arguments wrapped by ``q_bmm_quantizer``, ``k_bmm_quantizer``,
    ``v_bmm_quantizer`` (all FP8).

    The annotated ``_fp8_softmax_scale = 1/448`` on the SDPA node lets the
    attention converter set ``IAttention.normalization_quantize_to_type = FP8``
    and ``IAttention.normalization_quantize_scale`` so TRT can fuse the full
    ``_gemm_mha_v2`` FP8 MHA kernel.

    Also verifies that INT8 Q/K/V (exponent_bits=0) or a partially-FP8 input
    (one of Q/K/V not quantized) do NOT trigger the annotation.
    """
    import torch.fx as fx
    from torch_tensorrt.dynamo._settings import CompilationSettings
    from torch_tensorrt.dynamo.lowering.passes.annotate_fp8_sdpa import (
        _SDPA_TARGETS,
        annotate_fp8_sdpa,
    )

    def _build_sdpa_input_quant_graph(
        exponent_bits: int, quantize_v: bool = True, between=None
    ) -> fx.GraphModule:
        """Build FX graph where Q, K, V flow into SDPA through quantize_op nodes.

        ``between(graph, node)`` optionally inserts ops between each quantize_op and SDPA.
        """
        graph = fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        amax = graph.placeholder("amax")
        q_q = graph.call_function(
            torch.ops.tensorrt.quantize_op.default,
            args=(q, amax, 8, exponent_bits, False, False),
        )
        k_q = graph.call_function(
            torch.ops.tensorrt.quantize_op.default,
            args=(k, amax, 8, exponent_bits, False, False),
        )
        v_q = (
            graph.call_function(
                torch.ops.tensorrt.quantize_op.default,
                args=(v, amax, 8, exponent_bits, False, False),
            )
            if quantize_v
            else v
        )
        if between is not None:
            q_q, k_q, v_q = (between(graph, n) for n in (q_q, k_q, v_q))
        out = graph.call_function(
            torch.ops.aten.scaled_dot_product_attention.default, args=(q_q, k_q, v_q)
        )
        graph.output(out)
        return fx.GraphModule({}, graph)

    settings = CompilationSettings()

    # FP8 Q/K/V inputs (exponent_bits=4): SDPA node must be annotated with 1/448.
    gm_fp8 = _build_sdpa_input_quant_graph(exponent_bits=4)
    annotate_fp8_sdpa(gm_fp8, settings)
    sdpa_nodes = [n for n in gm_fp8.graph.nodes if n.target in _SDPA_TARGETS]
    assert sdpa_nodes, "No SDPA node found in graph"
    assert all(
        "_fp8_softmax_scale" in n.meta for n in sdpa_nodes
    ), "annotate_fp8_sdpa did not annotate SDPA when Q/K/V inputs are FP8"
    expected_scale = 1.0 / 448.0
    for n in sdpa_nodes:
        assert (
            abs(n.meta["_fp8_softmax_scale"] - expected_scale) < 1e-12
        ), f"Wrong softmax scale: {n.meta['_fp8_softmax_scale']}"

    # INT8 Q/K/V inputs (exponent_bits=0): SDPA node must NOT be annotated.
    gm_int8 = _build_sdpa_input_quant_graph(exponent_bits=0)
    annotate_fp8_sdpa(gm_int8, settings)
    sdpa_int8 = [n for n in gm_int8.graph.nodes if n.target in _SDPA_TARGETS]
    assert all(
        "_fp8_softmax_scale" not in n.meta for n in sdpa_int8
    ), "annotate_fp8_sdpa incorrectly annotated SDPA when Q/K/V are INT8"

    # Only Q and K are FP8-quantized, V is raw: SDPA must NOT be annotated.
    gm_partial = _build_sdpa_input_quant_graph(exponent_bits=4, quantize_v=False)
    annotate_fp8_sdpa(gm_partial, settings)
    sdpa_partial = [n for n in gm_partial.graph.nodes if n.target in _SDPA_TARGETS]
    assert all(
        "_fp8_softmax_scale" not in n.meta for n in sdpa_partial
    ), "annotate_fp8_sdpa incorrectly annotated SDPA when V input is not FP8"

    # Shape-only ops between quantize_op and SDPA (e.g. HF's repeat_kv for GQA, or a transpose)
    # must be looked through: per-tensor quantization commutes with them.
    def _repeat_kv_like(graph, node):
        n = graph.call_function(torch.ops.aten.unsqueeze.default, args=(node, 2))
        n = graph.call_function(
            torch.ops.aten.expand.default, args=(n, [1, 2, 4, 32, 64])
        )
        # Torch-TensorRT lowers view/reshape to _reshape_copy before this pass runs.
        n = graph.call_function(
            torch.ops.aten._reshape_copy.default, args=(n, [1, 8, 32, 64])
        )
        return graph.call_function(torch.ops.aten.transpose.int, args=(n, 1, 2))

    gm_layout = _build_sdpa_input_quant_graph(exponent_bits=4, between=_repeat_kv_like)
    annotate_fp8_sdpa(gm_layout, settings)
    sdpa_layout = [n for n in gm_layout.graph.nodes if n.target in _SDPA_TARGETS]
    assert all(
        "_fp8_softmax_scale" in n.meta for n in sdpa_layout
    ), "annotate_fp8_sdpa must look through view/expand/reshape/transpose"

    # ...but not through ops that change values.
    def _casts(graph, node):
        return graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(node,),
            kwargs={"dtype": torch.float32},
        )

    gm_cast = _build_sdpa_input_quant_graph(exponent_bits=4, between=_casts)
    annotate_fp8_sdpa(gm_cast, settings)
    sdpa_cast = [n for n in gm_cast.graph.nodes if n.target in _SDPA_TARGETS]
    assert all(
        "_fp8_softmax_scale" not in n.meta for n in sdpa_cast
    ), "annotate_fp8_sdpa must not look through value-changing ops"


@unittest.skipIf(
    torch.cuda.get_device_capability() < (8, 9),
    "FP8 quantization requires compute capability 8.9 or later",
)
@unittest.skipIf(
    not quantization_available("modelopt"),
    "the quantize_op converter needs ModelOpt",
)
@pytest.mark.trt_api
@pytest.mark.unit
@pytest.mark.parametrize("repeat_kv", [False, True], ids=["mha", "gqa_repeat_kv"])
def test_fp8_mha_fused_kernel(ir, repeat_kv):
    """Regression test for #4200: FP8 MHA with FP8 Q/K/V inputs must produce a
    fused ``_gemm_mha_v2`` MHA kernel with normalization_quantize_to_type set.

    Hand-constructs the FX pattern that a future modelopt PyTorch-backend
    version will emit for FP8 MHA (mirrors PR NVIDIA/Model-Optimizer#1289):

        quantize_op(Q) ─┐
        quantize_op(K) ─┤─ scaled_dot_product_attention
        quantize_op(V) ─┘

    Built directly via ``torch.ops.tensorrt.quantize_op`` so we do not depend
    on modelopt actually supporting this pattern in its PyTorch backend today —
    if/when it does, torch-tensorrt will compile that graph to the fused kernel.

    Verifies:
    1. Engine inspector shows a layer name containing ``mha`` (i.e.
       ``_gemm_mha_v2``), confirming the FP8 MHA fusion triggered.
    2. Numerics match PyTorch reference SDPA within FP8 tolerance
       (cosine_similarity > 0.99).

    D=64 meets TRT's head_dim >= 32 requirement for the
    normalization_quantize FP8 kernel.

    With ``repeat_kv`` the K/V quantizers see ``num_kv_heads`` heads and HF's ``repeat_kv``
    (unsqueeze -> expand -> reshape) runs between them and SDPA, which is how ModelOpt's
    attention wrapper composes with grouped-query attention in HF models. The fusion must
    still trigger.
    """
    import json

    import modelopt.torch.quantization  # noqa: F401  # registers tensorrt.quantize_op
    import tensorrt as trt
    import torch_tensorrt

    if not is_tensorrt_rtx_version_supported("1.8"):
        pytest.skip("FP8 MHA accuracy requires TensorRT-RTX 1.8 or later")

    B, H, S, D = 1, 2, 32, 64
    KV_H = 1 if repeat_kv else H
    torch.manual_seed(0)

    class FP8MHAModel(torch.nn.Module):
        """Mirror of what a modelopt FP8 MHA PyTorch export will look like:
        tensorrt.quantize_op on Q, K, V feeding F.scaled_dot_product_attention."""

        def __init__(self, amax_val: float = 6.0):
            super().__init__()
            self.register_buffer("amax_q", torch.tensor(amax_val, dtype=torch.float32))
            self.register_buffer("amax_k", torch.tensor(amax_val, dtype=torch.float32))
            self.register_buffer("amax_v", torch.tensor(amax_val, dtype=torch.float32))

        def forward(self, q, k, v):
            q_fp8 = torch.ops.tensorrt.quantize_op(q, self.amax_q, 8, 4, False, False)
            k_fp8 = torch.ops.tensorrt.quantize_op(k, self.amax_k, 8, 4, False, False)
            v_fp8 = torch.ops.tensorrt.quantize_op(v, self.amax_v, 8, 4, False, False)
            if repeat_kv:
                k_fp8 = _repeat_kv(k_fp8, H // KV_H)
                v_fp8 = _repeat_kv(v_fp8, H // KV_H)
            return torch.nn.functional.scaled_dot_product_attention(q_fp8, k_fp8, v_fp8)

    def _repeat_kv(x, n_rep):  # transformers' repeat_kv
        b, kv_heads, slen, d = x.shape
        x = x[:, :, None, :, :].expand(b, kv_heads, n_rep, slen, d)
        return x.reshape(b, kv_heads * n_rep, slen, d)

    q = torch.randn(B, H, S, D, dtype=torch.float16).cuda()
    k = torch.randn(B, KV_H, S, D, dtype=torch.float16).cuda()
    v = torch.randn(B, KV_H, S, D, dtype=torch.float16).cuda()

    model = FP8MHAModel().eval().cuda()
    ref_out = torch.nn.functional.scaled_dot_product_attention(
        q, _repeat_kv(k, H // KV_H), _repeat_kv(v, H // KV_H)
    )

    exp_program = torch.export.export(model, (q, k, v), strict=False)
    serialized_engine = (
        torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
            exp_program,
            inputs=[q, k, v],
            min_block_size=1,
        )
    )

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    inspector = engine.create_engine_inspector()
    engine_json = json.loads(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    )
    layers = engine_json.get("Layers", [])
    layer_names = [
        layer if isinstance(layer, str) else layer.get("Name", "") for layer in layers
    ]
    assert any("mha" in name.lower() for name in layer_names), (
        f"No fused MHA kernel found in compiled engine. Expected a layer "
        f"containing 'mha' (e.g. _gemm_mha_v2) — TRT fuses FP8 Q/K/V + "
        f"normalization_quantize_to_type into a single MHA kernel. "
        f"Layer names present: {layer_names}"
    )

    # Numerical sanity: FP8-quantized MHA should agree with PyTorch SDPA.
    compiled = torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[q, k, v],
        min_block_size=1,
    )
    with torch.no_grad():
        trt_out = compiled(q, k, v)
    cos = torch.nn.functional.cosine_similarity(
        ref_out.flatten().float().unsqueeze(0),
        trt_out.flatten().float().unsqueeze(0),
    ).item()
    assert (
        cos > 0.99
    ), f"FP8 MHA output deviates from PyTorch reference: cosine_similarity={cos}"
