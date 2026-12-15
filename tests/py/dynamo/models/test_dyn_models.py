# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# type: ignore
import importlib
import unittest

import pytest
import torch
import torch_tensorrt as torchtrt
from torch_tensorrt.dynamo.utils import (
    COSINE_THRESHOLD,
    cosine_similarity,
)

assertions = unittest.TestCase()


@pytest.mark.unit
@pytest.mark.critical
def test_base_dynamic(ir):
    """
    Tests the model (which is fully convertible) with dynamic shapes
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            out = self.conv(x)
            out = self.relu(out)
            return out

    model = MyModule().eval().cuda()

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "pass_through_build_failures": True,
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }
    if ir == "torch_compile":
        input_bs4 = torch.randn((4, 3, 224, 224)).to("cuda")
        torch._dynamo.mark_dynamic(input_bs4, 0, min=1, max=8)
        # Compile the model
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(input_bs4)
    elif ir == "dynamo":
        compile_spec["inputs"] = [
            torchtrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(4, 3, 224, 224),
                max_shape=(8, 3, 224, 224),
                dtype=torch.float32,
                name="x",
            )
        ]
        trt_model = torchtrt.compile(model, **compile_spec)

    input_bs6 = torch.randn((6, 3, 224, 224)).to("cuda")
    cos_sim = cosine_similarity(model(input_bs6), trt_model(input_bs6))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_dyn_full_compile model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_base_dynamic_fallback(ir):
    """
    Tests the model with dynamic shapes where torch.abs op is forced to run in PyTorch
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            out = self.conv(x)
            out = torch.abs(out)
            out = self.relu(out)
            return out

    model = MyModule().eval().cuda()

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "pass_through_build_failures": True,
        "torch_executed_ops": {"torch.ops.aten.abs.default"},
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    if ir == "torch_compile":
        input_bs4 = torch.randn((4, 3, 224, 224)).to("cuda")
        torch._dynamo.mark_dynamic(input_bs4, 0, min=1, max=8)
        # Compile the model
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(input_bs4)
    elif ir == "dynamo":
        compile_spec["inputs"] = [
            torchtrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(4, 3, 224, 224),
                max_shape=(8, 3, 224, 224),
                dtype=torch.float32,
                name="x",
            )
        ]
        trt_model = torchtrt.compile(model, **compile_spec)

    input_bs6 = torch.randn((6, 3, 224, 224)).to("cuda")
    cos_sim = cosine_similarity(model(input_bs6), trt_model(input_bs6))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_base_dynamic_fallback model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_view(ir):
    """
    Tests the model (which is fully convertible) with dynamic shapes
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            input_shape = x.size()
            y = x.view(input_shape[0], -1)
            return y

    model = MyModule().eval().cuda()

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "pass_through_build_failures": True,
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    if ir == "torch_compile":
        input_bs4 = torch.randn((4, 3, 4)).to("cuda")
        torch._dynamo.mark_dynamic(input_bs4, 0, min=1, max=8)
        # Compile the model
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(input_bs4)
    elif ir == "dynamo":
        compile_spec["inputs"] = [
            torchtrt.Input(
                min_shape=(1, 3, 4),
                opt_shape=(4, 3, 4),
                max_shape=(8, 3, 4),
                dtype=torch.float32,
                name="x",
            )
        ]
        trt_model = torchtrt.compile(model, **compile_spec)

    input_bs6 = torch.randn((6, 3, 4)).to("cuda")
    cos_sim = cosine_similarity(model(input_bs6), trt_model(input_bs6))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_view model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@unittest.skipIf(
    not importlib.util.find_spec("torchvision"), "torchvision not installed"
)
@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_resnet_dynamic(ir, dtype):
    """
    Tests the Resnet18 model (which is fully convertible) with dynamic shapes
    """
    import torchvision.models as models

    model = models.resnet18(pretrained=True).eval().to("cuda").to(dtype)

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "pass_through_build_failures": True,
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    if ir == "torch_compile":
        input_bs2 = torch.randn((2, 3, 224, 224)).to("cuda").to(dtype)
        torch._dynamo.mark_dynamic(input_bs2, 0, min=1, max=8)
        # Compile the model
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(input_bs2)
    elif ir == "dynamo":
        compile_spec["inputs"] = [
            torchtrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(4, 3, 224, 224),
                max_shape=(8, 3, 224, 224),
                dtype=dtype,
                name="x",
            )
        ]
        trt_model = torchtrt.compile(model, **compile_spec)

    input_bs6 = torch.randn((6, 3, 224, 224)).to("cuda").to(dtype)
    pyt_output = model(input_bs6)
    trt_output = trt_model(input_bs6)
    assert pyt_output.dtype == trt_output.dtype
    assert trt_output.dtype == dtype
    cos_sim = cosine_similarity(pyt_output, trt_output)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet_dynamic model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_view(ir):
    """
    Tests the model (which is fully convertible) with dynamic shapes
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            input_shape = x.size()
            y = x.view(input_shape[0], -1)
            return y

    model = MyModule().eval().cuda()
    input = torch.randn((6, 3, 4)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                min_shape=(1, 3, 4),
                opt_shape=(4, 3, 4),
                max_shape=(8, 3, 4),
                dtype=torch.float32,
                name="x",
            )
        ],
        "device": torchtrt.Device("cuda:0"),
        "ir": ir,
        "pass_through_build_failures": True,
        "optimization_level": 1,
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    trt_mod = torchtrt.compile(model, **compile_spec)
    cos_sim = cosine_similarity(model(input), trt_mod(input))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_base_dynamic model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_linear(ir):
    """
    Tests the model with linear op and operator.mul (added internally by PyTorch)
    with dynamic shapes
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(10, 10)

        def forward(self, x):
            return self.linear1(x)

    model = MyModule().eval().cuda()

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }
    inputs_bs2 = torch.randn(2, 2, 10).to("cuda")
    if ir == "torch_compile":
        torch._dynamo.mark_dynamic(inputs_bs2, 0, min=1, max=10)
        torch._dynamo.mark_dynamic(inputs_bs2, 1, min=1, max=10)
        # Compile the model
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(inputs_bs2)
    elif ir == "dynamo":
        dynamic_shapes = (
            {
                0: torch.export.Dim("batch_size", min=1, max=10),
                1: torch.export.Dim("seq_len", max=10),
            },
        )
        exp_program = torch.export.export(
            model, (inputs_bs2,), dynamic_shapes=dynamic_shapes
        )
        trt_model = torchtrt.dynamo.compile(exp_program, [inputs_bs2], **compile_spec)

    input_bs6_s3 = torch.randn((6, 3, 10)).to("cuda")
    cos_sim = cosine_similarity(model(input_bs6_s3), trt_model(input_bs6_s3))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_linear model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_dynamic_with_fallback_shape_tensor_pass_through(ir):
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            out = self.conv(x)
            x = x + 2
            x = x * 2
            out = torch.reshape(x, (-1, 224 * 224))
            out = self.relu(out)
            return out

    model = MyModule().eval().cuda()
    input_bs4 = torch.randn((4, 3, 224, 224)).to("cuda")

    compile_spec = {
        "device": torchtrt.Device("cuda:0"),
        "pass_through_build_failures": True,
        "min_block_size": 1,
        "torch_executed_ops": {"torch.ops.aten.add.Tensor"},
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    # Compile the model
    if ir == "torch_compile":
        torch._dynamo.mark_dynamic(input_bs4, 0, min=4, max=1024)
        trt_model = torch.compile(model, backend="tensorrt", options=compile_spec)
        trt_model(input_bs4)
    elif ir == "dynamo":
        compile_spec["inputs"] = [
            torchtrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(4, 3, 224, 224),
                max_shape=(1024, 3, 224, 224),
                dtype=torch.float32,
                name="x",
            )
        ]
        trt_model = torchtrt.compile(model, **compile_spec)

    trt_model(input_bs4)

    input_bs6 = torch.randn((6, 3, 224, 224)).to("cuda")
    cos_sim = cosine_similarity(model(input_bs6), trt_model(input_bs6))
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_dynamic_with_fallback_shape_tensor_pass_through model TRT outputs don't match with the pytorch model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
def test_dynamic_fallback_derived_dim_min_1():
    """
    An engine input sized 2*s (a cat run in PyTorch) accepts s = 1: export
    traces Dim(min=1) with s >= 2, which must not raise that engine's min to 4
    """

    class MyModule(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, x]) + 1

    model = MyModule().eval().cuda()
    ep = torch.export.export(
        model,
        (torch.randn(4, 8, device="cuda"),),
        dynamic_shapes=({0: torch.export.Dim("s", min=1, max=8)},),
    )
    trt_model = torchtrt.dynamo.compile(
        ep,
        inputs=[torchtrt.Input(min_shape=(1, 8), opt_shape=(4, 8), max_shape=(8, 8))],
        min_block_size=1,
        torch_executed_ops={"torch.ops.aten.cat.default"},
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    x = torch.randn(1, 8, device="cuda")
    torch.testing.assert_close(trt_model(x), model(x))


@pytest.mark.unit
def test_derived_slice_bound_preserves_export_minimum():
    from torch_tensorrt.dynamo._compiler import _build_user_symbol_bounds
    from torch_tensorrt.dynamo.utils import extract_var_range_info

    class M(torch.nn.Module):
        def forward(self, x):
            return x.relu()

    x = torch.empty(4, 8)
    ep = torch.export.export(
        M(), (x,), dynamic_shapes=({0: torch.export.Dim("rows", min=2, max=8)},)
    )
    gm = ep.module()
    rows = next(n for n in gm.graph.nodes if n.op == "placeholder").meta["val"].shape[0]
    profile = torchtrt.Input(min_shape=(1, 8), opt_shape=(4, 8), max_shape=(8, 8))
    for inputs in ([], [profile]):
        bounds = _build_user_symbol_bounds(gm, inputs, {}, ep.graph_signature)
        assert extract_var_range_info(rows - 2, bounds)["min"] == 0


@pytest.mark.unit
def test_static_export_with_empty_range_constraints():
    model = torch.nn.ReLU().eval().cuda()
    examples = (torch.randn(4, 8, device="cuda"),)
    ep = torch.export.export(model, examples)
    # Exported graph modules may represent absent constraints as an empty list.
    ep.graph_module.range_constraints = []
    compiled = torchtrt.dynamo.compile(
        ep, examples, min_block_size=1, require_full_compilation=True
    )
    torch.testing.assert_close(compiled(*examples), model(*examples))
