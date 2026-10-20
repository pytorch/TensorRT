# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import os
import platform
import unittest

import pytest
import torch
import torch_tensorrt as torchtrt
from torch_tensorrt._utils import is_tensorrt_rtx_version_supported
from torch_tensorrt.dynamo.utils import (
    COSINE_THRESHOLD,
    cosine_similarity,
    get_model_device,
)

assertions = unittest.TestCase()
if importlib.util.find_spec("torchvision"):
    import torchvision.models as models


@pytest.mark.unit
@pytest.mark.critical
def test_base_full_compile(tmpdir):
    """
    This tests export serde functionality on a base model
    which is fully TRT convertible
    """
    trt_ep_path = os.path.join(tmpdir, "trt.ep")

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
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    # Check Pyt and TRT exported program outputs
    cos_sim = cosine_similarity(model(input), trt_module(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_base_model_full_compile TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    # Check Pyt and deserialized TRT exported program outputs
    cos_sim = cosine_similarity(model(input), deser_trt_module(input)[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_base_model_full_compile TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
def test_save_defaults_to_pickle_protocol_for_large_engines(ir, tmpdir):
    """``torchtrt.save`` must default to a pickle protocol that can hold an engine > 4 GiB.

    Protocols 2/3 raise ``OverflowError: serializing a string larger than 4 GiB`` once the
    serialized engine crosses 4 GiB (e.g. an 8B-parameter LLM), which is far too late and too
    opaque a failure for a call that only ran after a long engine build. Checking the argument
    forwarded to ``torch.export.save`` avoids having to materialize a 4 GiB engine in a test.
    """
    from unittest import mock

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU()).eval().cuda()
    x = torch.randn(2, 8).cuda()
    compile_spec = {
        "inputs": [torchtrt.Input(x.shape, dtype=torch.float)],
        "ir": ir,
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }
    trt_module = torchtrt.dynamo.compile(
        torchtrt.dynamo.trace(model, **compile_spec), **compile_spec
    )
    import functools

    real_save = torch.export.save
    seen = []

    @functools.wraps(real_save)  # torchtrt.save introspects the target's signature
    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real_save(*args, **kwargs)

    with mock.patch.object(torch.export, "save", spy):
        torchtrt.save(trt_module, os.path.join(tmpdir, "trt.ep"), retrace=False)
    assert seen, "torch.export.save was not called"
    assert seen[-1]["pickle_protocol"] >= 4


@pytest.mark.unit
@pytest.mark.critical
def test_base_full_compile_multiple_outputs(tmpdir):
    """
    This tests export serde functionality on a base model
    with multiple outputs which is fully TRT convertible
    """
    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            conv = conv * 0.5
            relu = self.relu(conv)
            return conv, relu

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    # Check Pyt and TRT exported program outputs
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_base_full_compile_multiple_outputs TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    # # Check Pyt and deserialized TRT exported program outputs
    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_base_full_compile_multiple_outputs deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )


@pytest.mark.unit
@pytest.mark.critical
def test_no_compile(tmpdir):
    """
    This tests export serde functionality on a model
    which won't convert to TRT because of min_block_size=5 constraint
    """
    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            conv = conv * 0.5
            relu = self.relu(conv)
            return conv, relu

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    # Check Pyt and TRT exported program outputs
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_no_compile TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    # # Check Pyt and deserialized TRT exported program outputs
    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_no_compile deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )


@pytest.mark.unit
@pytest.mark.critical
def test_hybrid_relu_fallback(tmpdir):
    """
    This tests export save and load functionality on a hybrid
    model with Pytorch and TRT segments. Relu (unweighted) layer is forced to
    fallback
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            relu = self.relu(conv)
            mul = relu * 0.5
            return mul

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "torch_executed_ops": {"torch.ops.aten.relu.default"},
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_relu_fallback TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_relu_fallback deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
def test_resnet18(tmpdir):
    """
    This tests export save and load functionality on Resnet18 model
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    model = models.resnet18().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    outputs_trt_deser = deser_trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt_deser[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
def test_resnet18_cpu_offload(ir, tmpdir):
    """
    This tests export save and load functionality on Resnet18 model
    """
    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    model = models.resnet18().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
        "offload_module_to_cpu": True,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    if ir == "dynamo":
        assertions.assertTrue(
            get_model_device(model).type == "cpu",
            msg="Model should be offloaded to CPU",
        )
        model.cuda()
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )

    outputs_trt_deser = deser_trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt_deser[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
def test_resnet18_dynamic(tmpdir):
    """
    This tests export save and load functionality on Resnet18 model
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    model = models.resnet18().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(4, 3, 224, 224),
                max_shape=(8, 3, 224, 224),
                dtype=torch.float32,
                name="x",
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)
    # TODO: Enable this serialization issues are fixed
    # deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@unittest.skipIf(
    not importlib.util.find_spec("torchvision"), "torchvision not installed"
)
def test_resnet18_torch_exec_ops_serde(tmpdir):
    """
    This tests export save and load functionality on Resnet18 model
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    model = models.resnet18().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [input],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
        "torch_executed_ops": {torch.ops.aten.addmm, "torch.ops.aten.add"},
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    torchtrt.save(trt_module, trt_ep_path, retrace=False)
    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = deser_trt_module(input)
    outputs_trt = trt_module(input)
    cos_sim = cosine_similarity(outputs_pyt, outputs_trt[0])
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_resnet18 TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@pytest.mark.critical
def test_hybrid_conv_fallback(tmpdir):
    """
    This tests export save and load functionality on a hybrid
    model where a conv (a weighted layer)  has been forced to fallback to Pytorch.
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            relu = self.relu(conv)
            mul = relu * 0.5
            return mul

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "torch_executed_ops": {"torch.ops.aten.convolution.default"},
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)

    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)

    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_conv_fallback TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_conv_fallback deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )


@pytest.mark.unit
@pytest.mark.critical
def test_hybrid_conv_fallback_cpu_offload(tmpdir):
    """
    This tests export save and load functionality on a hybrid
    model where a conv (a weighted layer)  has been forced to fallback to Pytorch.
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            relu = self.relu(conv)
            mul = relu * 0.5
            return mul

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "torch_executed_ops": {"torch.ops.aten.convolution.default"},
        "cache_built_engines": False,
        "reuse_cached_engines": False,
        "offload_module_to_cpu": True,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)
    model.cuda()
    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)

    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_conv_fallback TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_hybrid_conv_fallback deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )


@pytest.mark.unit
@pytest.mark.critical
def test_arange_export(tmpdir):
    """
    This tests export save and load functionality on a arange static graph
    Here the arange output is a static constant (which is registered as input to the graph)
    in the exporter.
    """

    trt_ep_path = os.path.join(tmpdir, "trt.ep")

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            x_embed = torch.arange(
                1, x.shape[-1] + 1, dtype=torch.float32, device=x.device
            )
            return x_embed

    model = MyModule().eval().cuda()
    input = torch.randn((1, 1, 128, 128)).to("cuda")

    compile_spec = {
        "inputs": [
            torchtrt.Input(
                input.shape, dtype=torch.float, format=torch.contiguous_format
            )
        ],
        "min_block_size": 1,
        "cache_built_engines": False,
        "reuse_cached_engines": False,
    }

    exp_program = torchtrt.dynamo.trace(model, **compile_spec)
    trt_module = torchtrt.dynamo.compile(exp_program, **compile_spec)

    torchtrt.save(trt_module, trt_ep_path, retrace=False)

    deser_trt_module = torchtrt.load(trt_ep_path).module()
    outputs_pyt = model(input)
    outputs_trt = trt_module(input)

    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_arange_export TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    outputs_trt_deser = deser_trt_module(input)
    for idx in range(len(outputs_pyt)):
        cos_sim = cosine_similarity(outputs_pyt[idx], outputs_trt_deser[idx])
        assertions.assertTrue(
            cos_sim > COSINE_THRESHOLD,
            msg=f"test_arange_export deserialized TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
        )

    # Returned constructor values must have fresh storage on each invocation,
    # including after serialization of a constant-only TRT partition.
    for module in (trt_module, deser_trt_module):
        first = module(input)
        first.zero_()
        torch.testing.assert_close(module(input), outputs_pyt, rtol=0, atol=0)


@pytest.mark.unit
@unittest.skipIf(
    platform.system() != "Linux",
    "Save and load in AOT Inductor format is only supported on Linux",
)
def test_save_load_aoti(ir, tmp_path):
    """
    This tests save/load API on the AOTI format
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            relu = self.relu(conv)
            mul = relu * 0.5
            return mul

    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    trt_gm = torchtrt.compile(
        model,
        ir=ir,
        inputs=[input],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    assertions.assertTrue(
        isinstance(trt_gm, torch.fx.GraphModule),
        msg=f"test_save_load_extra_files output type does not match with torch.fx.GraphModule",
    )
    outputs_trt = trt_gm(input)
    print(f"{tmp_path}/trt.pt2")
    torchtrt.save(
        trt_gm,
        f"{tmp_path}/trt.pt2",
        output_format="aot_inductor",
        arg_inputs=[input],
        retrace=True,
    )

    trt_ts_module = torch._inductor.aoti_load_package(f"{tmp_path}/trt.pt2")
    outputs_trt_deser = trt_ts_module(input)

    cos_sim = cosine_similarity(outputs_trt, outputs_trt_deser)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_save_load_extra_files TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


@pytest.mark.unit
@unittest.skipIf(
    platform.system() != "Linux",
    "Save and load in AOT Inductor format is only supported on Linux",
)
@unittest.skipIf(
    not torchtrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    "Torch-TensorRT C++ runtime is not available",
)
def test_aoti_global_engine_profiling(ir, tmp_path):
    """Global profiling reaches engines hidden inside an AOTI package."""

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sigmoid(x * 2.0 + 1.0)

    model = Model().eval().cuda()
    input_tensor = torch.randn((8, 16), device="cuda")
    trt_gm = torchtrt.compile(
        model,
        ir=ir,
        inputs=[input_tensor],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    package_path = tmp_path / "profiled_trt.pt2"
    torchtrt.save(
        trt_gm,
        str(package_path),
        output_format="aot_inductor",
        arg_inputs=[input_tensor],
        retrace=True,
    )
    runner = torch._inductor.aoti_load_package(str(package_path))

    original_enabled = torch.ops.tensorrt.get_profile_execution()
    original_format = torch.ops.tensorrt.get_profile_format()
    original_path = torch.ops.tensorrt.get_profile_path_prefix()
    try:
        # Configure profiling after loading the opaque runner. The next engine
        # execution must observe the new global generation without requiring an
        # engine handle from the package.
        torch.ops.tensorrt.set_profile_path_prefix(str(tmp_path))
        torch.ops.tensorrt.set_profile_format("perfetto")
        torch.ops.tensorrt.set_profile_execution(True)

        runner(input_tensor)

        assert list(tmp_path.glob("*_engine_execution_profile.trace"))
        assert list(tmp_path.glob("*_input_profile.trace"))
        assert list(tmp_path.glob("*_output_profile.trace"))
        assert list(tmp_path.glob("*_enqueue_profile.trace"))
    finally:
        torch.ops.tensorrt.set_profile_execution(original_enabled)
        torch.ops.tensorrt.set_profile_format(original_format)
        torch.ops.tensorrt.set_profile_path_prefix(original_path)


@pytest.mark.unit
def test_save_load_extra_files(ir, tmpdir):
    """
    This tests save/load API with extra files in ExportedProgram format
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            conv = self.conv(x)
            relu = self.relu(conv)
            mul = relu * 0.5
            return mul

    ep_path = os.path.join(tmpdir, "trt.er")
    model = MyModule().eval().cuda()
    input = torch.randn((1, 3, 224, 224)).to("cuda")

    trt_gm = torchtrt.compile(
        model,
        ir=ir,
        inputs=[input],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    assertions.assertTrue(
        isinstance(trt_gm, torch.fx.GraphModule),
        msg=f"test_save_load_extra_files output type does not match with torch.fx.GraphModule",
    )
    outputs_trt = trt_gm(input)
    # Save it as an ExportedProgram
    torchtrt.save(
        trt_gm,
        ep_path,
        output_format="exported_program",
        inputs=[input],
        extra_files={"metadata": "Saving with extra files"},
    )

    loaded_extra_files = {"metadata": None}
    trt_ep_module = torchtrt.load(ep_path, extra_files=loaded_extra_files)
    outputs_trt_deser = trt_ep_module.module()(input)

    cos_sim = cosine_similarity(outputs_trt, outputs_trt_deser)
    assertions.assertTrue(
        loaded_extra_files["metadata"] == "Saving with extra files",
        msg="Extra files not saved and loaded correctly",
    )
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_save_load_extra_files TRT outputs don't match with the original model. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )


def _assert_user_inputs_match_export(loaded, ep):
    """The saved program declares its user inputs as torch.export does: the
    same argument types, names and folded values, and the same in_spec."""

    def user_inputs(program):
        return [
            (type(s.arg).__name__, s.arg.name, getattr(s.arg, "value", None))
            for s in program.graph_signature.input_specs
            if s.kind == torch.export.graph_signature.InputKind.USER_INPUT
        ]

    assertions.assertEqual(user_inputs(loaded), user_inputs(ep))
    assertions.assertEqual(loaded.call_spec.in_spec, ep.call_spec.in_spec)


class _FoldedArgsModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)
        # This fixture tests folded arguments and serialization. Dyadic weights
        # keep its small matmul exact with either FP32 or TF32 multiplication.
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(8) + torch.eye(8).roll(1, dims=1) / 2)
            self.linear.bias.copy_(torch.arange(-4, 4) / 8)

    def forward(self, x, scale: float = 1.0, mask=None, use_relu: bool = False):
        out = self.linear(x)
        if use_relu:
            out = torch.relu(out)
        out = out * scale
        return out if mask is None else out * mask


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 2.0, "mask": None},
        {"mask": None},
        {"scale": 2.0},
        {"use_relu": True},
    ],
    ids=["float_and_none", "none", "float", "bool"],
)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_save_load_folded_non_tensor_inputs(kwargs, dynamic, tmpdir, request):
    """
    Non-tensor user inputs that torch.export folds to constants must be saved
    as ConstantArgument by save(retrace=False), not TensorArgument (#4941).
    """
    if (
        kwargs == {"use_relu": True}
        and not dynamic
        and not is_tensorrt_rtx_version_supported("1.8")
    ):
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="TensorRT-RTX before 1.8 drops the linear bias "
                "when a multiply follows the ReLU",
            )
        )
    trt_ep_path = os.path.join(tmpdir, "trt.ep")
    model = _FoldedArgsModule().eval().cuda()
    x = torch.arange(-16, 16, device="cuda", dtype=torch.float32).reshape(4, 8) / 8
    dynamic_shapes = None
    if dynamic:
        dynamic_shapes = {"x": {0: torch.export.Dim("batch", min=1, max=8)}}
        dynamic_shapes.update(dict.fromkeys(kwargs))
    ep = torch.export.export(model, (x,), kwargs, dynamic_shapes=dynamic_shapes)
    trt_gm = torchtrt.dynamo.compile(
        ep,
        arg_inputs=[x],
        kwarg_inputs={k: v for k, v in kwargs.items() if v is not None},
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    batch = 2 if dynamic else 4
    test_x = (
        torch.arange(-4 * batch, 4 * batch, device="cuda", dtype=torch.float32)
        .reshape(batch, 8)
        .flip(1)
        / 8
    )
    before_save = trt_gm(test_x, **kwargs)
    before_save = (
        before_save[0] if isinstance(before_save, (tuple, list)) else before_save
    ).clone()
    torch.testing.assert_close(before_save, model(test_x, **kwargs), rtol=0, atol=0)
    torchtrt.save(trt_gm, trt_ep_path, retrace=False)
    loaded = torchtrt.load(trt_ep_path)

    _assert_user_inputs_match_export(loaded, ep)

    out = loaded.module()(test_x, **kwargs)
    out = out[0] if isinstance(out, (tuple, list)) else out
    torch.testing.assert_close(out, before_save, rtol=0, atol=0)
    torch.testing.assert_close(out, model(test_x, **kwargs), rtol=0, atol=0)

    if "scale" in kwargs:
        with pytest.raises(Exception, match="scale"):
            loaded.module()(test_x, **{**kwargs, "scale": 3.0})
    if "use_relu" in kwargs:
        with pytest.raises(Exception, match="use_relu"):
            loaded.module()(test_x, **{**kwargs, "use_relu": False})


@pytest.mark.unit
def test_save_load_folded_input_before_tensor_input(tmpdir):
    """
    A folded non-tensor input ahead of the tensor input must still be found as
    the first user input when lift() inserts the lifted parameters (#4941).
    """

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)

        def forward(self, scale: float, x):
            return self.linear(x) * scale

    trt_ep_path = os.path.join(tmpdir, "trt.ep")
    model = MyModule().eval().cuda()
    x = torch.randn(4, 8, device="cuda")
    ep = torch.export.export(model, (2.0, x))
    trt_gm = torchtrt.dynamo.compile(
        ep,
        arg_inputs=[2.0, x],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    torchtrt.save(trt_gm, trt_ep_path, retrace=False)
    loaded = torchtrt.load(trt_ep_path)

    _assert_user_inputs_match_export(loaded, ep)
    placeholders = [n for n in loaded.graph.nodes if n.op == "placeholder"]
    user_input_names = {
        s.arg.name
        for s in loaded.graph_signature.input_specs
        if s.kind == torch.export.graph_signature.InputKind.USER_INPUT
    }
    first_user = next(
        i for i, n in enumerate(placeholders) if n.name in user_input_names
    )
    assertions.assertTrue(
        all(n.name in user_input_names for n in placeholders[first_user:]),
        msg="Lifted placeholders were inserted after a user input",
    )

    out = loaded.module()(2.0, x)
    out = out[0] if isinstance(out, (tuple, list)) else out
    cos_sim = cosine_similarity(model(2.0, x), out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=f"test_save_load_folded_input_before_tensor_input outputs don't match. Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}",
    )
