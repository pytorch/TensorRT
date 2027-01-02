# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import logging
import os
import sys
import unittest

import pytest
import tensorrt as trt
import torch
import torch.nn.functional as F
import torch_tensorrt as torchtrt
import torch_tensorrt as torch_trt
from torch import nn
from torch_tensorrt._features import has_complex_decomposition
from torch_tensorrt._utils import is_tensorrt_rtx_version_supported
from torch_tensorrt.dynamo import partitioning, refit_module_weights
from torch_tensorrt.dynamo._refit import (
    construct_refit_mapping,
    get_engine_from_encoded_engine,
)
from torch_tensorrt.dynamo.lowering import (
    get_decompositions,
    post_lowering,
    pre_export_lowering,
)
from torch_tensorrt.logging import TRT_LOGGER

from ..testing_utilities import convertible_gemm_dtype

pytestmark = [pytest.mark.trt_api]

assertions = unittest.TestCase()

if importlib.util.find_spec("torchvision"):
    import torchvision.models as models


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_mapping():
    model = models.resnet18(weights=None).eval().to("cuda")
    model2 = models.resnet18(weights=None).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    trt_input = [
        torchtrt.Input(i.shape, dtype=torch.float, format=torch.contiguous_format)
        for i in inputs
    ]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )
    settings = trt_gm._run_on_acc_0.settings
    runtime = trt.Runtime(TRT_LOGGER)

    engine_info = trt_gm._run_on_acc_0.engine.__getstate__()[0]
    engine = get_engine_from_encoded_engine(engine_info[3], runtime)

    exp_program2 = pre_export_lowering(exp_program2, settings)
    exp_program2 = exp_program2.run_decompositions(
        get_decompositions(settings.enable_experimental_decompositions)
    )
    new_gm = exp_program2.module()
    new_gm = post_lowering(new_gm, settings)

    # construct_refit_mapping interprets whatever module it is handed, so it has to be
    # handed the same subgraph the engine above was built from. refit_module_weights
    # always partitions first and maps each accelerated submodule; this test was the
    # only caller passing a whole, un-partitioned module. That only worked because the
    # model happened to be fully convertible: on Turing (SM 7.5) TensorRT-RTX cannot
    # serve resnet18's FP32 fc GEMM, so capability partitioning routes it to PyTorch and
    # the engine does not contain it -- while the un-partitioned module still does, with
    # no partitioner in construct_refit_mapping to fall back to. Partition here the same
    # way compile_module does, so the mapping matches the engine on either architecture.
    num_supported_ops, total_ops = partitioning.get_graph_converter_support(
        new_gm, settings.torch_executed_ops
    )
    partitioned_gm, _ = partitioning.fast_partition(
        new_gm,
        min_block_size=min_block_size,
        torch_executed_ops=settings.torch_executed_ops,
        skip_fusion=(num_supported_ops == total_ops),
    )
    mapping = construct_refit_mapping(partitioned_gm._run_on_acc_0, trt_input, settings)

    refitter = trt.Refitter(engine, TRT_LOGGER)
    weight_list = refitter.get_all_weights()
    for weight in weight_list:
        assertions.assertTrue(
            weight in mapping,
            msg=f"Weight is not found in mapping. Test failed",
        )
    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
@pytest.mark.critical
def test_conv_refit_with_weightmap():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1)

        def forward(self, x):
            return self.conv(x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_batch_norm_refit_one_engine_with_weightmap():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1)
            self.bn = nn.BatchNorm2d(3)

        def forward(self, x):
            return self.bn(self.conv(x))

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_batch_norm_refit_one_engine_without_weightmap():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1)
            self.bn = nn.BatchNorm2d(3)

        def forward(self, x):
            return self.bn(self.conv(x))

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
@pytest.mark.parametrize("saved", [False, True])
def test_refit_full_compilation_below_min_block_size(saved, tmpdir):
    # require_full_compilation builds this one-op graph into an engine although
    # min_block_size is larger, so refit has to update that engine, in place or in
    # a saved program. Resource partitioning keeps the engine in a submodule, which
    # refit and save need.
    dtype = convertible_gemm_dtype()
    model = nn.Linear(8, 8).eval().to("cuda", dtype)
    model2 = nn.Linear(8, 8).eval().to("cuda", dtype)
    inputs = [torch.randn((2, 8), dtype=dtype).to("cuda")]
    trt_gm = torchtrt.dynamo.compile(
        torch.export.export(model, tuple(inputs)),
        tuple(inputs),
        require_full_compilation=True,
        enable_resource_partitioning=True,
        immutable_weights=False,
    )
    if saved:
        path = os.path.join(tmpdir, "compiled.ep")
        torchtrt.save(trt_gm, path, arg_inputs=inputs)
        trt_gm = torch.export.load(path)
    exp_program2 = torch.export.export(model2, tuple(inputs))
    refitted = refit_module_weights(trt_gm, exp_program2, in_place=not saved)
    # A skipped refit returns the new graph, which runs the matmul in PyTorch.
    assert not any(
        node.target in (torch.ops.aten.linear.default, torch.ops.aten.addmm.default)
        for node in refitted.graph.nodes
    )
    torch.testing.assert_close(refitted(*inputs), model2(*inputs), rtol=1e-2, atol=1e-2)
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_with_too_few_ops_in_tensorrt():
    # The new graph has fewer TensorRT operations than min_block_size, so it has no
    # engine to take its weights. An in-place refit would keep the old ones, so it
    # fails; any other refit returns the new graph, which runs in PyTorch.
    class MatMul(nn.Module):
        def __init__(self, relus):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
            self.relus = relus

        def forward(self, x):
            x = x @ self.w
            for _ in range(self.relus):
                x = torch.relu(x)
            return x

    dtype = convertible_gemm_dtype()
    inputs = [torch.randn((2, 8), dtype=dtype).to("cuda")]
    trt_gm = torchtrt.dynamo.compile(
        torch.export.export(MatMul(2).eval().to("cuda", dtype), tuple(inputs)),
        tuple(inputs),
        min_block_size=3,
        immutable_weights=False,
    )
    new_model = MatMul(0).eval().to("cuda", dtype)
    new_weights = torch.export.export(new_model, tuple(inputs))
    with pytest.raises(AssertionError, match=r"fewer than min_block_size \(3\)"):
        refit_module_weights(trt_gm, new_weights, in_place=True)
    refitted = refit_module_weights(trt_gm, new_weights, in_place=False)
    torch.testing.assert_close(refitted(*inputs), new_model(*inputs))
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_batch_norm_refit_fp16_input_fp32_weights():
    # The new weights fold to a scale above the float16 range, unlike the weights
    # the engine was built with.
    model = nn.BatchNorm2d(3).eval().to("cuda")
    model2 = nn.BatchNorm2d(3).eval().to("cuda")
    with torch.no_grad():
        model2.weight.fill_(1000.0)
        model2.running_var.fill_(1e-4)
    inputs = [(1e-3 * torch.randn((1, 3, 8, 8))).half().to("cuda")]
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    torch.testing.assert_close(
        new_trt_gm(*inputs), exp_program2.module()(*inputs), rtol=1e-2, atol=1e-2
    )
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_dynamic_group_norm_refit_from_static_export():
    model = nn.GroupNorm(32, 64).eval().to("cuda")
    model2 = nn.GroupNorm(32, 64).eval().to("cuda")
    with torch.no_grad():
        model2.weight.normal_()
    inputs = [torch.randn((2, 64, 16, 16)).to("cuda")]
    exp_program = torch.export.export(
        model,
        tuple(inputs),
        dynamic_shapes=({3: torch.export.Dim("width", min=8, max=64)},),
    )
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        arg_inputs=[
            torchtrt.Input(
                min_shape=(2, 64, 16, 8),
                opt_shape=(2, 64, 16, 16),
                max_shape=(2, 64, 16, 64),
            )
        ],
        min_block_size=1,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    torch.testing.assert_close(
        new_trt_gm(*inputs), exp_program2.module()(*inputs), rtol=1e-3, atol=1e-3
    )
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_with_weightmap():
    model = models.resnet18(pretrained=False).eval().to("cuda")
    model2 = models.resnet18(pretrained=True).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not importlib.util.find_spec("transformers"),
    "transformers is required to run this test",
)
@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_one_engine_bert_with_weightmap():
    from transformers import BertModel

    inputs = [
        torch.randint(0, 2, (1, 14), dtype=torch.int32).to("cuda"),
    ]
    model = BertModel.from_pretrained("bert-base-uncased").eval().to("cuda")
    model2 = BertModel.from_pretrained("bert-base-uncased").eval().to("cuda")
    nn.init.xavier_normal_(model2.embeddings.word_embeddings.weight)
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        if not isinstance(expected_output, torch.Tensor) or not isinstance(
            refitted_output, torch.Tensor
        ):
            continue
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.torch_tensorrt_runtime,
    "Torch-TensorRT C++ runtime is not available",
)
@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_inline_runtime_with_weightmap(tmpdir):

    trt_ep_path = os.path.join(tmpdir, "compiled.ep")
    model = models.resnet18(pretrained=False).eval().to("cuda")
    model2 = models.resnet18(pretrained=True).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs), strict=False)
    exp_program2 = torch.export.export(model2, tuple(inputs), strict=False)

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )
    torchtrt.save(trt_gm, trt_ep_path, arg_inputs=inputs, retrace=True)
    trt_gm = torch.export.load(trt_ep_path)

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )

    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_python_runtime_with_weightmap():
    model = models.resnet18(pretrained=False).eval().to("cuda")
    model2 = models.resnet18(pretrained=True).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )

    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_multiple_engine_with_weightmap():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 12, 3, padding=1)
            self.bn = nn.BatchNorm2d(12)
            self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
            self.fc1 = nn.Linear(12 * 56 * 56, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = F.relu(x)
            x = self.bn(x)
            x = F.max_pool2d(x, (2, 2))
            x = self.conv2(x)
            x = F.relu(x)
            x = F.max_pool2d(x, (2, 2))
            x = torch.flatten(x, 1)
            return self.fc1(x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")

    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    torch_executed_ops = {"torch.ops.aten.convolution.default"}
    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
        torch_executed_ops=torch_executed_ops,
        reuse_cached_engines=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
@pytest.mark.parametrize("use_fast_partitioner", [True, False])
def test_refit_preserves_torch_executed_modules_partitioning(use_fast_partitioner):
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 12, 3, padding=1)
            self.bn = nn.BatchNorm2d(12)
            self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
            self.fc1 = nn.Linear(12 * 56 * 56, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = F.relu(x)
            x = self.bn(x)
            x = F.max_pool2d(x, (2, 2))
            x = self.conv2(x)
            x = F.relu(x)
            x = F.max_pool2d(x, (2, 2))
            x = torch.flatten(x, 1)
            return self.fc1(x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")

    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
        torch_executed_modules=["torch.nn.modules.conv.Conv2d"],
        use_fast_partitioner=use_fast_partitioner,
        reuse_cached_engines=False,
    )

    def partition_layout(gm):
        # Get the partition layout, ignoring guard fns, which are stripped by refit_module_weights
        return {
            name: type(mod).__name__
            for name, mod in gm.named_children()
            if not isinstance(mod, torch.export._unlift.GuardsFn)
        }

    original_layout = partition_layout(trt_gm)

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    assertions.assertEqual(partition_layout(new_trt_gm), original_layout)

    # Check the output
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
@pytest.mark.parametrize("offload_module_to_cpu", [False, True])
def test_refit_global_partitioner_updates_top_module_state(offload_module_to_cpu):
    class net(nn.Module):
        def __init__(self, rows=2):
            super().__init__()
            self.register_buffer("w", torch.randn(2, 8))
            self.p = nn.Parameter(torch.randn(rows, 8))
            self.b = nn.Parameter(torch.randn(2, 8))

        def forward(self, x):
            # The PyTorch muls read w + 1, folded into a constant, and p from the top
            # module. The add runs in TensorRT and reads b.
            return torch.ops.aten.mul.Tensor(x, self.w + 1) * self.p + self.b

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((2, 8)).to("cuda")]
    expected = model2(*inputs)

    trt_gm = torchtrt.dynamo.compile(
        torch.export.export(model, tuple(inputs)),
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
        torch_executed_ops={"torch.ops.aten.mul.Tensor"},
        use_fast_partitioner=False,
        reuse_cached_engines=False,
        offload_module_to_cpu=offload_module_to_cpu,
    )
    assertions.assertTrue(
        any("_run_on_acc" in name for name, _ in trt_gm.named_children())
    )
    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=torch.export.export(model2, tuple(inputs)),
        arg_inputs=inputs,
    )
    torch.testing.assert_close(new_trt_gm(*inputs), expected)

    # p broadcasts, so a (1, 8) p exports the same graph, but it cannot replace a (2, 8) one.
    model3 = net(rows=1).eval().to("cuda")
    with pytest.raises(AssertionError, match="not compatible"):
        refit_module_weights(
            compiled_module=trt_gm,
            new_weight_module=torch.export.export(model3, tuple(inputs)),
        )

    torch._dynamo.reset()


@pytest.mark.unit
def test_refit_multiple_engine_with_weightmap_cpu_offload():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 12, 3, padding=1)
            self.bn = nn.BatchNorm2d(12)
            self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
            self.fc1 = nn.Linear(12 * 56 * 56, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = F.relu(x)
            x = self.bn(x)
            x = F.max_pool2d(x, (2, 2))
            x = self.conv2(x)
            x = F.relu(x)
            x = F.max_pool2d(x, (2, 2))
            x = torch.flatten(x, 1)
            return self.fc1(x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")

    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    torch_executed_ops = {"torch.ops.aten.convolution.default"}
    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
        torch_executed_ops=torch_executed_ops,
        reuse_cached_engines=False,
        offload_module_to_cpu=True,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )
    model2.cuda()
    # Check the output
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_without_weightmap():
    model = models.resnet18(pretrained=True).eval().to("cuda")
    model2 = models.resnet18(pretrained=False).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not importlib.util.find_spec("transformers"),
    "transformers is required to run this test",
)
@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_one_engine_bert_without_weightmap():
    from transformers import BertModel

    inputs = [
        torch.randint(0, 2, (1, 14), dtype=torch.int32).to("cuda"),
    ]
    model = BertModel.from_pretrained("bert-base-uncased").eval().to("cuda")
    model2 = BertModel.from_pretrained("bert-base-uncased").eval().to("cuda")
    nn.init.xavier_normal_(model2.embeddings.word_embeddings.weight)
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        if not isinstance(expected_output, torch.Tensor) or not isinstance(
            refitted_output, torch.Tensor
        ):
            continue
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.torch_tensorrt_runtime,
    "Torch-TensorRT C++ runtime is not available",
)
@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_inline_runtime_without_weightmap(tmpdir):
    trt_ep_path = os.path.join(tmpdir, "compiled.ep")
    model = models.resnet18(pretrained=True).eval().to("cuda")
    model2 = models.resnet18(pretrained=False).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )
    torchtrt.save(trt_gm, trt_ep_path, arg_inputs=inputs)
    trt_gm = torch.export.load(trt_ep_path)
    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not importlib.util.find_spec("torchvision"),
    "torchvision is not installed",
)
@pytest.mark.unit
def test_refit_one_engine_python_runtime_without_weightmap():
    model = models.resnet18(pretrained=True).eval().to("cuda")
    model2 = models.resnet18(pretrained=False).eval().to("cuda")
    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )

    # Clean up model env
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_rejects_weights_of_another_shape():
    dtype = convertible_gemm_dtype()
    weight_dtype = trt.DataType.HALF if dtype == torch.float16 else trt.DataType.FLOAT
    inputs = (torch.randn(4, 8, device="cuda", dtype=dtype),)
    trt_gm = torchtrt.dynamo.compile(
        torch.export.export(
            torch.nn.Linear(8, 16, bias=False).cuda().to(dtype), inputs
        ),
        inputs,
        min_block_size=1,
        immutable_weights=False,
    )
    with pytest.raises(
        AssertionError,
        match=f"holds 128 {weight_dtype}, the new weight is 256 {weight_dtype}",
    ):
        refit_module_weights(
            compiled_module=trt_gm,
            new_weight_module=torch.export.export(
                torch.nn.Linear(8, 32, bias=False).cuda().to(dtype), inputs
            ),
            arg_inputs=inputs,
        )


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_multiple_engine_without_weightmap():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 12, 3, padding=1)
            self.bn = nn.BatchNorm2d(12)
            self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
            self.fc1 = nn.Linear(12 * 56 * 56, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = F.relu(x)
            x = self.bn(x)
            x = F.max_pool2d(x, (2, 2))
            x = self.conv2(x)
            x = F.relu(x)
            x = F.max_pool2d(x, (2, 2))
            x = torch.flatten(x, 1)
            return self.fc1(x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")

    inputs = [torch.randn((1, 3, 224, 224)).to("cuda")]
    min_block_size = 1
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    torch_executed_ops = {"torch.ops.aten.convolution.default"}
    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=min_block_size,
        immutable_weights=False,
        torch_executed_ops=torch_executed_ops,
        reuse_cached_engines=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    # Check the output
    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@unittest.skipIf(
    not is_tensorrt_rtx_version_supported("1.7"),
    "Refittable cumsum requires TensorRT-RTX 1.7 or newer",
)
@pytest.mark.unit
def test_refit_cumsum():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 12, 3, padding=1)
            self.fc1 = nn.Linear(12 * 16 * 16, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = F.relu(x)
            x = torch.flatten(x, 1)
            x = torch.cumsum(self.fc1(x), 1)
            x = x**2
            return x

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((1, 3, 16, 16)).to("cuda")]
    model(*inputs)
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))
    with torchtrt.logging.debug():
        trt_gm = torchtrt.dynamo.compile(
            exp_program,
            tuple(inputs),
            min_block_size=1,
            immutable_weights=False,
        )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    model2.to("cuda")
    expected_outputs, refitted_outputs = exp_program2.module()(*inputs), new_trt_gm(
        *inputs
    )
    for expected_output, refitted_output in zip(expected_outputs, refitted_outputs):
        assertions.assertTrue(
            torch.allclose(expected_output, refitted_output, 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        # Clean up model env

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_weight_read_by_several_layers():
    class net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 6)

        def forward(self, x):
            return self.fc1(x) + self.fc1(2 * x) * self.fc1(3 * x)

    model = net().eval().to("cuda")
    model2 = net().eval().to("cuda")
    inputs = [torch.randn((2, 3, 4)).to("cuda")]
    exp_program = torch.export.export(model, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))
    trt_gm = torchtrt.dynamo.compile(
        exp_program,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
        deduplicate_weights=True,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
    )

    assertions.assertTrue(
        torch.allclose(model2(*inputs), new_trt_gm(*inputs), 1e-2, 1e-2),
        "Refit Result is not correct. Refit failed",
    )
    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_refit_input_written_through_returned_alias():
    class InputWrittenThroughAlias(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 4)

        def forward(self, x):
            return x[...].add_(self.fc1(x))

    model = InputWrittenThroughAlias().eval().to("cuda")
    model2 = InputWrittenThroughAlias().eval().to("cuda")
    x = torch.randn((2, 4)).to("cuda")
    # Export rejects an in-place write into a view of an input when grad mode is on.
    with torch.no_grad():
        exp_program = torch.export.export(model, (x.clone(),))
        exp_program2 = torch.export.export(model2, (x.clone(),))
        trt_gm = torchtrt.dynamo.compile(
            exp_program,
            (x.clone(),),
            min_block_size=1,
            immutable_weights=False,
        )

        new_trt_gm = refit_module_weights(
            compiled_module=trt_gm,
            new_weight_module=exp_program2,
            arg_inputs=[x.clone()],
        )

        x_expected, x_refitted = x.clone(), x.clone()
        assertions.assertTrue(
            torch.allclose(model2(x_expected), new_trt_gm(x_refitted), 1e-2, 1e-2),
            "Refit Result is not correct. Refit failed",
        )
        assertions.assertTrue(
            torch.allclose(x_expected, x_refitted, 1e-2, 1e-2),
            "The input written through the alias was not updated",
        )

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
@pytest.mark.parametrize(
    "complex_output", [False, True], ids=["real_out", "complex_out"]
)
@pytest.mark.parametrize("dynamic_batch", [False, True])
@pytest.mark.parametrize(
    "use_complex_decomposition", [False, True], ids=["legacy", "decomp"]
)
def test_complex_buffer_refit(
    use_complex_decomposition, dynamic_batch, complex_output, caplog
):
    """Refit a model whose weights include a complex-valued buffer (e.g. RoPE freqs).

    Exercises the combined complex_graph_detection + refit_module_weights path:
      - complex get_attr buffer is unpacked to real by the lowering pass
      - complex placeholder input goes through view_as_real at the TRT boundary
      - after refitting with new frequencies the output matches the new model
    """
    if use_complex_decomposition and not has_complex_decomposition():
        pytest.skip("decompose_complex_in_graph requires torch>=2.14.dev")

    class ComplexFreqModel(nn.Module):
        def __init__(self, freqs: torch.Tensor):
            super().__init__()
            self.register_buffer("freqs", freqs.cuda())

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            out = z * self.freqs
            return out if complex_output else torch.view_as_real(out)

    SEQ, DIM = 8, 32

    def make_freqs() -> torch.Tensor:
        angles = torch.rand(SEQ, DIM // 2)
        return torch.polar(torch.ones_like(angles), angles).cuda()

    freqs1 = make_freqs()
    freqs2 = make_freqs()

    model1 = ComplexFreqModel(freqs1).eval()
    model2 = ComplexFreqModel(freqs2).eval()

    shape = (3, SEQ, DIM // 2) if dynamic_batch else (SEQ, DIM // 2)
    z = torch.randn(shape, dtype=torch.complex64).cuda()
    inputs = [z]

    dynamic_shapes = (
        ({0: torch.export.Dim("batch", min=1, max=4)},) if dynamic_batch else None
    )
    exp_program1 = torch.export.export(
        model1, tuple(inputs), dynamic_shapes=dynamic_shapes
    )
    exp_program2 = torch.export.export(
        model2, tuple(inputs), dynamic_shapes=dynamic_shapes
    )

    trt_gm = torchtrt.dynamo.compile(
        exp_program1,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
        use_complex_decomposition=use_complex_decomposition,
    )

    with caplog.at_level(logging.INFO, logger="torch_tensorrt.dynamo._refit"):
        new_trt_gm = refit_module_weights(
            compiled_module=trt_gm,
            new_weight_module=exp_program2,
            arg_inputs=inputs,
            verify_output=True,
        )
    assert "Refitting Succeed!" in caplog.text

    expected_output = exp_program2.module()(*inputs)
    refitted_output = new_trt_gm(*inputs)

    assertions.assertTrue(
        torch.allclose(expected_output, refitted_output, atol=1e-2, rtol=1e-2),
        "Refit with complex buffer failed: output mismatch after refit",
    )

    if dynamic_batch:
        for batch_size in (1, 4):
            other_z = torch.randn(
                batch_size, SEQ, DIM // 2, dtype=torch.complex64, device="cuda"
            )
            torch.testing.assert_close(
                new_trt_gm(other_z), model2(other_z), atol=1e-2, rtol=1e-2
            )

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_complex_buffer_with_real_param_refit():
    """Refit a model that mixes a complex buffer with a real nn.Linear weight.

    Verifies that Stage 3 slice-matching for complex buffer constants coexists
    correctly with ordinary weight-name-map entries for real parameters.
    After refitting both the frequencies and the projection matrix, the output
    should match the new model exactly.
    """

    SEQ, DIM = 8, 32

    class ComplexRotateAndProject(nn.Module):
        def __init__(self, freqs: torch.Tensor):
            super().__init__()
            self.register_buffer("freqs", freqs.cuda())
            self.proj = nn.Linear(DIM, DIM, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            rotated = z * self.freqs  # complex mul, (SEQ, DIM//2)
            r = torch.view_as_real(rotated)  # (SEQ, DIM//2, 2)
            flat = r.reshape(z.shape[0], -1)  # (SEQ, DIM)
            return self.proj(flat)  # (SEQ, DIM) real output

    def make_freqs() -> torch.Tensor:
        angles = torch.rand(SEQ, DIM // 2)
        return torch.polar(torch.ones_like(angles), angles).cuda()

    model1 = ComplexRotateAndProject(make_freqs()).eval().cuda()
    model2 = ComplexRotateAndProject(make_freqs()).eval().cuda()

    z = torch.randn(SEQ, DIM // 2, dtype=torch.complex64).cuda()
    inputs = [z]

    exp_program1 = torch.export.export(model1, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program1,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    expected_output = exp_program2.module()(*inputs)
    refitted_output = new_trt_gm(*inputs)

    assertions.assertTrue(
        torch.allclose(expected_output, refitted_output, atol=1e-2, rtol=1e-2),
        "Refit with complex buffer + real param failed: output mismatch",
    )

    torch._dynamo.reset()


@unittest.skipIf(
    not torch_trt.ENABLED_FEATURES.refit,
    "Refit feature is not supported in Python 3.13 or higher",
)
@pytest.mark.unit
def test_dual_complex_buffer_refit():
    """Refit a model with two independent complex buffers.

    Ensures Stage 3 value-based matching correctly distinguishes the real and
    imaginary slices of freqs_a from those of freqs_b when both are unpacked to
    separate _unpacked_complex state-dict entries with the same shape.
    """

    SEQ, DIM = 8, 32

    class DualComplexFreqModel(nn.Module):
        def __init__(self, freqs_a: torch.Tensor, freqs_b: torch.Tensor):
            super().__init__()
            self.register_buffer("freqs_a", freqs_a.cuda())
            self.register_buffer("freqs_b", freqs_b.cuda())

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            ra = torch.view_as_real(z * self.freqs_a)  # (SEQ, DIM//2, 2)
            rb = torch.view_as_real(z * self.freqs_b)  # (SEQ, DIM//2, 2)
            return ra + rb  # real output

    def make_freqs() -> torch.Tensor:
        angles = torch.rand(SEQ, DIM // 2)
        return torch.polar(torch.ones_like(angles), angles).cuda()

    model1 = DualComplexFreqModel(make_freqs(), make_freqs()).eval()
    model2 = DualComplexFreqModel(make_freqs(), make_freqs()).eval()

    z = torch.randn(SEQ, DIM // 2, dtype=torch.complex64).cuda()
    inputs = [z]

    exp_program1 = torch.export.export(model1, tuple(inputs))
    exp_program2 = torch.export.export(model2, tuple(inputs))

    trt_gm = torchtrt.dynamo.compile(
        exp_program1,
        tuple(inputs),
        min_block_size=1,
        immutable_weights=False,
    )

    new_trt_gm = refit_module_weights(
        compiled_module=trt_gm,
        new_weight_module=exp_program2,
        arg_inputs=inputs,
        verify_output=True,
    )

    expected_output = exp_program2.module()(*inputs)
    refitted_output = new_trt_gm(*inputs)

    assertions.assertTrue(
        torch.allclose(expected_output, refitted_output, atol=1e-2, rtol=1e-2),
        "Refit with dual complex buffers failed: output mismatch",
    )

    torch._dynamo.reset()
