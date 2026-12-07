# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import base64
import contextlib
import copy
import io
import logging
import operator
import pickle
import sys
import warnings

import pytest
import torch
import torch.nn as nn
import torch_tensorrt
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering import pre_export_lowering
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import _copy_program
from torch_tensorrt.dynamo.lowering.passes.nodeclassifier import (
    WEIGHT_MAGNITUDE,
    record_weight_magnitudes,
)
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    trace_intermediate_node_outputs,
)
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import SERIALIZED_METADATA_IDX


@pytest.mark.unit
@pytest.mark.critical
def test_no_pytorch_autocast():
    class NoPytorchAutocastModel(nn.Module):
        def __init__(self):
            super(NoPytorchAutocastModel, self).__init__()
            self.conv1 = nn.Conv2d(
                in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1
            )
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(
                in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1
            )
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(16 * 8 * 8, 10)

        def forward(self, x):
            out1 = self.conv1(x)
            out2 = self.relu1(out1)
            out3 = self.pool1(out2)
            out4 = self.conv2(out3)
            out5 = self.relu2(out4)
            out6 = self.pool2(out5)
            out7 = self.flatten(out6)
            out8 = self.fc1(out7)
            out9 = torch.add(out8, out8)
            return x, out1, out2, out3, out4, out5, out6, out7, out8, out9

    model = NoPytorchAutocastModel().cuda().eval()
    BS = 8
    inputs = (torch.randn((BS, 3, 32, 32), dtype=torch.float32, device="cuda"),)
    ep = torch.export.export(model, inputs)
    calibration_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*inputs), batch_size=BS, shuffle=False
    )

    with torch_tensorrt.dynamo.Debugger(
        "graphs",
        logging_dir=".",
        engine_builder_monitor=False,
    ):
        trt_autocast_mod = torch_tensorrt.compile(
            ep.module(),
            arg_inputs=inputs,
            min_block_size=1,
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
            autocast_excluded_nodes={"^conv1$", "relu"},
            autocast_excluded_ops={"torch.ops.aten.flatten.using_ints"},
            autocast_max_output_threshold=512,
            autocast_max_depth_of_reduction=None,
            autocast_calibration_dataloader=calibration_dataloader,
        )

        autocast_outs = trt_autocast_mod(*inputs)
        pytorch_outs = model(*inputs)

        should_be_fp32 = [
            autocast_outs[0],
            autocast_outs[1],
            autocast_outs[2],
            autocast_outs[5],
            autocast_outs[7],
        ]
        should_be_fp16 = [
            autocast_outs[3],
            autocast_outs[4],
            autocast_outs[6],
            autocast_outs[8],
            autocast_outs[9],
        ]
        assert all(
            a.dtype == torch.float32 for a in should_be_fp32
        ), "Some Autocast outputs are not float32!"
        assert all(
            a.dtype == torch.float16 for a in should_be_fp16
        ), "Some Autocast outputs are not float16!"
        for i, (a, w) in enumerate(zip(autocast_outs, pytorch_outs)):
            assert torch.allclose(
                a.to(torch.float32), w.to(torch.float32), atol=1e-2, rtol=1e-2
            ), f"Autocast and Pytorch outputs do not match! autocast_outs[{i}] = {a}, pytorch_outs[{i}] = {w}"


@pytest.mark.unit
@pytest.mark.critical
def test_trace_without_autocast_then_compile_with_autocast(caplog):
    class TupleMetadataModel(nn.Module):
        def forward(self, x):
            return torch.nn.functional.max_pool2d(x, kernel_size=2, stride=2)

    model = TupleMetadataModel().cuda().eval()
    inputs = (torch.randn((2, 3, 8, 8), dtype=torch.float32, device="cuda"),)

    # trace() applies one-shot decompositions by default. Some decomposed operators
    # carry tuple-valued meta["val"], which compile(..., enable_autocast=True) must
    # handle before it reruns decompositions for the autocast-inserted nodes.
    ep = torch_tensorrt.dynamo.trace(model, inputs)
    assert any(
        isinstance(node.meta.get("val"), tuple)
        for node in ep.graph.nodes
        if node.op == "call_function"
    )
    with caplog.at_level(logging.WARNING):
        compiled = torch_tensorrt.dynamo.compile(
            ep,
            arg_inputs=inputs,
            min_block_size=1,
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
        )
    assert any(
        record.levelno == logging.WARNING
        and "The exported program was already decomposed" in record.getMessage()
        for record in caplog.records
    )

    actual = compiled(*inputs)
    expected = model(*inputs)
    torch.testing.assert_close(
        actual.to(torch.float32),
        expected,
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.unit
@pytest.mark.critical
def test_whole_pytorch_autocast():
    class WholePytorchAutocastModel(nn.Module):
        def __init__(self):
            super(WholePytorchAutocastModel, self).__init__()
            self.conv1 = nn.Conv2d(
                in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1
            )
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(
                in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1
            )
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(16 * 8 * 8, 10)

        def forward(self, x):
            with torch.autocast(x.device.type, enabled=True, dtype=torch.float16):
                out1 = self.conv1(x)
                out2 = self.relu1(out1)
                out3 = self.pool1(out2)
                out4 = self.conv2(out3)
                out5 = self.relu2(out4)
                out6 = self.pool2(out5)
                out7 = self.flatten(out6)
                out8 = self.fc1(out7)
                out9 = torch.log(
                    torch.abs(out8) + 1
                )  # log is fp32 due to Pytorch Autocast requirements
                return x, out1, out2, out3, out4, out5, out6, out7, out8, out9

    model = WholePytorchAutocastModel().cuda().eval()
    BS = 4
    inputs = (torch.randn((BS, 3, 32, 32), dtype=torch.float32, device="cuda"),)
    ep = torch.export.export(model, inputs)
    calibration_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*inputs), batch_size=BS, shuffle=False
    )

    with torch_tensorrt.dynamo.Debugger(
        "graphs",
        logging_dir=".",
        engine_builder_monitor=False,
    ):
        trt_autocast_mod = torch_tensorrt.dynamo.compile(
            ep,
            arg_inputs=inputs,
            min_block_size=1,
            # Torch-TensorRT's autocast doesn't affect layers inside Pytorch autocast
            enable_autocast=True,
            autocast_low_precision_type=torch.bfloat16,
            autocast_excluded_nodes={"^conv1$", "relu"},
            autocast_excluded_ops={"torch.ops.aten.flatten.using_ints"},
            autocast_max_output_threshold=512,
            autocast_max_depth_of_reduction=None,
            autocast_calibration_dataloader=calibration_dataloader,
        )

        autocast_outs = trt_autocast_mod(*inputs)
        pytorch_outs = model(*inputs)

        should_be_fp32 = [autocast_outs[0], autocast_outs[9]]
        should_be_fp16 = [autocast_outs[i] for i in range(1, 9)]
        assert all(
            a.dtype == torch.float32 for a in should_be_fp32
        ), "Some Autocast outputs are not float32!"
        assert all(
            a.dtype == torch.float16 for a in should_be_fp16
        ), "Some Autocast outputs are not float16!"
        for i, (a, w) in enumerate(zip(autocast_outs, pytorch_outs)):
            assert torch.allclose(
                a.to(torch.float32), w.to(torch.float32), atol=1e-2, rtol=1e-2
            ), f"Autocast and Pytorch outputs do not match! autocast_outs[{i}] = {a}, pytorch_outs[{i}] = {w}"


@pytest.mark.unit
@pytest.mark.critical
def test_mixed_pytorch_autocast():
    class MixedPytorchAutocastModel(nn.Module):
        def __init__(self):
            super(MixedPytorchAutocastModel, self).__init__()
            self.conv1 = nn.Conv2d(
                in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1
            )
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(
                in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1
            )
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(16 * 8 * 8, 10)

        def forward(self, x):
            out1 = self.conv1(x)
            out2 = self.relu1(out1)
            out3 = self.pool1(out2)
            out4 = self.conv2(out3)
            out5 = self.relu2(out4)
            out6 = self.pool2(out5)
            out7 = self.flatten(out6)
            with torch.autocast(x.device.type, enabled=True, dtype=torch.float16):
                out8 = self.fc1(out7)
                out9 = torch.log(
                    torch.abs(out8) + 1
                )  # log is fp32 due to Pytorch Autocast requirements
            return x, out1, out2, out3, out4, out5, out6, out7, out8, out9

    model = MixedPytorchAutocastModel().cuda().eval()
    BS = 2
    inputs = (torch.randn((BS, 3, 32, 32), dtype=torch.float32, device="cuda"),)
    ep = torch.export.export(model, inputs)
    calibration_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*inputs), batch_size=BS, shuffle=False
    )

    with torch_tensorrt.dynamo.Debugger(
        "graphs",
        logging_dir=".",
        engine_builder_monitor=False,
    ):
        trt_autocast_mod = torch_tensorrt.compile(
            ep.module(),
            arg_inputs=inputs,
            min_block_size=1,
            # Torch-TensorRT's autocast doesn't affect layers inside Pytorch autocast
            enable_autocast=True,
            autocast_low_precision_type=torch.bfloat16,
            autocast_excluded_nodes={"^conv1$", "relu"},
            autocast_excluded_ops={"torch.ops.aten.flatten.using_ints"},
            autocast_max_output_threshold=512,
            autocast_max_depth_of_reduction=None,
            autocast_calibration_dataloader=calibration_dataloader,
        )

        autocast_outs = trt_autocast_mod(*inputs)
        pytorch_outs = model(*inputs)

        should_be_fp32 = [
            autocast_outs[0],
            autocast_outs[1],
            autocast_outs[2],
            autocast_outs[5],
            autocast_outs[7],
            autocast_outs[9],
        ]
        should_be_fp16 = [
            autocast_outs[8],
        ]
        should_be_bf16 = [autocast_outs[3], autocast_outs[4], autocast_outs[6]]
        assert all(
            a.dtype == torch.float32 for a in should_be_fp32
        ), "Some Autocast outputs are not float32!"
        assert all(
            a.dtype == torch.float16 for a in should_be_fp16
        ), "Some Autocast outputs are not float16!"
        assert all(
            a.dtype == torch.bfloat16 for a in should_be_bf16
        ), "Some Autocast outputs are not bfloat16!"
        for i, (a, w) in enumerate(zip(autocast_outs, pytorch_outs)):
            assert torch.allclose(
                a.to(torch.float32), w.to(torch.float32), atol=1e-2, rtol=1e-2
            ), f"Autocast and Pytorch outputs do not match! autocast_outs[{i}] = {a}, pytorch_outs[{i}] = {w}"


@pytest.mark.unit
@pytest.mark.critical
def test_nested_pytorch_autocast():
    class NestedPytorchAutocastModel(nn.Module):
        def __init__(self):
            super(NestedPytorchAutocastModel, self).__init__()
            self.conv1 = nn.Conv2d(
                in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1
            )
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(
                in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1
            )
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(16 * 8 * 8, 10)

        def forward(self, x, y):
            out1 = self.conv1(
                x
            )  # fp32 because of "^conv1$" in `autocast_excluded_nodes`
            out2 = self.relu1(
                out1
            )  # fp32 because of "relu" in `autocast_excluded_nodes`
            out3 = self.pool1(out2)  # bf16
            out4 = self.conv2(out3)  # bf16
            out5 = self.relu2(
                out4
            )  # fp32 because of "relu" in `autocast_excluded_nodes`
            out6 = self.pool2(out5)  # bf16
            out7 = self.flatten(
                out6
            )  # fp32 because of `torch.ops.aten.flatten.using_ints` in `autocast_excluded_ops`
            # Respect the precisions in the pytorch autocast context
            with torch.autocast(x.device.type, enabled=True, dtype=torch.float32):
                out8 = self.fc1(out7)  # fp32
                with torch.autocast(x.device.type, enabled=False):
                    out9 = torch.sub(out8.half(), y)  # fp16
                    out10 = torch.add(out9, out9)  # fp16
            with torch.autocast(x.device.type, enabled=True, dtype=torch.float16):
                out11 = torch.log(
                    torch.abs(out10) + 1
                )  # fp32 because Pytorch Autocast requires `log` to be fp32
            return x, out1, out2, out3, out4, out5, out6, out7, out8, out9, out10, out11

    model = NestedPytorchAutocastModel().cuda().eval()
    inputs = (
        torch.randn((1, 3, 32, 32), dtype=torch.float32, device="cuda"),
        torch.randn((1,), dtype=torch.float16, device="cuda"),
    )
    ep = torch.export.export(model, inputs)
    calibration_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*inputs), batch_size=2, shuffle=False
    )

    with torch_tensorrt.dynamo.Debugger(
        "graphs",
        logging_dir=".",
        engine_builder_monitor=False,
    ):
        trt_autocast_mod = torch_tensorrt.dynamo.compile(
            ep,
            arg_inputs=inputs,
            min_block_size=1,
            # Torch-TensorRT's autocast doesn't affect layers inside Pytorch autocast
            enable_autocast=True,
            autocast_low_precision_type=torch.bfloat16,
            autocast_excluded_nodes={"^conv1$", "relu"},
            autocast_excluded_ops={"torch.ops.aten.flatten.using_ints"},
            autocast_max_output_threshold=512,
            autocast_max_depth_of_reduction=None,
            autocast_calibration_dataloader=calibration_dataloader,
        )

        autocast_outs = trt_autocast_mod(*inputs)
        pytorch_outs = model(*inputs)

        should_be_fp32 = [
            autocast_outs[0],
            autocast_outs[1],
            autocast_outs[2],
            autocast_outs[5],
            autocast_outs[7],
            autocast_outs[8],
            autocast_outs[11],
        ]
        should_be_fp16 = [autocast_outs[9], autocast_outs[10]]
        should_be_bf16 = [autocast_outs[3], autocast_outs[4], autocast_outs[6]]
        assert all(
            a.dtype == torch.float32 for a in should_be_fp32
        ), "Some Autocast outputs are not float32!"
        assert all(
            a.dtype == torch.float16 for a in should_be_fp16
        ), "Some Autocast outputs are not float16!"
        assert all(
            a.dtype == torch.bfloat16 for a in should_be_bf16
        ), "Some Autocast outputs are not bfloat16!"
        for i, (a, w) in enumerate(zip(autocast_outs, pytorch_outs)):
            assert torch.allclose(
                a.to(torch.float32), w.to(torch.float32), atol=1e-2, rtol=1e-2
            ), f"Autocast and Pytorch outputs do not match! autocast_outs[{i}] = {a}, pytorch_outs[{i}] = {w}"


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "split",
    [
        lambda y: torch.chunk(y, 2, dim=-1),
        lambda y: torch.split(y, 16, dim=-1),
        lambda y: torch.unbind(y.view(4, 2, 16), dim=1),
    ],
    ids=["chunk", "split", "unbind"],
)
def test_autocast_ops_with_list_outputs(split):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 32)

        def forward(self, x):
            a, b = split(self.linear(x))
            return a * b

    model = Model().cuda().eval()
    x = torch.randn(4, 16, device="cuda")
    ep = torch.export.export(model, (x,))
    trt_model = torch_tensorrt.dynamo.compile(
        ep,
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    out = trt_model(x)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.float(), model(x), rtol=1e-2, atol=1e-2)

    # An excluded op that reads a list element must get float32 inputs:
    # 300 * 300 overflows float16.
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.fill_(300.0)
    ep = torch.export.export(model, (x,))
    trt_model = torch_tensorrt.dynamo.compile(
        ep,
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={"torch.ops.aten.mul.Tensor"},
    )
    out = trt_model(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, model(x))


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "split",
    [
        lambda y: torch.chunk(y, 2, dim=-1),
        lambda y: torch.split(y, 16, dim=-1),
        lambda y: torch.unbind(y.view(4, 2, 16), dim=1),
    ],
    ids=["chunk", "split", "unbind"],
)
def test_autocast_calibration_checks_values_through_list_outputs(split):
    class Model(nn.Module):
        def forward(self, x):
            # The multiply feeding the list op and the one reading its elements
            # both overflow float16.
            y = x * 300.0
            a, b = split(y * y)
            return a * b / 8.1e9

    model = Model().cuda().eval()
    x = torch.ones(4, 32, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x), model(x))


@pytest.mark.unit
@pytest.mark.parametrize(
    "indices",
    [
        lambda y: torch.max(y, dim=-1)[1],
        lambda y: torch.topk(y, 2, dim=-1).indices,
    ],
    ids=["max", "topk"],
)
def test_autocast_calibration_keeps_large_indices_exact(indices):
    class Model(nn.Module):
        def forward(self, x):
            # Indices above 2048 cannot be stored exactly in float16.
            return indices(x * 2.0) + 1

    model = Model().cuda().eval()
    x = torch.randn(256, 4096, device="cuda") * 1000.0
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x), model(x))


@pytest.mark.unit
@pytest.mark.parametrize("calibrate", [True, False])
def test_autocast_names_torch_cond_as_unsupported(calibrate):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16)

        def forward(self, x):
            y = self.linear(x)
            # Only inside the branch do the values leave the float16 range.
            return torch.cond(
                y.sum() > -1e9, lambda t: t * 1e5 / 1e5, lambda t: -t, (y,)
            )

    model = Model().cuda().eval()
    x = torch.randn(4, 16, device="cuda")
    loader = torch.utils.data.DataLoader([(x,)], batch_size=None) if calibrate else None
    with pytest.raises(RuntimeError, match="does not support models with torch.cond"):
        torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=[x],
            min_block_size=1,
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
            autocast_calibration_dataloader=loader,
        )


@pytest.mark.unit
def test_autocast_calibrates_0_dim_values_across_batches():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.affine = nn.Parameter(torch.tensor([2.0, 0.5]))

        def forward(self, x):
            # unbind of a 1-D tensor and sum give 0-dim values.
            scale, shift = self.affine.unbind(0)
            return x * scale + shift + x / x.sum()

    model = Model().cuda().eval()
    x = torch.rand(4, 16, device="cuda") + 1.0
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,), (x * 2.0,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_depth_rule_reads_one_calibration_batch():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8, 4))

        def forward(self, x):
            # The matmul reduces over 8 values, whatever the number of batches.
            return (x.amax(dim=(0, 1)) * 1e-3) @ self.weight

    x = torch.randn(2, 3, 8, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_max_depth_of_reduction=10,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,), (x,)], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().cuda().eval(), (x,)), settings)
    assert "matmul" not in settings._autocast_calibrated_high_precision_nodes


@pytest.mark.unit
@pytest.mark.parametrize("long_first", [True, False], ids=["long_first", "short_first"])
def test_autocast_depth_rule_sees_the_longest_calibration_batch(long_first):
    class Attention(nn.Module):
        def forward(self, q, k, v):
            # The second matmul reduces over the sequence length.
            return torch.softmax(q @ k.transpose(-1, -2), dim=-1) @ v

    def batch(length, scale):
        q = torch.randn(1, length, 8, device="cuda") * scale
        return q, torch.randn(1, length, 8, device="cuda"), torch.randn_like(q)

    # The short batch has the larger probabilities, the long one the deeper reduction.
    short, long = batch(4, 3.0), batch(32, 0.01)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_max_depth_of_reduction=16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [long, short] if long_first else [short, long], batch_size=None
        ),
    )
    length = torch.export.Dim("length", min=2, max=64)
    exported = torch.export.export(
        Attention().cuda().eval(),
        short,
        dynamic_shapes=({1: length}, {1: length}, {1: length}),
    )
    pre_export_lowering(exported, settings)
    high_precision_nodes = settings._autocast_calibrated_high_precision_nodes
    assert "matmul" not in high_precision_nodes
    assert "matmul_1" in high_precision_nodes


@pytest.mark.unit
@pytest.mark.parametrize("max_depth_of_reduction", [None, 2])
def test_autocast_calibration_of_outputs_of_different_ranks(max_depth_of_reduction):
    class Model(nn.Module):
        def forward(self, x):
            return torch.squeeze(x, 1) @ torch.ones(4, 4, device=x.device)

    dim = torch.export.Dim("dim", min=1, max=8)
    batches = [
        (torch.randn(2, 1, 4, device="cuda"),),
        (torch.randn(2, 3, 4, device="cuda"),),
    ]
    exported = torch.export.export(
        Model().eval(),
        (torch.randn(2, 3, 4, device="cuda"),),
        dynamic_shapes=({1: dim},),
    )
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_max_depth_of_reduction=max_depth_of_reduction,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            batches, batch_size=None
        ),
    )
    # squeeze gives shape (2, 4) for the first batch and (2, 3, 4) for the second, so
    # the depth rule cannot tell which dims matmul reduces. The range rule needs no
    # shapes.
    if max_depth_of_reduction is None:
        pre_export_lowering(exported, settings)
    else:
        with pytest.raises(ValueError, match="different ranks"):
            pre_export_lowering(exported, settings)


@pytest.mark.unit
def test_autocast_calibration_measures_each_batch_as_it_runs():
    class Model(nn.Module):
        def forward(self, x):
            # x.float() returns x itself, so its value is the batch tensor.
            return x.float() * 1e-5

    class RefilledBuffer(torch.utils.data.IterableDataset):
        # A data loader can fill one buffer for every batch.
        def __iter__(self):
            buffer = torch.empty(4, device="cuda")
            for value in (1e5, 1.0, 1.0):
                buffer.fill_(value)
                yield (buffer,)

    model = Model().eval()
    inputs = [torch.full((4,), 1e5, device="cuda")]
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, tuple(inputs)),
        arg_inputs=inputs,
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            RefilledBuffer(), batch_size=None
        ),
    )
    # In float16, the multiply would read inf for an input of 1e5.
    torch.testing.assert_close(trt_model(*inputs), model(*inputs))


@pytest.mark.unit
def test_autocast_calibration_measures_a_buffer_view_before_its_update():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(2, 4))

        def forward(self, x):
            past = self.cache[0]
            out = past * 2 + x
            # Like a static cache, the buffer changes later in the same forward.
            self.cache[0].copy_(x * 100)
            return out

    x = torch.ones(4, device="cuda")
    magnitudes, _ = trace_intermediate_node_outputs(
        torch.export.export(Model().cuda().eval(), (x,)).module(), [(x,)]
    )
    assert magnitudes["select"] == 0.0


def _calibrate_with_a_late_rank(rank: int, store: str) -> None:
    import time

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", store=dist.FileStore(store, 2), rank=rank, world_size=2
    )
    group = dist.group.WORLD.group_name

    class Model(nn.Module):
        def forward(self, x):
            y = torch.ops._c10d_functional.all_reduce.default(x, "sum", group)
            return torch.ops._c10d_functional.wait_tensor.default(y) * 1e-5

    x = torch.tensor([1.0 if rank == 0 else 1e5])
    gm = torch.export.export(Model(), (x,)).module()
    if rank == 1:
        # Rank 0 runs the all_reduce first and has to wait for this rank to join.
        time.sleep(1)
    magnitudes, _ = trace_intermediate_node_outputs(gm, [(x,)])
    dist.destroy_process_group()
    assert magnitudes["all_reduce"] == 100001.0, magnitudes


@pytest.mark.unit
def test_autocast_calibration_measures_a_collective_once_it_is_done(tmp_path):
    torch.multiprocessing.spawn(
        _calibrate_with_a_late_rank, args=(str(tmp_path / "store"),), nprocs=2
    )


@pytest.mark.unit
def test_autocast_does_not_cast_a_collective_before_its_wait():
    from torch_tensorrt.dynamo.lowering.passes.rule_based_autocast import (
        rule_based_autocast,
    )

    class Model(nn.Module):
        def forward(self, x):
            y = torch.ops._c10d_functional.all_reduce.default(x, "sum", "0")
            return torch.ops._c10d_functional.wait_tensor.default(y) * 2.0

    gm = torch.export.export(Model(), (torch.randn(4, 8),)).graph_module
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={torch.ops._c10d_functional.all_reduce.default},
    )
    gm = rule_based_autocast(gm, settings)
    wait = next(
        n
        for n in gm.graph.nodes
        if n.target == torch.ops._c10d_functional.wait_tensor.default
    )
    # The all_reduce stays in float32, and the wait must get its output uncast.
    assert wait.args[0].target == torch.ops._c10d_functional.all_reduce.default


@pytest.mark.unit
def test_autocast_calibration_waits_for_the_gpu_once_per_batch():
    # Reading each node's largest value as it runs would make the host wait for the
    # GPU at every node of every batch.
    class Model(nn.Module):
        def forward(self, x):
            return torch.relu(x @ x.T) * 2 + x.sum()

    x = torch.randn(8, 8, device="cuda")
    gm = torch.export.export(Model().eval(), (x,)).module()
    batches = [(torch.randn(8, 8, device="cuda"),) for _ in range(3)]
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            magnitudes, _ = trace_intermediate_node_outputs(gm, batches)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    syncs = [str(w.message) for w in caught if "synchroniz" in str(w.message)]
    assert len(syncs) == len(batches), syncs
    assert magnitudes["relu"] == max(
        float(torch.relu(b @ b.T).max()) for (b,) in batches
    )


@pytest.mark.unit
def test_autocast_calibration_reads_a_batch_before_the_loader_refills_it():
    class Model(nn.Module):
        def forward(self, x):
            return x.to("cuda", non_blocking=True) * 1e-5

    class PinnedRefill(torch.utils.data.IterableDataset):
        # A loader can refill one pinned buffer on the host for every batch. The copy
        # to the GPU waits behind the work queued before it, so it reads the next
        # batch unless calibration waits for the GPU before asking for one.
        def __iter__(self):
            buffer = torch.empty(4, pin_memory=True)
            busy = torch.full((2048, 2048), 2048**-1, device="cuda")
            for value in (1e5, 1.0, 1.0):
                buffer.fill_(value)
                for _ in range(10):
                    busy = busy @ busy
                yield (buffer,)

    gm = torch.export.export(Model().eval(), (torch.empty(4, pin_memory=True),))
    loader = torch.utils.data.DataLoader(PinnedRefill(), batch_size=None)
    # The first run in a process can wait for the GPU while CUDA sets up, which
    # lets the copy finish before the refill anyway.
    for _ in range(2):
        magnitudes, _ = trace_intermediate_node_outputs(gm.module(), loader)
        assert magnitudes["mul"] == 1.0


@pytest.mark.unit
def test_autocast_calibration_counts_an_overflow_to_inf():
    class Model(nn.Module):
        def forward(self, x):
            return x * 2 * 0.5

    # In float16, x * 2 is the largest finite value in the first batch and inf in
    # the second. The range rule keeps the op that reads it in high precision.
    first, second = (
        torch.full((4,), v, dtype=torch.float16, device="cuda")
        for v in (32752.0, 40000.0)
    )
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_max_output_threshold=65504,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(first,), (second,)], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().eval(), (first,)), settings)
    assert "mul_1" in settings._autocast_calibrated_high_precision_nodes


@pytest.mark.unit
@pytest.mark.parametrize(
    "dtype", [torch.float8_e5m2, torch.uint16], ids=["float8", "uint16"]
)
def test_autocast_calibrates_types_without_abs(dtype):
    # float8_e5m2 has no nan_to_num or amax kernel, and uint16 none for abs or amax.
    class Model(nn.Module):
        def forward(self, x):
            return x.to(dtype).float() * 2

    x = torch.tensor([0.0, 1.0, 1024.0, 3.0], device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # 1024 is above the default threshold of 512, so the multiply stays in float32.
    assert "mul" in settings._autocast_calibrated_high_precision_nodes


def _quantize_float8(x):
    scale = x.abs().amax() / 448
    return [(x / scale).to(torch.float8_e4m3fn), scale]


@pytest.mark.unit
def test_autocast_calibrates_a_list_of_float8_data_and_its_scale():
    # Calibration gives the graph each batch as one tuple.
    graph = torch.fx.Graph()
    x = graph.call_function(operator.getitem, (graph.placeholder("batch"), 0))
    out = graph.call_function(_quantize_float8, (x,))
    data, scale = (graph.call_function(operator.getitem, (out, i)) for i in (0, 1))
    graph.output(
        graph.call_function(torch.mul, (graph.call_method("float", (data,)), scale))
    )
    gm = torch.fx.GraphModule(nn.Module(), graph)
    x = torch.tensor([1.0, -2000.0, 3.0])
    magnitudes, _ = trace_intermediate_node_outputs(gm, [(x,)])
    # The data reaches 448, the largest float8_e4m3fn value, and the scale is 4.5.
    assert magnitudes["_quantize_float8"] == 448


@pytest.mark.unit
def test_autocast_calibrates_a_cpu_program_with_a_bool_mask():
    class Model(nn.Module):
        def forward(self, x, mask):
            return x * torch.chunk(mask, 2)[0].float()

    # The program and the calibration batch stay on the CPU.
    model = Model().eval()
    x, mask = torch.randn(4, 8), torch.rand(8, 8) > 0.5
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x, mask)),
        arg_inputs=[x, mask],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x, mask)], batch_size=None
        ),
    )
    out = trt_model(x.cuda(), mask.cuda())
    torch.testing.assert_close(out.float().cpu(), model(x, mask), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_calibrates_a_list_output_on_two_devices():
    class Model(nn.Module):
        def forward(self, x, y):
            a, b = torch._foreach_add([x * 1.0, y * 1.0], 2.0)
            return a * 3.0, b * 3.0

    y = torch.randn(2, 4)
    y[0, 0] = 1000.0
    inputs = (torch.randn(2, 4, device="cuda"), y)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [inputs], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().eval(), inputs), settings)
    # Only the CPU tensor holds a value above the default threshold of 512. The range
    # rule reads the list of _foreach_add at the multiply of the GPU input too.
    assert "mul" in settings._autocast_calibrated_high_precision_nodes


@pytest.mark.unit
def test_autocast_depth_of_reduction_reads_a_recorded_convolution_weight():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = nn.Parameter(torch.randn(2, 8, 4, 3, 3))

        def forward(self, x):
            # unbind makes the weight a recorded value instead of a parameter.
            return nn.functional.conv2d(torch.relu(x), self.weights.unbind(0)[0])

    x = torch.randn(1, 4, 16, 16, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_max_depth_of_reduction=8,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().cuda().eval(), (x,)), settings)
    # 4 input channels times a 3x3 kernel is a reduction depth of 36.
    assert "conv2d" in settings._autocast_calibrated_high_precision_nodes


@pytest.mark.unit
def test_rule_based_autocast_runs_without_traced_outputs():
    from torch_tensorrt.dynamo.lowering.passes.rule_based_autocast import (
        rule_based_autocast,
    )

    class Model(nn.Module):
        def forward(self, x):
            return torch.relu(x) * 2.0

    gm = torch.export.export(Model(), (torch.randn(4, 8),)).graph_module
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    gm = rule_based_autocast(gm, settings)
    assert torch.ops.aten.to.dtype in [n.target for n in gm.graph.nodes]


@pytest.mark.unit
def test_autocast_runs_without_distributed_support(monkeypatch):
    from torch_tensorrt.dynamo.lowering.passes.rule_based_autocast import (
        rule_based_autocast,
    )

    class Model(nn.Module):
        def forward(self, x):
            return torch.relu(x) * 2.0

    x = torch.randn(4, 8)
    gm = torch.export.export(Model(), (x,)).module()
    # A PyTorch build without distributed support has no _c10d_functional ops.
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    monkeypatch.setattr(torch.ops, "_c10d_functional", object())
    trace_intermediate_node_outputs(gm, [(x,)])
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    gm = rule_based_autocast(gm, settings)
    assert torch.ops.aten.to.dtype in [n.target for n in gm.graph.nodes]


@pytest.mark.unit
def test_autocast_calibration_ignores_indices_at_the_op_feeding_topk():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 1024)

        def forward(self, x):
            return torch.topk(self.linear(x), 8, dim=-1).values

    x = torch.randn(4, 16, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    pre_export_lowering(torch.export.export(Model().cuda().eval(), (x,)), settings)
    # topk's indices reach 1023, but they say nothing about the range of the linear layer.
    assert "linear" not in settings._autocast_calibrated_high_precision_nodes


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_warns_without_calibration_dataloader(caplog):
    class LargeIntermediateModel(nn.Module):
        def forward(self, x):
            # The intermediates exceed the FP16 range, but the output does not.
            y = x * 1000.0
            return torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True)) / 1000.0

    model = LargeIntermediateModel().cuda().eval()
    inputs = (torch.randn((8, 64), dtype=torch.float32, device="cuda"),)
    ep = torch.export.export(model, inputs)

    with caplog.at_level(
        logging.WARNING,
        logger="torch_tensorrt.dynamo.lowering.passes.rule_based_autocast",
    ):
        torch_tensorrt.dynamo.compile(
            ep,
            arg_inputs=inputs,
            min_block_size=1,
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
        )
    assert any("autocast_calibration_dataloader" in r.message for r in caplog.records)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.skipif(
    not torch_tensorrt.ENABLED_FEATURES.torch_tensorrt_runtime,
    reason="Refit of a loaded program needs the Torch-TensorRT C++ runtime",
)
def test_autocast_saves_calibrated_precisions_not_calibration_data(tmp_path):
    class MaskedScores(nn.Module):
        def __init__(self, fill):
            super(MaskedScores, self).__init__()
            self.linear = nn.Linear(16, 16)
            self.fill = nn.Parameter(torch.tensor(fill))

        def forward(self, x, mask):
            # A -1e9 fill is out of the float16 range, so the calibration data
            # keeps these nodes in float32.
            return torch.softmax(self.linear(x) + (1.0 - mask) * self.fill, dim=-1)

    inputs = (
        torch.randn((2, 8, 16), dtype=torch.float32, device="cuda"),
        (torch.rand((2, 8, 16), device="cuda") > 0.3).float(),
    )
    batch = torch.randn((64, 8, 16), dtype=torch.float32, device="cuda")
    batch_mask = (torch.rand((64, 8, 16), device="cuda") > 0.3).float()
    calibration_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(batch, batch_mask), batch_size=2
    )
    model = MaskedScores(-1e9).cuda().eval()
    trt_autocast_mod = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=inputs,
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=calibration_dataloader,
        immutable_weights=False,
    )

    (engine,) = [
        m for m in trt_autocast_mod.modules() if isinstance(m, TorchTensorRTModule)
    ]
    encoded = engine._pack_engine_info()[SERIALIZED_METADATA_IDX]
    # Every saved program carries this metadata, so it must not carry the batch.
    settings = TorchTensorRTModule.decode_metadata(encoded)["settings"]
    assert settings.autocast_calibration_dataloader is None
    metadata = base64.b64decode(encoded)
    assert len(metadata) < batch.nbytes
    assert batch[0, 0, :16].cpu().numpy().tobytes() not in metadata

    # Refit cannot change the engine's precisions. An in-memory refit with weights
    # that calibration would treat differently must keep the recorded choice, and
    # so must refit after save and load.
    small_fill = MaskedScores(-1.0).cuda().eval()
    small_fill.load_state_dict(model.state_dict() | {"fill": torch.tensor(-1.0)})
    refitted = torch_tensorrt.dynamo.refit_module_weights(
        trt_autocast_mod, torch.export.export(small_fill, inputs), arg_inputs=inputs
    )
    assert torch.allclose(
        refitted(*inputs).to(torch.float32), small_fill(*inputs), atol=1e-3, rtol=1e-3
    ), "In-memory refit does not match PyTorch!"

    path = tmp_path / "model.ep"
    torch_tensorrt.save(refitted, path, arg_inputs=list(inputs))
    new_model = MaskedScores(-1e9).cuda().eval()
    refitted = torch_tensorrt.dynamo.refit_module_weights(
        torch_tensorrt.load(path),
        torch.export.export(new_model, inputs),
        arg_inputs=inputs,
    )
    assert torch.allclose(
        refitted(*inputs).to(torch.float32), new_model(*inputs), atol=1e-3, rtol=1e-3
    ), "Refit after load does not match PyTorch!"


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_refuses_calibrated_precisions_for_another_graph():
    class LinearModel(nn.Module):
        def __init__(self):
            super(LinearModel, self).__init__()
            self.linear = nn.Linear(16, 16)

        def forward(self, x):
            return self.linear(x)

    inputs = (torch.randn((2, 16), dtype=torch.float32, device="cuda"),)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        _autocast_calibrated_high_precision_nodes=frozenset({"not_in_this_graph"}),
    )
    with pytest.raises(RuntimeError, match="not_in_this_graph"):
        pre_export_lowering(
            torch.export.export(LinearModel().cuda().eval(), inputs), settings
        )


@pytest.mark.unit
def test_autocast_leaves_the_exported_program_unchanged():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)

        # Named like a Python builtin, which a plain copy of the graph renames.
        def forward(self, input):
            return torch.relu(self.conv(input))

    x = torch.randn(1, 3, 16, 16, device="cuda")
    ep = torch.export.export(Model().cuda().eval(), (x,))
    graph = ep.graph_module.print_readable(print_output=False)
    torch_tensorrt.dynamo.compile(
        ep,
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    assert ep.graph_module.print_readable(print_output=False) == graph


@pytest.mark.unit
def test_copy_program_keeps_node_names():
    class Model(nn.Module):
        # Named like a Python builtin. A plain copy of the graph renames it to max_1,
        # which moves the node of x.max() from max_1 to max_2.
        def forward(self, x, max):
            return torch.minimum(x, max) * x.max()

    ep = torch.export.export(Model(), (torch.randn(4), torch.randn(4)))
    names = [n.name for n in ep.graph.nodes]
    assert [n.name for n in _copy_program(ep).graph.nodes] == names


@pytest.mark.unit
def test_autocast_excluded_ops_accepts_op_overloads():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x):
            return torch.flatten(self.linear(x), 1)

    model = Model().cuda().eval()
    x = torch.randn(4, 2, 8, device="cuda")
    trt_model = torch_tensorrt.compile(
        model,
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={torch.ops.aten.flatten.using_ints},
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    out = trt_model(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, model(x), rtol=1e-2, atol=1e-2)

    single = CompilationSettings(autocast_excluded_ops="torch.ops.aten.softmax.int")
    assert single.autocast_excluded_ops == {"torch.ops.aten.softmax.int"}
    assert (
        CompilationSettings(autocast_excluded_ops=None).autocast_excluded_ops == set()
    )
    # Settings pickled by older versions, for example in an engine cache, hold
    # the entries as given.
    old = CompilationSettings()
    old.autocast_excluded_ops = ["torch.ops.aten.softmax.int"]
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.autocast_excluded_ops == {"torch.ops.aten.softmax.int"}


@pytest.mark.unit
def test_autocast_excluded_node_names():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.norm = nn.LayerNorm(16)

        def forward(self, x):
            y = self.norm(self.linear(x)) * 2.0
            return nn.functional.layer_norm(y, (16,))

    x = torch.randn(4, 16, device="cuda")

    def dtypes(**kwargs):
        settings = CompilationSettings(
            enable_autocast=True, autocast_low_precision_type=torch.float16, **kwargs
        )
        ep = pre_export_lowering(
            torch.export.export(Model().cuda().eval(), (x,)), settings
        )
        return {
            n.name: n.meta["val"].dtype
            for n in ep.graph.nodes
            if n.op == "call_function" and isinstance(n.meta.get("val"), torch.Tensor)
        }

    # The nodes layer_norm and layer_norm_1, whose modules are norm and the model.
    by_name = dtypes(autocast_excluded_node_names={".*layer_norm.*"})
    assert by_name["layer_norm"] == by_name["layer_norm_1"] == torch.float32
    assert by_name["linear"] == by_name["mul"] == torch.float16
    # A single pattern given as a string is one pattern, not one per character.
    assert dtypes(autocast_excluded_node_names=".*layer_norm.*") == by_name
    # autocast_excluded_nodes matches only module paths, which here are norm and "".
    by_path = dtypes(autocast_excluded_nodes={".*layer_norm.*"})
    assert by_path["layer_norm"] == by_path["layer_norm_1"] == torch.float16


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "factory",
    [
        lambda x: torch.zeros(x.shape[0], 1, device=x.device),
        lambda x: torch.ones(x.shape[0], 1, device=x.device) - 1.0,
        lambda x: torch.full((x.shape[0], 1), 0.0, device=x.device),
        lambda x: torch.arange(x.shape[0], dtype=torch.float32, device=x.device)[
            :, None
        ]
        * 0.0,
    ],
    ids=["zeros", "ones", "full", "arange"],
)
def test_autocast_factory_ops_keep_their_dtype(factory):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 32)
            self.norm = nn.LayerNorm(32)
            self.conv = nn.Conv1d(1, 4, 3, padding=1)

        def forward(self, x):
            keep = 1.0 - factory(x)
            y = self.norm(self.linear(x) * keep)
            return self.conv(y[:, None, :] * keep[:, :, None])

    model = Model().cuda().eval()
    x = torch.randn(4, 16, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("calibrate", [True, False], ids=["calib", "no_calib"])
@pytest.mark.parametrize(
    "lookup",
    [
        lambda m, x, ids: m.table[ids],
        lambda m, x, ids: m.embedding(ids),
        lambda m, x, ids: m.weight[ids],
        lambda m, x, ids: m.table[ids % 10],
        lambda m, x, ids: torch.gather(x, 1, ids[:, None].expand(-1, 16) % 16),
    ],
    ids=["buffer", "embedding", "parameter", "integer_op", "gather"],
)
def test_autocast_keeps_integer_indices(lookup, calibrate):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.randn(100, 16))
            self.embedding = nn.Embedding(100, 16)
            self.weight = nn.Parameter(torch.randn(100, 16))
            self.linear = nn.Linear(16, 16)

        def forward(self, x, ids):
            return self.linear(x + lookup(self, x, ids))

    model = Model().cuda().eval()
    inputs = (torch.randn(4, 16, device="cuda"), torch.tensor([3, 1, 4, 1]).cuda())
    settings = {}
    if calibrate:
        settings["autocast_calibration_dataloader"] = torch.utils.data.DataLoader(
            [inputs], batch_size=None
        )
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=list(inputs),
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        **settings,
    )
    torch.testing.assert_close(
        trt_model(*inputs).float(), model(*inputs), rtol=1e-2, atol=1e-2
    )


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "to_float",
    [
        lambda ids: ids / 16,
        lambda ids: ids * 0.5,
        lambda ids: torch.sin(ids * 0.1),
        lambda ids: (1.0 - ids % 2) * -1e4,
        lambda ids: ids.float().square(),
    ],
    ids=["div", "mul", "sin", "mask_bias", "float_square"],
)
def test_autocast_integers_that_become_floats(to_float):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(32, 16)

        def forward(self, x, ids):
            y = to_float(ids)
            return self.linear(torch.cat([x + y, y], dim=-1))

    model = Model().cuda().eval()
    inputs = (
        torch.randn(4, 16, device="cuda"),
        torch.randint(0, 400, (4, 16), device="cuda"),
    )
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=list(inputs),
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [inputs], batch_size=None
        ),
    )
    ref = model(*inputs)
    torch.testing.assert_close(
        trt_model(*inputs).float(), ref, rtol=5e-2, atol=5e-2 * ref.abs().max().item()
    )


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_keeps_integer_comparisons_exact():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x, ids):
            # float16 rounds ids above 2048 and makes ids above 65504 inf.
            keep = (ids != 128001).unsqueeze(-1)
            return self.linear(x) * keep

    model = Model().cuda().eval()
    x = torch.randn(1, 6, 8, device="cuda")
    ids = torch.tensor([[5, 2049, 70000, 128001, 128002, 130000]], device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x, ids)),
        arg_inputs=[x, ids],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    torch.testing.assert_close(
        trt_model(x, ids).float(), model(x, ids), rtol=1e-2, atol=1e-2
    )


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_keeps_embedding_bag_offsets():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.bag = nn.EmbeddingBag(5000, 8, mode="sum")

        def forward(self, ids, offsets):
            return self.bag(ids, offsets)

    model = Model().cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        model.bag.weight.copy_(torch.randn(5000, 8, device="cuda", generator=generator))
    ids = torch.randint(0, 5000, (3000,), device="cuda", generator=generator)
    # float16 rounds the offset 2501 to 2500, which moves an id to another bag.
    offsets = torch.tensor([0, 2501], device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (ids, offsets)),
        arg_inputs=[ids, offsets],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    # Autocast runs the bag in float16, which sums float16 rows in float32 and rounds the
    # result. The float32 model differs from that by up to about 0.1 for a 2501-row bag,
    # so compare with PyTorch in float16. An id in the wrong bag changes an element by
    # about 1.6.
    expected = nn.functional.embedding_bag(
        ids, model.bag.weight.half(), offsets, mode="sum"
    )
    torch.testing.assert_close(
        trt_model(ids, offsets), expected, rtol=2**-10, atol=2**-10
    )


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_attention_with_integer_mask():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(16, 48)
            self.out = nn.Linear(16, 16)

        def forward(self, x, mask):
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            bias = (1.0 - mask[:, None, :].to(x.dtype)) * -10000.0
            scores = q @ k.transpose(-1, -2) / 4.0 + bias
            return self.out(scores.softmax(dim=-1) @ v)

    model = Model().cuda().eval()
    mask = torch.ones(2, 8, dtype=torch.int64, device="cuda")
    mask[:, 6:] = 0
    inputs = (torch.randn(2, 8, 16, device="cuda"), mask)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=list(inputs),
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [inputs], batch_size=None
        ),
    )
    torch.testing.assert_close(
        trt_model(*inputs).float(), model(*inputs), rtol=1e-2, atol=1e-2
    )


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("calibrate", [True, False], ids=["calib", "no_calib"])
def test_autocast_combines_masks_from_topk(calibrate):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 4)

        def forward(self, x):
            values, indices = (x * 2).topk(8, dim=-1)
            keep = (indices > 3001) & (values > 0)
            return self.linear(torch.where(keep, values, 0.0))

    def batch():
        # Distinct values that float16 holds exactly, so topk picks the same ones.
        return (
            torch.stack([torch.randperm(4096) for _ in range(4)]).cuda() - 2048
        ) / 2048

    model = Model().cuda().eval()
    batches = [(batch(),), (batch(),)]
    settings = {}
    if calibrate:
        settings["autocast_calibration_dataloader"] = torch.utils.data.DataLoader(
            batches, batch_size=None
        )
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, batches[0]),
        arg_inputs=list(batches[0]),
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        **settings,
    )
    for x in batches:
        torch.testing.assert_close(
            trt_model(*x).float(), model(*x), rtol=1e-2, atol=1e-2
        )


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "masked",
    [
        lambda x, mask: torch.where(
            ~torch.zeros(x.shape, dtype=torch.bool, device=x.device), x, 0.0
        ),
        lambda x, mask: x.masked_fill(mask, 0.0),
        lambda x, mask: torch.where(mask, x, -x),
        lambda x, mask: x + mask * -2.0,
        lambda x, mask: x * torch.where(x > 0, 1.0, 0.5),
    ],
    ids=["factory_mask", "masked_fill", "where", "mask_times_scalar", "comparison"],
)
def test_autocast_keeps_bool_tensors_bool(masked):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.conv = nn.Conv1d(1, 4, 3, padding=1)

        def forward(self, x, mask):
            y = masked(self.linear(x), mask)
            return self.conv(y[:, None, :])

    model = Model().cuda().eval()
    inputs = (torch.randn(4, 16, device="cuda"), torch.rand(4, 16, device="cuda") > 0.5)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, inputs),
        arg_inputs=list(inputs),
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [inputs], batch_size=None
        ),
    )
    torch.testing.assert_close(
        trt_model(*inputs).float(), model(*inputs), rtol=1e-2, atol=1e-2
    )


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_gives_autocast_regions_their_traced_dtypes():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.linear = nn.Linear(64, 16)

        def forward(self, x):
            y = self.conv(x).flatten(2)
            with torch.autocast(x.device.type, enabled=False):
                y = nn.functional.normalize(y.float(), dim=1)
                sim = torch.einsum("bci,bcj->bij", y, y)
            return self.linear(sim)

    model = Model().cuda().eval()
    x = torch.randn(2, 3, 8, 8, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_model_regions():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 64)
            self.norm = nn.LayerNorm(64)
            self.fc2 = nn.Linear(64, 64)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.norm(self.fc1(x) * 1000.0)
                with torch.autocast(x.device.type, enabled=False):
                    h = torch.softmax(h, dim=-1)
                y = self.fc2(h)
            return y.float() + x

    model = Model().cuda().eval()
    x = torch.randn(2, 8, 64, device="cuda")
    kwargs = dict(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
        autocast_excluded_nodes={"^fc2$"},
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(
        torch.export.export(model, (x,)), CompilationSettings(**kwargs)
    )
    vals = {n.target: n.meta.get("val") for n in ep.graph.nodes}
    # Calibration keeps the layer norm, which reads values above 512, in
    # float32.
    assert vals[torch.ops.aten.layer_norm.default].dtype == torch.float32
    # The last linear, fc2, is excluded by the path of its module.
    assert vals[torch.ops.aten.linear.default].dtype == torch.float32
    # Only the nested region with enabled=False is left, and its softmax still
    # runs in float32.
    (region,) = ep.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.wrap_with_autocast
    )
    assert region.args[2] is False
    body = getattr(ep.graph_module, region.args[4].target)
    (softmax,) = body.graph.find_nodes(
        op="call_function", target=torch.ops.aten.softmax.int
    )
    assert softmax.meta["val"].dtype == torch.float32

    # Without a low precision type autocast changes nothing, so the regions stay.
    settings = CompilationSettings(**{**kwargs, "autocast_low_precision_type": None})
    ep = pre_export_lowering(torch.export.export(model, (x,)), settings)
    assert torch.ops.higher_order.wrap_with_autocast in (
        n.target for n in ep.graph.nodes
    )

    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1, **kwargs
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)

    # reclassify_all also inlines the region with enabled=False, so its softmax
    # can run in float16, and an exclusion keeps it in float32.
    kwargs.update(autocast_model_regions="reclassify_all")
    for excluded, dtype in (
        ({torch.ops.aten.softmax.int}, torch.float32),
        (set(), torch.float16),
    ):
        kwargs.update(autocast_excluded_ops=excluded)
        ep = pre_export_lowering(
            torch.export.export(model, (x,)), CompilationSettings(**kwargs)
        )
        assert torch.ops.higher_order.wrap_with_autocast not in (
            n.target for n in ep.graph.nodes
        )
        (softmax,) = ep.graph.find_nodes(
            op="call_function", target=torch.ops.aten.softmax.int
        )
        assert softmax.meta["val"].dtype == dtype
    # The float32 softmax builds like the region kept above, so build only float16.
    kwargs.update(autocast_excluded_ops=set())
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1, **kwargs
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_inline_autocast_regions():
    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        inline_autocast_regions,
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.register_buffer("cache", torch.zeros(4, 8, dtype=torch.float16))

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # A 0-dim tensor leaves the division in the dtype of the linear.
                eight = torch.tensor(8.0, dtype=torch.float64, device=x.device)
                y = self.linear(x) / eight
                # lerp needs its inputs in one dtype, as they had under autocast.
                z = torch.lerp(y, self.cache[pos], 0.5)
            with torch.autocast(x.device.type, dtype=torch.float16):
                # The same 0-dim tensor leaves pow, which autocast casts, in float32.
                # matmul, which autocast casts too, gets the cache in float32.
                z = torch.pow(z, eight) @ self.cache.T
                # Export asserts here that z is float16, which the inlined z is not.
                return z.float()

    x = torch.randn(2, 8, device="cuda")
    pos = torch.tensor([1, 3], device="cuda")
    gm = torch.export.export(Model().cuda().eval(), (x, pos)).graph_module
    inline_autocast_regions(gm)
    # z.float() copied in its region, so it keeps copy=True. The casts that inlining
    # adds at the boundary of a region do not get it.
    casts = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)
    assert [n.args[0].target for n in casts if n.kwargs.get("copy")] == [
        torch.ops.aten.matmul.default
    ]
    nodes = {n.target: n for n in gm.graph.nodes}
    # Under the region the linear and the division ran in float16, now in float32
    # like the inputs of the linear. Autocast does not cast the inputs of a
    # division, so it keeps its float64 divisor.
    div = nodes[torch.ops.aten.div.Tensor]
    assert div.meta["val"].dtype == torch.float32
    assert div.args[1].meta["val"].dtype == torch.float64
    # lerp gets the cache in float32, like y.
    lerp = nodes[torch.ops.aten.lerp.Scalar]
    assert lerp.meta["val"].dtype == torch.float32
    # The second region gets z as the first now gives it, without a cast to float16.
    power = nodes[torch.ops.aten.pow.Tensor_Tensor]
    assert power.args[0] is lerp
    assert power.meta["val"].dtype == torch.float32
    matmul = nodes[torch.ops.aten.matmul.default]
    assert matmul.args[1].meta["val"].dtype == torch.float32
    assert not dict(gm.named_children())


@pytest.mark.unit
@pytest.mark.parametrize("outer", [None, True, False], ids=["top", "in_fp16", "in_off"])
def test_inline_autocast_regions_with_enabled_false(outer):
    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        inline_autocast_regions,
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.register_buffer("exponent", torch.tensor(2.0))

        def forward(self, x):
            region = (
                contextlib.nullcontext()
                if outer is None
                else torch.autocast(x.device.type, dtype=torch.float16, enabled=outer)
            )
            with region:
                with torch.autocast(x.device.type, dtype=torch.float16):
                    y = self.linear(x)
                with torch.autocast(x.device.type, enabled=False):
                    s = torch.softmax(y, -1)
                    # Autocast casts nothing here, so pow keeps float16 under a 0-dim
                    # float32 exponent.
                    p = torch.pow(x.half(), self.exponent)
                    g = s * 2.0
                with torch.autocast(x.device.type, dtype=torch.float16):
                    # A write into a new value of the region above.
                    g.add_(1.0)
                    return (self.linear(g) + p).float()

    x = torch.randn(2, 8, device="cuda")
    model = Model().cuda().eval()
    gm = torch.export.export(model, (x,)).graph_module
    inline_autocast_regions(gm)
    # The region with enabled=False stays, and so does the last one, which writes
    # into its output. Nested, they keep the outer region too.
    regions = gm.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.wrap_with_autocast
    )
    assert [r.args[2] for r in regions] == ([False, True] if outer is None else [outer])

    gm = torch.export.export(model, (x,)).graph_module
    inline_autocast_regions(gm, include_disabled=True)
    assert not dict(gm.named_children())
    # softmax gets y as the inlined linear now gives it, without a cast to float16.
    (softmax,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.softmax.int
    )
    assert softmax.args[0].target == torch.ops.aten.linear.default
    assert softmax.meta["val"].dtype == torch.float32
    (power,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.pow.Tensor_Tensor
    )
    assert power.meta["val"].dtype == torch.float16


@pytest.mark.unit
def test_inline_autocast_regions_matches_input_dtypes_in_disabled_regions():
    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        inline_autocast_regions,
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = self.linear(x)
            with torch.autocast(x.device.type, enabled=False):
                return (y @ x.half().T).float()

    x = torch.randn(2, 8, device="cuda")
    gm = torch.export.export(Model().cuda().eval(), (x,)).graph_module
    inline_autocast_regions(gm, include_disabled=True)
    # The inlined linear gives y in float32, while matmul was traced with its inputs in
    # one dtype, so it gets them cast to the promoted one.
    (matmul,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.matmul.default
    )
    assert {a.meta["val"].dtype for a in matmul.all_input_nodes} == {torch.float32}


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_model_regions_with_mixed_dtypes():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64)
            self.register_buffer("weight", torch.randn(64, 64).half() / 8)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # Autocast gives both inputs of this matmul float16.
                y = self.linear(x) @ self.weight
            # A float16 matmul, so it needs y in float16 too.
            return (y @ self.weight).float()

    model = Model().cuda().eval()
    x = torch.randn(2, 8, 64, device="cuda")
    kwargs = dict(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
        autocast_excluded_nodes={"^linear$"},
    )
    ep = pre_export_lowering(
        torch.export.export(model, (x,)), CompilationSettings(**kwargs)
    )
    assert torch.ops.higher_order.wrap_with_autocast not in (
        n.target for n in ep.graph.nodes
    )

    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1, **kwargs
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_model_regions_casts_an_output_only_for_ops_outside():
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x
            with torch.autocast(x.device.type, dtype=torch.float16):
                z = (y @ x).float()
            # This op outside the regions gets y in float16, as before.
            return z, y.float()

    x = torch.full((2, 2), 256.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*"},
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # Both matmuls stay in float32. x @ x is 131072, above the float16 range, so the
    # second one must not read it through the cast for the op outside.
    z, y = ep.module()(x)
    torch.testing.assert_close(z, x @ x @ x)
    # The op outside gets y in float16, where 131072 is inf.
    torch.testing.assert_close(y, torch.full_like(x, float("inf")))


@pytest.mark.unit
def test_autocast_model_regions_keeps_the_output_for_readers_despite_writes():
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x
            # The next 3 blocks write only into new values.
            with torch.autocast(x.device.type, enabled=False):
                s = y.float().add_(1.0)
            with torch.no_grad():
                t = y.float().add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                a = (y @ x).relu_().float()
            with torch.autocast(x.device.type, dtype=torch.float16):
                b = (y @ x).float()
            y.add_(1.0)
            return a, b, s, t

    x = torch.full((2, 2), 256.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*", "relu.*"},
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # y.add_ runs after the last region reads y, so no write sends y through the
    # cast, where x @ x, which is 131072, would be inf.
    a, b, _, _ = ep.module()(x)
    torch.testing.assert_close(a, x @ x @ x)
    torch.testing.assert_close(b, x @ x @ x)


@pytest.mark.unit
def test_autocast_model_regions_casts_an_output_for_readers_after_a_write():
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x
            with torch.autocast(x.device.type, dtype=torch.float16):
                a = (y @ x).float()
            # _foreach_zero_ returns nothing, so the next region reads y itself.
            torch._foreach_zero_([y])
            with torch.autocast(x.device.type, dtype=torch.float16):
                b = (y @ x).float()
            return a, b

    x = torch.full((2, 2), 256.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*"},
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # The first region reads y before the write, so it gets y as it is, where the
    # cast would be inf. The second reads y after the write into the cast.
    a, b = ep.module()(x)
    torch.testing.assert_close(a, x @ x @ x)
    torch.testing.assert_close(b, torch.zeros_like(x))


@pytest.mark.unit
def test_autocast_model_regions_keeps_the_output_for_readers_after_an_earlier_write():
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                t = x @ x
                t.add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                v = t[:, :1]
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (v @ x[:1]).float()

    x = torch.full((4, 4), 256.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*", "add.*", "slice.*"},
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # add_ writes into t before the second region makes v, so the last region gets v
    # as it is, where the cast of 262145 to float16 would be inf.
    torch.testing.assert_close(ep.module()(x), (x @ x + 1.0)[:, :1] @ x[:1])


@pytest.mark.unit
def test_autocast_model_regions_sees_writes_into_operands_that_share_memory():
    class Model(nn.Module):
        def forward(self, x):
            # broadcast_tensors returns views of x, though its schema does not say so.
            a, b = torch.broadcast_tensors(x, x.T)
            with torch.autocast(x.device.type, dtype=torch.float16):
                v = b[:, :1]
            with torch.autocast(x.device.type, enabled=False):
                a.zero_()
                return v.clone()

    x = torch.full((4, 4), 2.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_ops={
            torch.ops.aten.numpy_T.default,
            torch.ops.aten.broadcast_tensors.default,
        },
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    # a.zero_() writes into the memory of v, so the region keeps its autocast and v
    # is not a cast that misses the write.
    torch.testing.assert_close(ep.module()(x.clone()), torch.zeros(4, 1, device="cuda"))


@pytest.mark.unit
def test_autocast_model_regions_follows_a_long_chain_of_in_place_ops():
    class Model(nn.Module):
        def forward(self, x):
            # Chains of in-place ops as long as the recursion limit: one that the
            # first region returns, and one outside the regions. mul_ keeps the
            # values in the float16 range at any length.
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x
                for _ in range(sys.getrecursionlimit()):
                    y.mul_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                a = (y @ x).float()
            acc = x.clone()
            for _ in range(sys.getrecursionlimit()):
                acc.add_(1.0)
            return a + acc

    x = torch.full((2, 2), 0.25, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    assert torch.ops.higher_order.wrap_with_autocast not in (
        n.target for n in ep.graph.nodes
    )
    torch.testing.assert_close(ep.module()(x).float(), Model()(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_model_regions_analyzes_each_region_once(monkeypatch):
    class Model(nn.Module):
        def forward(self, x):
            h = x * 1.0
            # Each region writes into the output of the region before it, so it asks
            # whether that region gets inlined.
            for _ in range(20):
                with torch.autocast(x.device.type, dtype=torch.float16):
                    h.mul_(0.5)
                    h = h * 1.5
            return h.float()

    module = sys.modules[
        "torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions"
    ]
    can_inline, analyzed = module._can_inline, []
    monkeypatch.setattr(
        module,
        "_can_inline",
        lambda gm, region, *args: analyzed.append(region)
        or can_inline(gm, region, *args),
    )
    x = torch.randn(4, 8, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(torch.export.export(Model(), (x,)), settings)
    assert len(analyzed) == len(set(analyzed)) == 20
    torch.testing.assert_close(ep.module()(x).float(), Model()(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_model_regions_follows_a_chain_of_in_place_ops_once(monkeypatch):
    class Model(nn.Module):
        def __init__(self, length):
            super().__init__()
            self.length = length

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = x @ x
            # A chain of in-place ops in a region, on the output of the region before
            # it, which a later region reads.
            with torch.autocast(x.device.type, dtype=torch.float16):
                for _ in range(self.length):
                    h = h.mul_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (h @ x).float()

    module = sys.modules[
        "torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions"
    ]
    source, followed = module._source, []
    monkeypatch.setattr(
        module, "_source", lambda value: followed.append(value) or source(value)
    )
    x = torch.full((2, 2), 0.25, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    steps = []
    for length in (100, 200):
        followed.clear()
        pre_export_lowering(torch.export.export(Model(length), (x,)), settings)
        steps.append(len(followed))
    # A chain twice as long takes about twice the steps, not four times.
    assert steps[1] < 3 * steps[0]


@torch.library.custom_op("autocast_regions_test::read_first_rows", mutates_args=())
def read_first_rows(t: torch.Tensor) -> torch.Tensor:
    # Reads from the start of the storage, which can lie before the view.
    return t.as_strided(t.shape, t.stride(), 0).clone()


@read_first_rows.register_fake
def _(t: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(t)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    [
        "cache",
        "total",
        "read_view",
        "write_view",
        "dtype_view",
        "output_views",
        "foreach_output_views",
        "foreach_then_read",
        "nested_views",
        "view_of_input",
        "view_then_region_write",
        "read_only_views",
        "storage_read",
        "contiguous_copy",
        "storage_copy",
        "storage_in_place",
        "storage_custom",
        "storage_no_grad",
        "read_in_disabled",
        "nested",
        "after_inlined",
        "nested_float",
        "new_input",
        "read_then_write",
        "write_region_output",
        "write_between_regions",
        "foreach_between_regions",
        "write_in_kept_region",
        "set_between_regions",
        "foreach_in_kept_region",
        "write_between_and_in_region",
        "foreach_then_region_write",
        "no_grad_between_regions",
        "no_grad_in_region",
        "chain",
        "type_as_in_no_grad",
        "dropout_in_no_grad",
        "broadcast_in_no_grad",
        "einsum_write",
        "type_as_in_disabled",
        "no_grad_view_between",
        "no_grad_view_of_outputs",
        "views_then_new_write",
        "set_in_no_grad",
        "set_offset_in_no_grad",
        "type_as_in_reader",
        "type_as_written_later",
        "write_before_disabled",
        "write_disabled_output",
        "to_copy",
        "pow",
        "fresh",
        "disabled_cache",
        "write_inner",
        "write_repeat",
        "dropout_residual",
    ],
)
def test_autocast_model_regions_keeps_values(case, mode="reclassify"):
    class Cache(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.register_buffer("cache", torch.zeros(4, 8, dtype=torch.float16))

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                self.cache.index_copy_(0, pos, self.linear(x).half())
            return self.cache.float()

    class Total(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.register_buffer("total", torch.zeros(1, 8))

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                self.total.add_(self.linear(x))
            return self.total.clone()

    class ReadView(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x.T
                # The view taken before add_ sees what add_ writes into y.
                v = y[:, :2]
                y.add_(1.0)
                return v.float()

    class WriteView(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                y[:, :2].add_(1.0)
                return y.float()

    class DtypeView(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (x.T @ x).view(torch.int32).float()

    class OutputViews(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x.T
                v = y[:, :1]
            v.add_(10.0)
            return y.float()

    class ForeachOutputViews(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:2]
            # y sees what _foreach_add_ writes into v through a list.
            torch._foreach_add_([v], 10.0)
            return y.float()

    class ForeachThenRead(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                # _foreach_add_ returns nothing, so mul reads y itself.
                torch._foreach_add_([y], 1.0)
                return (y * 2.0).float()

    class NestedViews(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x @ x.T
                with torch.autocast(x.device.type, enabled=False):
                    v = y[:, :1]
            v.add_(10.0)
            return y.float()

    # type_as with the same dtype, dropout with train=False and broadcast_tensors
    # return v or a view of it, though their schema does not say so.
    class TypeAsInNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                v.type_as(v).add_(10.0)
            return y.float()

    class DropoutInNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                nn.functional.dropout(v, 0.5, False).add_(10.0)
            return y.float()

    class BroadcastInNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                torch.broadcast_tensors(v)[0].add_(10.0)
            return y.float()

    class EinsumWrite(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                a = self.fc(x)
                # einsum returns a view of a.
                torch.einsum("ij->ji", a).add_(10.0)
                return (a * 2.0).float()

    class TypeAsInDisabled(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.autocast(x.device.type, enabled=False):
                v.type_as(v).add_(10.0)
            return y.float()

    class NoGradViewBetween(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
            with torch.no_grad():
                v = y[:, :1]
            v.add_(10.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (y @ x.T).float()

    class NoGradViewOfOutputs(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                w = v[:, :1]
            w.add_(10.0)
            return y.float()

    class ViewsThenNewWrite(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            # This region writes only into a new value, so it does not write into v.
            with torch.autocast(x.device.type, enabled=False):
                s = v.float().add_(1.0)
            return y.float() + s

    class SetInNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                # set_ gives w the memory of v.
                w = torch.empty_like(v)
                w.set_(v)
                w.add_(10.0)
            return y.float()

    class SetOffsetInNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
            with torch.no_grad():
                w = torch.empty_like(y)
                w.set_(y, 0, y.shape, y.stride())
                w.add_(10.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (y @ x.T).float()

    class TypeAsInReader(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            # type_as copies v here, and the inlined type_as copies v too, so add_
            # does not write into v.
            with torch.autocast(x.device.type, dtype=torch.float16):
                v.type_as(x).add_(10.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (y @ x.T).float()

    class TypeAsWrittenLater(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.autocast(x.device.type, dtype=torch.float16):
                w = v.type_as(x)
            w.add_(10.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (y @ x.T).float()

    class ViewOfInput(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                v = x[:, :2]
            # v sees what add_ writes into x.
            x.add_(1.0)
            return v.float()

    class ViewThenRegionWrite(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.register_buffer("cache", torch.zeros(4, 8))

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                v = self.cache[:2]
            # This region writes into the cache, and v sees the write.
            with torch.autocast(x.device.type, dtype=torch.float16):
                self.cache.index_copy_(0, pos, self.linear(x).float())
            return v.float()

    class ReadOnlyViews(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                a, b = y[:4], y[2:6]
            # Nothing writes into y, so its slices can be separate copies.
            return (a * b).float()

    class StorageRead(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            # as_strided reads all of y through its view v.
            return torch.as_strided(v, (8, 8), (8, 1), 0).float()

    class ContiguousCopy(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            # contiguous() copies the strided v, so c misses the write into v.
            c = v.contiguous()
            v.add_(1.0)
            return c.float()

    class StorageCopy(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            return torch.as_strided_copy(v, (8, 8), (8, 1), 0).float()

    class StorageInPlace(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            return v.as_strided_((8, 8), (8, 1), 0).float()

    class StorageCustom(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[2:6]
            return read_first_rows(v).float()

    class StorageNoGrad(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            with torch.no_grad():
                return torch.as_strided(v, (8, 8), (8, 1), 0).float()

    class ReadInDisabled(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[::2]
            # This region reads only the elements of v, so v can be a separate copy.
            with torch.autocast(x.device.type, enabled=False):
                return v.float().softmax(-1)

    class Nested(Cache):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear(x)
                with torch.autocast(x.device.type, enabled=False):
                    self.cache.index_copy_(0, pos, h)
            return self.cache.float()

    class AfterInlined(Cache):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear(x)
            # This region keeps its autocast and needs h in float16, as before.
            with torch.autocast(x.device.type, dtype=torch.float16):
                self.cache.index_copy_(0, pos, h)
            return self.cache.float()

    class ToCopy(nn.Module):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # The float() copy of the strided y[::2] is contiguous, so view works.
                y = x.T @ x
                return y[::2].float().view(-1)

    class Pow(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("exponent", torch.tensor(65505.0))

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # pow runs in float32, where -1 ** 65505 is -1. In float16 the
                # exponent would round to 65504, which is even.
                return torch.pow(x.sign().half(), self.exponent)

    class DisabledCache(Cache):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, enabled=False):
                self.cache.index_copy_(0, pos, self.linear(x).half())
            return self.cache.float()

    class SetInDisabled(Cache):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, enabled=False):
                w = torch.empty_like(self.cache)
                w.set_(self.cache, 0, self.cache.shape, self.cache.stride())
                w.add_(self.linear(x).half())
            return self.cache.float()

    class Fresh(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(8, 8)
            self.relu = nn.ReLU(inplace=True)
            self.linear2 = nn.Linear(8, 8)

        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # In-place ops on new values that nothing else reads.
                h = self.linear2(self.relu(self.linear1(x)))
                h.add_(1.0).mul_(2.0)
            return h.float()

    class WriteInner(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # inner gets linear1 in float16 and a weight in float32.
                h = torch.inner(self.linear1(x), self.linear2.weight)
                h.add_(1.0)
            return h.float()

    class WriteRepeat(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # repeat_interleave has a data dependent shape here.
                y = torch.repeat_interleave(x, pos + 1, dim=0)
                y.add_(1.0)
                # A write into an input of the model keeps this region.
                x.add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear1(x).float() + y.sum()

    class NewInput(Fresh):
        def forward(self, x, pos):
            # Only the region uses h, a new value, so add_ can write into a cast.
            h = self.linear1(x)
            with torch.autocast(x.device.type, dtype=torch.float16):
                h.add_(1.0)
                return self.linear2(h).float()

    class ReadThenWrite(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # norm and half() read y before div_ writes into it, and keep no
                # view of it.
                y = self.linear1(x).float()
                y.div_(y.norm(dim=-1, keepdim=True) + y.half().abs().max())
                return y

    class WriteRegionOutput(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h.relu_()).float()

    class WriteBetweenRegions(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            h[:, :2].add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class WriteBeforeDisabled(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            h[:, :2].add_(1.0)
            with torch.autocast(x.device.type, enabled=False):
                return self.linear2(h.float())

    class DropoutResidual(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # dropout in eval returns the new value linear1 gives.
                h = nn.functional.dropout(self.linear1(x), 0.5, False)
                h += x
            return h.float()

    class WriteDisabledOutput(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, enabled=False):
                h = self.linear1(x)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h.relu_()).float()

    class ForeachBetweenRegions(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            torch._foreach_add_([h], 1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class WriteInKeptRegion(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            # This region writes into a view of its input, so it keeps its autocast.
            with torch.autocast(x.device.type, dtype=torch.float16):
                h[:, :2].add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class SetBetweenRegions(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            h[:, :2] = 0
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class ForeachInKeptRegion(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            with torch.autocast(x.device.type, dtype=torch.float16):
                torch._foreach_add_([h], 1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class WriteBetweenAndInRegion(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            h[:, :2].add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h.relu_()).float()

    class ForeachThenRegionWrite(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            torch._foreach_add_([h], 1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h.relu_()).float()

    class NoGradBetweenRegions(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            with torch.no_grad():
                h[:, :2].add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(h).float()

    class NoGradInRegion(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            # Export splits this region around the block, and the part that writes
            # into h keeps its autocast.
            with torch.autocast(x.device.type, dtype=torch.float16):
                with torch.no_grad():
                    h.add_(1.0)
                y = self.linear2(h)
            return y.float() + h.float()

    class Chain(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
            # Only this region reads h, so it can write into h and is inlined too.
            # mul runs in float32 too, so the cast of g is a copy.
            with torch.autocast(x.device.type, dtype=torch.float16):
                g = h.relu_() * 2.0
            g[:, :2].add_(1.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return self.linear2(g).float()

    class NestedFloat(Fresh):
        def forward(self, x, pos):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.linear1(x)
                # Under reclassify this region keeps its autocast. It gets h in
                # float16, as traced, also when linear1 runs in float32, so float()
                # still copies h. Inlined under reclassify_all, float() keeps its copy.
                with torch.autocast(x.device.type, enabled=False):
                    y = h.float()
                    y.add_(1.0)
                return (self.linear2(y) + h).float()

    models = {
        "cache": (
            Cache,
            {"autocast_excluded_ops": {torch.ops.aten.index_copy_.default}},
        ),
        "total": (Total, {}),
        "read_view": (ReadView, {"autocast_excluded_node_names": {"^add_$"}}),
        "write_view": (WriteView, {"autocast_excluded_node_names": {"^add_$"}}),
        "dtype_view": (DtypeView, {}),
        "output_views": (
            OutputViews,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "foreach_output_views": (
            ForeachOutputViews,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "foreach_then_read": (
            ForeachThenRead,
            {"autocast_excluded_node_names": {"matmul.*"}},
        ),
        "nested_views": (
            NestedViews,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "view_of_input": (
            ViewOfInput,
            {"autocast_excluded_ops": {torch.ops.aten.add_.Tensor}},
        ),
        "view_then_region_write": (ViewThenRegionWrite, {}),
        "read_only_views": (
            ReadOnlyViews,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "storage_read": (
            StorageRead,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "contiguous_copy": (
            ContiguousCopy,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "storage_copy": (
            StorageCopy,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "storage_in_place": (
            StorageInPlace,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "storage_custom": (
            StorageCustom,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "storage_no_grad": (
            StorageNoGrad,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "read_in_disabled": (
            ReadInDisabled,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "nested": (
            Nested,
            {"autocast_excluded_ops": {torch.ops.aten.index_copy_.default}},
        ),
        "after_inlined": (AfterInlined, {}),
        "nested_float": (NestedFloat, {"autocast_excluded_node_names": {"^linear$"}}),
        "new_input": (NewInput, {}),
        "read_then_write": (ReadThenWrite, {}),
        "write_region_output": (WriteRegionOutput, {}),
        "write_disabled_output": (WriteDisabledOutput, {}),
        # In the next 11 cases linear1 runs in float32, so its cast to float16 is a copy.
        "write_between_regions": (
            WriteBetweenRegions,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "foreach_between_regions": (
            ForeachBetweenRegions,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "write_in_kept_region": (
            WriteInKeptRegion,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "set_between_regions": (
            SetBetweenRegions,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "foreach_in_kept_region": (
            ForeachInKeptRegion,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "write_between_and_in_region": (
            WriteBetweenAndInRegion,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "foreach_then_region_write": (
            ForeachThenRegionWrite,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "no_grad_between_regions": (
            NoGradBetweenRegions,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "no_grad_in_region": (
            NoGradInRegion,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        "chain": (
            Chain,
            {
                "autocast_excluded_nodes": {"^linear1$"},
                "autocast_excluded_ops": {torch.ops.aten.mul.Tensor},
            },
        ),
        "write_before_disabled": (
            WriteBeforeDisabled,
            {"autocast_excluded_nodes": {"^linear1$"}},
        ),
        # slice stays in float16, so autocast adds no casts around the no_grad block.
        "no_grad_view_between": (
            NoGradViewBetween,
            {"autocast_excluded_node_names": {"matmul.*"}},
        ),
        "no_grad_view_of_outputs": (
            NoGradViewOfOutputs,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "views_then_new_write": (
            ViewsThenNewWrite,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "set_in_no_grad": (
            SetInNoGrad,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "set_offset_in_no_grad": (
            SetOffsetInNoGrad,
            {"autocast_excluded_node_names": {"matmul.*"}},
        ),
        # type_as and add_ stay in float32, so no cast that autocast adds hides a
        # write into v.
        "type_as_in_reader": (
            TypeAsInReader,
            {
                "autocast_excluded_node_names": {
                    "matmul.*",
                    "slice.*",
                    "type_as.*",
                    "add.*",
                }
            },
        ),
        "type_as_written_later": (
            TypeAsWrittenLater,
            {
                "autocast_excluded_node_names": {
                    "matmul.*",
                    "slice.*",
                    "type_as.*",
                    "add.*",
                }
            },
        ),
        "type_as_in_no_grad": (
            TypeAsInNoGrad,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "dropout_in_no_grad": (
            DropoutInNoGrad,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "broadcast_in_no_grad": (
            BroadcastInNoGrad,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "einsum_write": (EinsumWrite, {"autocast_excluded_nodes": {"^fc$"}}),
        "type_as_in_disabled": (
            TypeAsInDisabled,
            {"autocast_excluded_node_names": {"matmul.*", "slice.*"}},
        ),
        "to_copy": (ToCopy, {}),
        "pow": (Pow, {"autocast_excluded_ops": {torch.ops.aten.pow.Tensor_Tensor}}),
        "disabled_cache": (DisabledCache, {}),
        "set_in_disabled": (SetInDisabled, {}),
        "dropout_residual": (DropoutResidual, {}),
        "fresh": (Fresh, {}),
        "write_inner": (WriteInner, {}),
        "write_repeat": (WriteRepeat, {}),
    }
    cls, kwargs = models[case]
    model = cls().cuda().eval()

    def inputs(i):
        x = torch.randn(
            1, 8, device="cuda", generator=torch.Generator("cuda").manual_seed(i)
        )
        return x, torch.tensor([i], device="cuda")

    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions=mode,
        **kwargs,
    )
    ep = pre_export_lowering(
        torch.export.export(copy.deepcopy(model), inputs(0)), settings
    )
    # A region keeps its autocast when inlining would change its values. Under
    # reclassify, regions with enabled=False (args[2]) always keep theirs.
    kept = any(
        n.target == torch.ops.higher_order.wrap_with_autocast
        and (n.args[2] or mode == "reclassify_all")
        for n in ep.graph.nodes
    )
    inlined = (
        "new_input",
        "read_then_write",
        "write_region_output",
        "write_between_regions",
        "foreach_between_regions",
        "set_between_regions",
        "foreach_then_region_write",
        "no_grad_between_regions",
        "chain",
        "no_grad_view_between",
        "views_then_new_write",
        "write_before_disabled",
        "to_copy",
        "read_only_views",
        "nested_float",
        "read_in_disabled",
        "type_as_in_reader",
        "type_as_written_later",
        "write_inner",
        "dropout_residual",
        "set_offset_in_no_grad",
    )
    if mode == "reclassify":
        inlined += ("disabled_cache",)
    else:
        # Under reclassify, the region writes into the output of a kept region.
        inlined += ("write_disabled_output",)
    assert kept == (case not in (*inlined, "pow", "fresh"))
    if case in (
        "write_in_kept_region",
        "foreach_in_kept_region",
        "write_between_and_in_region",
        "no_grad_in_region",
    ):
        # Only the region that writes into its input keeps its autocast.
        (region,) = [
            n
            for n in ep.graph.nodes
            if n.target == torch.ops.higher_order.wrap_with_autocast and n.args[2]
        ]
        body = getattr(ep.graph_module, region.args[4].target)
        assert any(
            isinstance(n.target, torch._ops.OpOverload)
            and any(
                a.alias_info is not None and a.alias_info.is_write
                for a in n.target._schema.arguments
            )
            for n in body.graph.nodes
        )
    lowered = ep.module()
    # A second call shows whether the first call's write into a buffer was kept.
    for i in range(2):
        torch.testing.assert_close(
            lowered(*inputs(i)).float(), model(*inputs(i)), rtol=1e-2, atol=1e-2
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    [
        "nested_views",
        "read_in_disabled",
        "nested",
        "nested_float",
        "type_as_in_disabled",
        "views_then_new_write",
        "write_before_disabled",
        "write_disabled_output",
        "disabled_cache",
        "set_in_disabled",
    ],
)
def test_autocast_model_regions_reclassify_all_keeps_values(case):
    # reclassify_all differs from reclassify only for enabled=False regions, which
    # these cases have.
    test_autocast_model_regions_keeps_values(case, mode="reclassify_all")


@pytest.mark.unit
@pytest.mark.parametrize(
    "op",
    [
        lambda v: v.type_as(v),
        lambda v: torch.einsum("ij->ji", v),
        lambda v: torch.broadcast_tensors(torch.zeros_like(v), v)[1],
        lambda v: torch.nn.functional.dropout(v, training=False),
        # Its inputs differ in dtype, so it does not run again.
        lambda v: torch.broadcast_tensors(torch.zeros_like(v, dtype=torch.float), v)[1],
        # Its kernel is not its decomposition, so it does not run again.
        lambda v: torch.unsafe_split(v, 1, dim=1)[0],
    ],
    ids=[
        "type_as",
        "einsum",
        "broadcast_tensors",
        "dropout",
        "two_dtypes",
        "unsafe_split",
    ],
)
def test_autocast_model_regions_keeps_values_of_a_loaded_program(op):
    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        _RAN_AGAIN,
    )

    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:, :1]
            with torch.no_grad():
                # torch.export.load needs the block to return a value.
                s = op(v).add_(10.0).sum()
            return y.float(), s

    model = Model().cuda().eval()
    x = torch.randn(1, 8, device="cuda")
    # A loaded program gives each traced value memory of its own.
    buffer = io.BytesIO()
    torch.export.save(torch.export.export(model, (x,)), buffer)
    buffer.seek(0)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*", "slice.*"},
    )
    ep = pre_export_lowering(torch.export.load(buffer), settings)
    torch.testing.assert_close(ep.module()(x)[0], model(x)[0])
    # The results of the ops that ran again do not stay in the graph.
    assert not any(
        _RAN_AGAIN in n.meta
        for m in ep.graph_module.modules()
        if isinstance(m, torch.fx.GraphModule)
        for n in m.graph.nodes
    )


@pytest.mark.unit
def test_autocast_model_regions_keeps_values_of_a_region_in_a_loaded_program():
    class Model(nn.Module):
        def forward(self, x):
            h = x * 1.0
            with torch.autocast(x.device.type, dtype=torch.float16):
                # Its inputs differ in dtype, so it does not run again. a is h.
                a, b = torch.broadcast_tensors(h, h.half())
                a.add_(10.0)
                y = (b @ b.T).float()
            return h[:, :2] * 1.0, y

    model = Model().cuda().eval()
    x = torch.randn(4, 4, device="cuda")
    buffer = io.BytesIO()
    torch.export.save(torch.export.export(model, (x,)), buffer)
    buffer.seek(0)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"^mul$", "^mul_1$", "slice.*"},
    )
    ep = pre_export_lowering(torch.export.load(buffer), settings)
    torch.testing.assert_close(ep.module()(x)[0], model(x)[0])


@pytest.mark.unit
@pytest.mark.parametrize(
    "op",
    [
        nn.functional.linear,
        torch.Tensor.type_as,
        lambda h, w: torch.einsum("ij,kj->ik", h, w),
    ],
    ids=["linear", "type_as", "einsum"],
)
def test_autocast_model_regions_inlines_a_region_that_writes_in_place_in_a_loaded_program(
    op,
):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # The inputs of op differ in dtype, so it does not run again.
                y = op(self.fc(x), self.fc.weight)
                y.relu_()
            return y.float()

    model = Model().cuda().eval()
    x = torch.randn(4, 8, device="cuda")
    buffer = io.BytesIO()
    torch.export.save(torch.export.export(model, (x,)), buffer)
    buffer.seek(0)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(torch.export.load(buffer), settings)
    assert not ep.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.wrap_with_autocast
    )
    torch.testing.assert_close(ep.module()(x), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_model_regions_sees_a_foreach_write_in_a_loaded_program():
    class Model(nn.Module):
        def forward(self, x, n):
            k = n.item()
            torch._check(k >= 1)
            torch._check(k <= x.shape[1])
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:k]
            with torch.no_grad():
                # Its shape is data dependent, so dropout does not run again, and
                # _foreach_add_ returns nothing that shows the memory it writes.
                t = torch.nn.functional.dropout(v, training=False)
                torch._foreach_add_([t], 10.0)
                s = t.sum()
            return y.float(), s

    model = Model().cuda().eval()
    x, n = torch.randn(1, 8, device="cuda"), torch.tensor(3, device="cuda")
    buffer = io.BytesIO()
    torch.export.save(torch.export.export(model, (x, n)), buffer)
    buffer.seek(0)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*", "slice.*"},
    )
    ep = pre_export_lowering(torch.export.load(buffer), settings)
    torch.testing.assert_close(ep.module()(x, n)[0], model(x, n)[0])


@pytest.mark.unit
@pytest.mark.parametrize("disabled", [False, True], ids=["no_grad", "enabled_false"])
def test_autocast_model_regions_sees_a_write_through_einsum_in_a_loaded_program(
    disabled,
):
    class Model(nn.Module):
        def forward(self, x, n):
            k = n.item()
            torch._check(k >= 1)
            torch._check(k <= x.shape[1])
            with torch.autocast(x.device.type, dtype=torch.float16):
                y = x.T @ x
                v = y[:k]
            block = (
                torch.autocast(x.device.type, enabled=False)
                if disabled
                else torch.no_grad()
            )
            with block:
                # Its shape is data dependent, so einsum does not run again.
                s = torch.einsum("ij->ji", v).add_(10.0).sum()
            return y.float(), s

    model = Model().cuda().eval()
    x, n = torch.randn(1, 8, device="cuda"), torch.tensor(3, device="cuda")
    buffer = io.BytesIO()
    torch.export.save(torch.export.export(model, (x, n)), buffer)
    buffer.seek(0)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={"matmul.*", "slice.*"},
    )
    ep = pre_export_lowering(torch.export.load(buffer), settings)
    torch.testing.assert_close(ep.module()(x, n)[0], model(x, n)[0])


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_model_regions_keeps_a_region_whose_op_fails_without_autocast(dtype):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("total", torch.zeros(()))

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                # Autocast runs nuclear_norm in float32, which it needs.
                n = torch.nuclear_norm(x)
                self.total.add_(n)
            return n * 2.0 + self.total

    model = Model().cuda().eval()
    x = torch.randn(8, 8, device="cuda").to(dtype)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(torch.export.export(copy.deepcopy(model), (x,)), settings)
    assert ep.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.wrap_with_autocast
    )
    lowered = ep.module()
    for _ in range(2):
        torch.testing.assert_close(lowered(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("ambient", [False, True], ids=["alone", "in_autocast"])
def test_autocast_model_regions_sees_an_einsum_view_of_a_float32_value(ambient):
    class Model(nn.Module):
        def forward(self, x):
            h = x * 1.0
            # In the region, einsum returns a view of a float16 copy of h. Inlined, it
            # returns a view of h itself.
            with torch.autocast(x.device.type, dtype=torch.float16):
                t = torch.einsum("ij->ji", h)
            h.add_(10.0)
            with torch.autocast(x.device.type, dtype=torch.float16):
                return (t * 2.0).float()

    x = torch.randn(4, 4, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        # In float32, no cast that autocast adds hides the write into h.
        autocast_excluded_ops={
            torch.ops.aten.einsum.default,
            torch.ops.aten.add_.Tensor,
            torch.ops.aten.mul.Tensor,
        },
    )
    ep = torch.export.export(Model(), (x,))
    # The autocast of a caller does not change what lowering finds.
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=ambient):
        ep = pre_export_lowering(ep, settings)
    torch.testing.assert_close(ep.module()(x), Model()(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_aliases_an_input_runs_no_op_again(monkeypatch):
    """_aliases_an_input reads only the schema, so asking it about every op of a large
    graph costs nothing extra. Only the inliner runs ops again, see _runs_again."""
    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        _aliases_an_input,
        _returns_an_input,
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x):
            return self.conv(x).type_as(x)

    buffer = io.BytesIO()
    torch.export.save(torch.export.export(Model(), (torch.randn(1, 4, 8, 8),)), buffer)
    buffer.seek(0)
    gm = torch.export.load(buffer).graph_module
    (type_as,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.type_as.default
    )
    ran = []
    call = torch._ops.OpOverload.__call__
    monkeypatch.setattr(
        torch._ops.OpOverload,
        "__call__",
        lambda op, *args, **kwargs: ran.append(op) or call(op, *args, **kwargs),
    )
    assert not any(_aliases_an_input(n) for n in gm.graph.nodes)
    assert not ran
    assert _returns_an_input(type_as)
    assert ran


@pytest.mark.unit
@pytest.mark.parametrize(
    "pattern, dtype",
    [
        ("^matmul$", torch.float32),
        ("^matmul_1$", torch.float32),
        ("^mul$", torch.float16),
    ],
    ids=["name_in_region", "name_after_inlining", "other_name"],
)
def test_autocast_model_regions_excludes_nodes_by_name(pattern, dtype):
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                return x @ x

    x = torch.randn(4, 4, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_node_names={pattern},
    )
    ep = pre_export_lowering(torch.export.export(Model(), (x,)), settings)
    (matmul,) = ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.matmul.default
    )
    # The region's output already has the name matmul, so inlining renames the op.
    assert matmul.name == "matmul_1"
    assert matmul.meta["val"].dtype == dtype


@pytest.mark.unit
@pytest.mark.parametrize(
    "op", [torch.ops.aten.type_as.default, torch.ops.aten.to.other]
)
def test_autocast_model_regions_excludes_a_type_as_by_op(op):
    class Model(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                return (x @ x).type_as(x)

    # 131072 is above the float16 range.
    x = torch.full((2, 2), 256.0, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
        autocast_excluded_ops={torch.ops.aten.matmul.default, op},
    )
    # pre_export_lowering makes the type_as a to.other, which either entry matches.
    ep = pre_export_lowering(torch.export.export(Model(), (x,)), settings)
    torch.testing.assert_close(ep.module()(x), torch.full_like(x, 131072.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "excluded, dtype",
    [({"^rotary$"}, torch.float32), (set(), torch.float16)],
    ids=["excluded", "not_excluded"],
)
def test_autocast_model_regions_excludes_a_disabled_region_by_module(excluded, dtype):
    class Rotary(nn.Module):
        def forward(self, x):
            with torch.autocast(x.device.type, enabled=False):
                return (x.float() @ x.float().T).cos()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)
            self.rotary = Rotary()

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.fc(x)
            return self.rotary(h)

    x = torch.randn(8, 8, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify_all",
        autocast_excluded_nodes=excluded,
    )
    ep = pre_export_lowering(torch.export.export(Model().cuda().eval(), (x,)), settings)
    assert torch.ops.higher_order.wrap_with_autocast not in (
        n.target for n in ep.graph.nodes
    )
    vals = {n.target: n.meta["val"] for n in ep.graph.nodes}
    # The region is the whole forward of rotary, so the path of the module keeps the
    # region's ops in float32, and not the linear before it.
    assert vals[torch.ops.aten.matmul.default].dtype == dtype
    assert vals[torch.ops.aten.cos.default].dtype == dtype
    assert vals[torch.ops.aten.linear.default].dtype == torch.float16


def _kept_region_messages(model, x, caplog, **kwargs):
    settings = CompilationSettings(
        **{
            "enable_autocast": True,
            "autocast_low_precision_type": torch.float16,
            **kwargs,
        }
    )
    with caplog.at_level(
        logging.INFO,
        logger="torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions",
    ):
        pre_export_lowering(torch.export.export(model, (x,)), settings)
    return [
        (r.levelname, r.message)
        for r in caplog.records
        if "torch.autocast regions" in r.message
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode, level, text",
    [
        # The model's own regions are what "keep" asks for.
        (
            "keep",
            "INFO",
            "1 region with enabled=False and 1 region in a dtype other than "
            'torch.float16. Set autocast_model_regions="reclassify_all"',
        ),
        # A model keeps ops in FP32 on purpose with enabled=False.
        (
            "reclassify",
            "INFO",
            '1 region with enabled=False. Set autocast_model_regions="reclassify_all"',
        ),
        ("reclassify_all", None, None),
    ],
)
def test_autocast_logs_regions_it_does_not_choose_in(mode, level, text, caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)
            self.fc3 = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.fc1(x)
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                h = self.fc2(h.float())
            with torch.autocast(x.device.type, enabled=False):
                return self.fc3(h.float())

    messages = _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_model_regions=mode,
    )
    assert len(messages) == (0 if level is None else 1)
    assert level is None or (messages[0][0] == level and text in messages[0][1])


@pytest.mark.unit
@pytest.mark.parametrize(
    "low_precision_type", [torch.float16, torch_tensorrt.dtype.f16]
)
def test_autocast_logs_regions_in_another_dtype(low_precision_type, caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                h = self.fc1(x)
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                return self.fc2(h).float()

    ((level, message),) = _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_low_precision_type=low_precision_type,
    )
    assert level == "INFO"
    assert (
        ": 2 regions in a dtype other than torch.float16. "
        'Set autocast_model_regions="reclassify" ' in message
    )


@pytest.mark.unit
def test_autocast_warns_about_a_region_in_another_dtype_under_reclassify(caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, enabled=False):
                with torch.autocast(x.device.type, dtype=torch.bfloat16):
                    return self.fc(x).float()

    # "reclassify" asks autocast to choose in the nested region, which keeps its
    # dtype in the region with enabled=False.
    ((level, message),) = _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_model_regions="reclassify",
    )
    assert level == "WARNING"
    assert (
        ": 1 region with enabled=False and 1 region in a dtype other than "
        'torch.float16. Set autocast_model_regions="reclassify_all"' in message
    )


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["keep", "reclassify"])
def test_autocast_logs_a_nested_disabled_region(mode, caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                h = self.fc(x)
                with torch.autocast(x.device.type, enabled=False):
                    return torch.softmax(h.float(), dim=-1)

    # Under reclassify, inlining the outer region brings the nested one to the top.
    ((level, message),) = _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_model_regions=mode,
    )
    assert level == "INFO"
    assert ": 1 region with enabled=False." in message


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode, case",
    [
        ("keep", "region_in_low_precision_type"),
        ("keep", "in_no_grad"),
        ("reclassify", "region_in_low_precision_type"),
        ("reclassify", "in_a_region_that_writes_a_buffer"),
        ("reclassify", "in_no_grad"),
    ],
)
def test_autocast_does_not_warn_about_regions_it_would_not_change(mode, case, caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)
            self.register_buffer("total", torch.zeros(2, 16))

        def forward(self, x):
            if case == "region_in_low_precision_type":
                with torch.autocast(x.device.type, dtype=torch.float16):
                    return self.fc(x).float()
            if case == "in_no_grad":
                # Exported with grad mode on, the region keeps its autocast.
                with torch.no_grad():
                    with torch.autocast(x.device.type, enabled=False):
                        return self.fc(x)
            # No value inlines a region that writes into a buffer, so the region
            # nested in it stays there.
            with torch.autocast(x.device.type, dtype=torch.float16):
                self.total.add_(self.fc(x))
                with torch.autocast(x.device.type, enabled=False):
                    return self.fc(self.total).float()

    assert not _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_model_regions=mode,
    )


@pytest.mark.unit
def test_autocast_does_not_warn_without_a_low_precision_type(caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, enabled=False):
                return self.fc(x)

    assert not _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_low_precision_type=None,
    )


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["keep", "reclassify"])
def test_autocast_does_not_analyze_the_regions_to_log_them(mode, monkeypatch, caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            with torch.autocast(x.device.type, enabled=False):
                return self.fc(x)

    def fail(*args, **kwargs):
        raise AssertionError("the regions were analyzed")

    name = "torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions"
    monkeypatch.setattr(sys.modules[name], "_can_inline", fail)
    # Not even at INFO, where it logs the region. Inlining does not analyze a region
    # with enabled=False either.
    ((level, message),) = _kept_region_messages(
        Model().cuda().eval(),
        torch.randn(2, 16, device="cuda"),
        caplog,
        autocast_model_regions=mode,
    )
    assert level == "INFO" and ": 1 region with enabled=False." in message


@pytest.mark.unit
def test_autocast_model_regions_rejects_unknown_values():
    assert CompilationSettings().autocast_model_regions == "keep"
    with pytest.raises(ValueError, match="autocast_model_regions"):
        CompilationSettings(autocast_model_regions="inline")


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("model_casts", ["keep", "reclassify"])
def test_autocast_model_casts(model_casts):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(4, 8, 3, padding=1)
            self.conv2 = nn.Conv2d(8, 8, 3, padding=1)

        def forward(self, x):
            h = self.conv1(x).float()
            g = self.conv2(h).float()
            return (h + g).float()

    model = Model().cuda().eval()
    x = torch.randn(1, 4, 16, 16, device="cuda")
    ep = torch.export.export(model, (x,))
    first, second, last = [
        n.name
        for n in ep.graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)
    ]
    kwargs = dict(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_node_names={f"{second}$"},
        autocast_model_casts=model_casts,
    )
    nodes = {
        n.name: n
        for n in pre_export_lowering(ep, CompilationSettings(**kwargs)).graph.nodes
    }
    expected = torch.float16 if model_casts == "reclassify" else torch.float32
    assert nodes[first].args[1] == expected
    assert nodes[first].meta["val"].dtype == expected
    # An excluded cast, and the cast that makes the output of the model, keep their
    # dtype.
    assert nodes[second].meta["val"].dtype == torch.float32
    assert nodes[last].meta["val"].dtype == torch.float32

    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)), arg_inputs=[x], min_block_size=1, **kwargs
    )
    assert trt_model._run_on_acc_0.settings.autocast_model_casts == model_casts
    out = trt_model(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("user", ["linear", "mixed", "view", "owner"])
def test_autocast_model_casts_keep_a_cast_whose_users_need_fp32(user):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 16, 3, padding=1)
            self.a = nn.Linear(16, 16)
            self.b = nn.Linear(16, 16)

        def forward(self, x):
            h = self.conv(x).float()
            if user == "view":
                # view(dtype) reads the bytes of the FP32 tensor.
                return h.view(torch.int32) + 1
            if user == "owner":
                # A view(dtype) writes into g, so g is made in its traced FP32.
                g = h * 2
                g.view(torch.int32).add_(1)
                return g
            if user == "mixed":
                return self.a(h) + torch.relu(h)
            return self.a(h) + self.b(h)

    model = Model().cuda().eval()
    x = torch.randn(1, 4, 16, 16, device="cuda")
    ep = torch.export.export(model, (x,))
    (cast,) = ep.graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)

    def casts(model_casts):
        settings = CompilationSettings(
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
            autocast_excluded_ops={torch.ops.aten.linear.default},
            autocast_model_casts=model_casts,
        )
        graph = pre_export_lowering(ep, settings).graph
        nodes = graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)
        assert {n.name: n for n in nodes}[cast.name].meta["val"].dtype == torch.float32
        return len(nodes)

    # A float16 h would need a cast back to FP32 for each such user.
    assert casts("reclassify") == casts("keep")


@pytest.mark.unit
@pytest.mark.parametrize("case", ["sum", "argmax", "view_as_complex", "bool", "long"])
def test_autocast_model_casts_keep_a_cast_whose_dtype_matters(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)

        def forward(self, x):
            h = self.conv(x)
            if case == "bool":
                return (h > 0).float().mean()
            if case == "long":
                # A cast to an integer type rounds toward zero.
                return h.long() * 0.5
            y = h.float()
            if case == "sum":
                # Autocast does not cast the input of an op given a dtype.
                return y.sum(dim=(2, 3), dtype=torch.float32)
            if case == "argmax":
                # Autocast does not cast the input of an op that makes only integers.
                return y.argmax(dim=1)
            # A float16 y would make complex32.
            return torch.view_as_complex(y)

    model = Model().cuda().half().eval()
    x = torch.randn(1, 4, 16, 2, device="cuda", dtype=torch.float16)
    ep = torch.export.export(model, (x,))
    (cast,) = [
        n.name
        for n in ep.graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)
    ]
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts="reclassify",
    )
    nodes = {n.name: n for n in pre_export_lowering(ep, settings).graph.nodes}
    expected = torch.int64 if case == "long" else torch.float32
    assert nodes[cast].meta["val"].dtype == expected


@pytest.mark.unit
@pytest.mark.parametrize("user", ["sum", "argmax", "excluded"])
def test_autocast_model_casts_keep_the_writes_through_a_kept_cast(user):
    class Model(nn.Module):
        def forward(self, x):
            h = x * 2.0
            g = h.transpose(0, 1)
            # float() of the float32 h returns h, so the write into y reaches g. A user
            # given a dtype, one that makes integers or one in FP32 keeps the cast.
            y = h.float()
            if user == "sum":
                out = y.sum(dtype=torch.float32)
            elif user == "argmax":
                out = y.argmax()
            else:
                out = torch.softmax(y, -1)
            y.add_(10.0)
            return g * 1.0, out

    x = torch.ones(2, 2)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={
            torch.ops.aten.softmax.int,
            torch.ops.aten._softmax.default,
        },
        autocast_model_casts="reclassify",
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    for out, ref in zip(ep.module()(x), Model()(x)):
        torch.testing.assert_close(out.to(ref.dtype), ref)


@pytest.mark.unit
def test_autocast_model_casts_keep_low_precision_for_a_write_before_the_cast():
    class Model(nn.Module):
        def forward(self, x):
            h = x * 2.0
            # The cast copies this write along with h, so h can stay float16.
            h.div_(4.0)
            return h.float().argmax(-1)

    x = torch.randn(2, 8)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts="reclassify",
    )
    graph = pre_export_lowering(
        torch.export.export(Model().eval(), (x,)), settings
    ).graph
    (mul,) = graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
    assert mul.meta["val"].dtype == torch.float16


@pytest.mark.unit
@pytest.mark.parametrize(
    "case", ["float16_model", "_to_copy", "to_tensor", "type_as", "region", "bfloat16"]
)
def test_autocast_model_casts_removes_a_round_trip(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(16, 16)
            self.b = nn.Linear(16, 16)

        def forward(self, x):
            if case == "float16_model":
                # In a float16 model, x.float() already casts when traced.
                return self.b(torch.relu(self.a(x).float()).half())
            if case == "bfloat16":
                return self.b(self.a(x).float())
            if case == "_to_copy":
                # _to_copy takes dtype as a keyword argument.
                y = torch.ops.aten._to_copy.default(self.a(x), dtype=torch.float32)
                return self.b(y)
            if case == "to_tensor":
                # Export gives y.to(x) the dtype of x.
                return self.b(self.a(x).to(x))
            if case == "type_as":
                # type_as reads only the dtype of its other tensor.
                y = self.a(x).float()
                return self.b(y).type_as(y)
            # Softmax runs in FP32 in a float16 region, so inlining casts its output
            # to FP32 for b.
            with torch.autocast("cuda", dtype=torch.float16):
                y = torch.softmax(self.a(x), -1)
            return self.b(y)

    dtype = torch.float16 if case == "float16_model" else torch.float32
    low = torch.bfloat16 if case == "bfloat16" else torch.float16
    model = Model().cuda().to(dtype).eval()
    x = torch.randn(4, 16, device="cuda", dtype=dtype)

    outputs = []
    for model_casts, round_trips in (("keep", 1), ("reclassify", 0)):
        settings = CompilationSettings(
            enable_autocast=True,
            autocast_low_precision_type=low,
            autocast_model_regions="reclassify",
            autocast_model_casts=model_casts,
        )
        program = pre_export_lowering(torch.export.export(model, (x,)), settings)
        casts = [
            n
            for n in program.graph.nodes
            if getattr(n.target, "overloadpacket", None)
            in (torch.ops.aten.to, torch.ops.aten._to_copy)
        ]
        assert round_trips == sum(
            n.args[0].meta["val"].dtype == low and n.meta["val"].dtype == torch.float32
            for n in casts
        )
        outputs.append(program.module()(x))
        ref = model(x).float()
        torch.testing.assert_close(
            outputs[-1].float(),
            ref,
            rtol=2e-2,
            atol=2e-2 * ref.abs().max().item(),
        )
    # A cast from float16 or bfloat16 to FP32 is exact.
    assert outputs[0].dtype == outputs[1].dtype
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.unit
@pytest.mark.parametrize("case", ["type_as", "to_other", "to"])
def test_autocast_model_casts_keep_the_copy_of_type_as(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)

        def forward(self, x):
            h = self.conv(x)
            y = h.float()
            # These copy when traced. Of y, float16 once reclassified, or a view of it,
            # they would return their input, and the write would reach y.
            if case == "type_as":
                z = y.transpose(2, 3).type_as(h)
            elif case == "to":
                # y.to(h) exports as to.device, which is given a dtype.
                z = y.transpose(2, 3).to(h)
            else:
                z = torch.ops.aten.to.other(y, h)
            z.add_(10.0)
            return y + z

    model = Model().cuda().half().eval()
    x = torch.randn(1, 4, 16, 16, device="cuda", dtype=torch.float16)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts="reclassify",
    )
    torch.testing.assert_close(
        trt_model(x).float(), model(x).float(), rtol=1e-2, atol=5e-2
    )
    # h.float() is reclassified to float16 and still copies, as it did when traced.
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts="reclassify",
    )
    program = pre_export_lowering(torch.export.export(model, (x,)), settings)
    (cast,) = [
        n
        for n in program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.to.dtype
        )
        if n.args[0].name == "conv2d"
    ]
    assert cast.meta["val"].dtype == torch.float16 and cast.kwargs["copy"]


@pytest.mark.unit
def test_autocast_model_casts_rejects_unknown_values():
    assert CompilationSettings().autocast_model_casts == "keep"
    with pytest.raises(ValueError, match="autocast_model_casts"):
        CompilationSettings(autocast_model_casts="drop")


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "dtype, model_casts",
    [
        (torch.float16, "keep"),
        (torch.float16, "reclassify"),
        (torch.float32, "reclassify"),
        pytest.param(
            torch.float32,
            "keep",
            marks=pytest.mark.xfail(
                raises=AssertionError,
                strict=True,
                reason="h.float() returns h when traced, but copies once autocast makes h "
                "float16, so the write into it no longer reaches g. Also wrong before this "
                "change.",
            ),
        ),
    ],
)
def test_autocast_keeps_the_copy_an_in_place_op_writes(dtype, model_casts):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(4, 8, 3, padding=1)
            self.conv2 = nn.Conv2d(8, 8, 3, padding=1)

        def forward(self, x):
            h = self.conv1(x)
            g = h.transpose(2, 3)
            # h.float() of a float16 h is a copy, so the write must not reach g, a view
            # of h. Of a float32 h it is h, so in eager the write reaches g. Autocast
            # gets that right only when it reclassifies the cast.
            y = h.float()
            y.add_(10.0)
            # y.half() is a copy, so this write must not reach y.
            z = y.half()
            z.mul_(2.0)
            return self.conv2(g).float() + y + z

    model = Model().cuda().to(dtype).eval()
    x = torch.randn(1, 4, 16, 16, device="cuda", dtype=dtype)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts=model_casts,
    )
    torch.testing.assert_close(
        trt_model(x).float(), model(x).float(), rtol=1e-2, atol=5e-2
    )
    # Each cast that copied when traced keeps copy=True.
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_casts=model_casts,
    )
    graph = pre_export_lowering(torch.export.export(model, (x,)), settings).graph
    casts = graph.find_nodes(op="call_function", target=torch.ops.aten.to.dtype)
    copied = ["conv2d", "add_", "conv2d_1"] if dtype == torch.float16 else ["add_"]
    assert [n.args[0].name for n in casts if n.kwargs.get("copy")] == copied


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("case", ["dropout", "atleast_1d", "region"])
def test_autocast_keeps_the_copy_of_a_cast_an_op_passes_on(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 16)
            self.drop = nn.Dropout(0.5)

        def forward(self, x):
            h = self.lin(x)
            # h.half() is a copy, so the write must not reach h. These ops return their
            # input, though their schemas do not say so.
            z = h.half()
            if case == "dropout":
                z = self.drop(z)
            elif case == "atleast_1d":
                z = torch.atleast_1d(z)
            else:
                with torch.autocast("cuda", enabled=False):
                    z = z[:, :8]
            z.mul_(2.0)
            return h + z.sum(-1, keepdim=True).float()

    model = Model().cuda().eval()
    x = torch.randn(4, 16, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    with torch.no_grad():
        ep = pre_export_lowering(torch.export.export(model, (x,)), settings)
        torch.testing.assert_close(
            ep.module()(x).float(), model(x), rtol=1e-2, atol=5e-2
        )


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "case",
    [
        "written",
        "input_written",
        "alias",
        "no_grad",
        "view_dtype",
    ],
)
def test_autocast_keeps_the_copy_of_type_as(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)

        def forward(self, x):
            h = self.conv(x)
            if case == "no_grad":
                y = x.half()
                with torch.no_grad():
                    z = h.type_as(y)
                    z.add_(10.0)
                return h + z
            if case == "alias":
                # type_as returns h when traced, so the write must reach g, a view of h.
                g = h.transpose(2, 3)
                z = h.type_as(x)
                z.add_(10.0)
                return h.float() + g.transpose(2, 3)
            if case == "view_dtype":
                # z must stay float32, the dtype view(torch.int32) reads. Adding 1 << 23
                # to the bits of a float32 adds 1 to its exponent, so it doubles z.
                z = x[:, :1].half().type_as(h)
                z.view(torch.int32).add_(1 << 23)
                return h + z
            # type_as copies when traced. Of the float16 h that autocast makes, it would
            # return h, and the write would reach z through h or h through z.
            z = h.type_as(x.half())
            (h if case == "input_written" else z).add_(10.0)
            return h + z

    dtype = torch.float16 if case == "alias" else torch.float32
    model = Model().cuda().to(dtype).eval()
    x = torch.randn(1, 4, 16, 16, device="cuda", dtype=dtype)
    with torch.no_grad():
        ref = model(x).float()
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    with torch.no_grad():
        torch.testing.assert_close(trt_model(x).float(), ref, rtol=1e-2, atol=5e-2)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("op", ["chunk", "split", "unbind"])
def test_autocast_keeps_the_copy_a_write_into_a_piece_needs(op):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x):
            a = self.lin(x)
            # a.half() is a copy, so a write into a piece of it must not reach a.
            if op == "chunk":
                pieces = a.half().chunk(2, -1)
            elif op == "split":
                pieces = a.half().split(8, -1)
            else:
                pieces = a.half().unbind(-1)
            pieces[0].mul_(2.0)
            join = torch.stack if op == "unbind" else torch.cat
            return a.float() + join(pieces, -1).float()

    model = Model().cuda().eval()
    x = torch.randn(4, 16, device="cuda")
    # Autograd refuses in-place writes into the pieces of chunk.
    with torch.no_grad():
        trt_model = torch_tensorrt.dynamo.compile(
            torch.export.export(model, (x,)),
            arg_inputs=[x],
            min_block_size=1,
            enable_autocast=True,
            autocast_low_precision_type=torch.float16,
        )
        torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=5e-2)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "given",
    [
        lambda y: y.cumsum(2, dtype=torch.float32) / 16,
        lambda y: y + torch.arange(y.shape[2], device=y.device).to(torch.float32) / 16,
        lambda y: nn.functional.normalize(y.float(), dim=1),
    ],
    ids=["cumsum_dtype", "to_dtype", "float"],
)
def test_autocast_keeps_the_dtype_an_op_is_given(given):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(4, 4, 3, padding=1)
            self.conv2 = nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x):
            return self.conv2(given(self.conv1(x)))

    model = Model().cuda().eval()
    x = torch.randn(2, 4, 16, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_keeps_the_input_dtype_of_a_dtype_view():
    class Model(nn.Module):
        def forward(self, x):
            return (x + 0).view(torch.int32)

    model = Model().cuda().eval()
    # Values that float16 holds exactly, so the float32 bits match eager.
    x = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    torch.testing.assert_close(trt_model(x), model(x))
    # x + 0 still runs in float16, so the view reads the bits of the rounded value.
    y = torch.randn(2, 4, device="cuda")
    torch.testing.assert_close(trt_model(y), y.half().float().view(torch.int32))


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_keeps_tiny_constants_nonzero():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(16, 8, 3, padding=1)

        def forward(self, x):
            # F.normalize divides by max(norm, 1e-12), and 1e-12 rounds to 0 in float16.
            return self.conv(nn.functional.normalize(x, dim=1))

    model = Model().cuda().eval()
    x = torch.randn(1, 16, 16, 16, device="cuda")
    x[..., :4] = 0
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "scale",
    [lambda y: y * 1e-12, lambda y: y / 1e12],
    ids=["mul", "div"],
)
def test_autocast_leaves_tiny_factors_alone(scale):
    class Model(nn.Module):
        def forward(self, x):
            return scale(x + 1.0)

    model = Model().cuda().eval()
    # Below the default output threshold of 512, so the scaling runs in float16.
    x = torch.rand(4, 16, device="cuda") * 400 + 100
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_calibration_dataloader=torch.utils.data.DataLoader(
            [(x,)], batch_size=None
        ),
    )
    # In float16 the result is 0, as in eager; it must not become x * 6e-8.
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=0, atol=1e-6)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "case",
    [
        "batch_norm",
        "weight_view",
        "weight_chunk",
        "lifted_constant",
        "scalar",
        "weight_float_view",
        "masked_fill_scalar",
        "frozen_batch_norm",
        "full",
        "weight_cat",
    ],
)
def test_autocast_keeps_ops_whose_constants_become_inf(case):
    class BatchNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(8, 16, 3, padding=1)
            self.bn = nn.BatchNorm2d(16)
            self.conv2 = nn.Conv2d(16, 8, 3, padding=1)
            with torch.no_grad():
                # float16 rounds 1e6 to inf, which would make the BatchNorm scale 0.
                self.bn.running_var.fill_(1e6)
                self.bn.weight.fill_(1000.0)

        def forward(self, x):
            return self.conv2(self.bn(self.conv1(x)))

    class WeightView(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((16, 16), 1e5))

        def forward(self, x):
            return x @ self.weight.t()

    class WeightChunk(WeightView):
        def forward(self, x):
            return x @ self.weight.chunk(2)[0].t()

    class LiftedConstant(nn.Module):
        def forward(self, x):
            return x / torch.tensor(1e6, device=x.device)

    class Scalar(nn.Module):
        def forward(self, x):
            return x / 1e6

    class WeightFloatView(WeightView):
        def forward(self, x):
            # float() is never cast, so its view must not be cast either.
            return x @ self.weight.float().t()

    class MaskedFillScalar(nn.Module):
        def forward(self, x):
            return x.masked_fill(x > 0, -1e9).softmax(-1)

    class FrozenBatchNorm(BatchNorm):
        # As torchvision's FrozenBatchNorm2d, which computes the scale in the graph.
        def forward(self, x):
            bn = self.bn
            scale = bn.weight * (bn.running_var + bn.eps).rsqrt()
            bias = bn.bias - bn.running_mean * scale
            x = self.conv1(x) * scale.reshape(1, -1, 1, 1) + bias.reshape(1, -1, 1, 1)
            return self.conv2(x)

    class Full(nn.Module):
        def forward(self, x):
            return x / torch.full((), 1e6, device=x.device)

    class WeightCat(WeightView):
        def forward(self, x):
            return x @ torch.cat([self.weight, self.weight]).t()

    model, x = {
        "batch_norm": (BatchNorm(), torch.randn(1, 8, 32, 32)),
        "weight_view": (WeightView(), torch.randn(4, 16) * 1e-4),
        "weight_chunk": (WeightChunk(), torch.randn(4, 16) * 1e-4),
        "lifted_constant": (LiftedConstant(), torch.randn(4, 16) * 1e6),
        "scalar": (Scalar(), torch.randn(4, 16) * 1e6),
        "weight_float_view": (WeightFloatView(), torch.randn(4, 16) * 1e-4),
        # Every row keeps a value: the float16 softmax of a fully masked row is NaN.
        "masked_fill_scalar": (
            MaskedFillScalar(),
            torch.linspace(-1, 1, 16).repeat(4, 1),
        ),
        "frozen_batch_norm": (FrozenBatchNorm(), torch.randn(1, 8, 32, 32)),
        "full": (Full(), torch.randn(4, 16) * 1e3),
        "weight_cat": (WeightCat(), torch.randn(4, 16) * 1e-4),
    }[case]
    model, x = model.cuda().eval(), x.cuda()
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    ref = model(x)
    torch.testing.assert_close(
        trt_model(x).float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item()
    )


def _autocast_dtype_of_mul(model, x, low_precision_type):
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=low_precision_type
    )
    ep = pre_export_lowering(torch.export.export(model, (x,)), settings)
    (mul,) = ep.graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
    return mul.meta["val"].dtype


def _autocast_dtypes(ep, low_precision_type=torch.float16):
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=low_precision_type
    )
    ep = pre_export_lowering(ep, settings)
    return settings, {
        n.name: n.meta["val"].dtype
        for n in ep.graph.nodes
        if isinstance(n.meta.get("val"), torch.Tensor)
    }


@pytest.mark.unit
def test_autocast_constant_range_skips_integer_ops():
    class Model(nn.Module):
        def forward(self, ids, x):
            return x * (ids == 128000), ids % 100000 + 70000

    ids = torch.randint(0, 10, (4, 8))
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    pre_export_lowering(
        torch.export.export(Model().eval(), (ids, torch.randn(4, 8))), settings
    )
    assert settings._autocast_constant_range_nodes == frozenset()


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    ["buffer", "input", "buffer_written_twice", "half_list_writer"],
)
def test_autocast_constant_range_keeps_in_place_ops_on_placeholders(target):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("total", torch.ones(8))
            self.register_buffer("step", torch.full((8,), 1e6))
            self.register_buffer("half_total", torch.ones(8, dtype=torch.float16))

        def forward(self, x, y):
            # The rule cannot keep a buffer or a graph input, which are not ops, so
            # every in-place op on it runs in float32 for the 1e6 that add_ reads.
            total = {
                "buffer": self.total,
                "input": y,
                "buffer_written_twice": self.total,
                "half_list_writer": self.half_total,
            }[target]
            if target == "buffer_written_twice":
                total.mul_(2.0)
            if target == "half_list_writer":
                torch._foreach_add_([total], [self.step])
            else:
                total.add_(self.step)
            return x + (total - self.step)

    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    ep = pre_export_lowering(
        torch.export.export(Model().eval(), (torch.zeros(8), torch.ones(8))), settings
    )
    writes = [
        n
        for n in ep.graph.nodes
        if n.op == "call_function" and n.target._schema.is_mutable
    ]
    assert len(writes) == (2 if target == "buffer_written_twice" else 1)
    # A list writer writes each tensor in its own type, so the rule does not keep it.
    keeps = target != "half_list_writer"
    for n in writes:
        assert (n.name in settings._autocast_constant_range_nodes) == keeps
    if keeps:
        assert all(n.meta["val"].dtype == torch.float32 for n in writes)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    [
        "result_fits_through_a_view",
        "result_overflows",
        "result_fits_through_a_no_op_cast",
        "result_fits_through_a_no_op_cast_of_a_view",
        "result_fits_through_a_list_writer",
        "result_fits_through_a_no_grad_block",
    ],
)
def test_autocast_constant_range_rounds_writes_into_a_float16_buffer(case):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            start = 1.0 if case == "result_overflows" else 1e-3
            self.register_buffer("total", torch.full((8,), start, dtype=torch.float16))
            self.register_buffer("scale", torch.full((8,), 1e6))
            self.register_buffer("index", torch.tensor([0, 1]))

        def forward(self, x):
            # mul_ reads 1e6, so it runs in float32, and so does index_put_, which
            # needs one type for all its tensors. Their results are rounded into the
            # float16 buffer as in eager: 1e-3 * 1e6 fits and 1 * 1e6 becomes inf. A
            # view taken before them, also one that t_ transposes, sees the writes.
            # After a single write and no view, the functional program reads the
            # value written, not the buffer.
            if case == "result_overflows":
                self.total.mul_(self.scale)
                return x + self.total / self.scale
            if case == "result_fits_through_a_no_op_cast":
                # half() returns total, whose type autocast never changes, so mul_
                # writes into total.
                self.total.half().mul_(self.scale)
                return x + self.total / self.scale
            if case == "result_fits_through_a_no_op_cast_of_a_view":
                self.total.view(2, 4).t().half().mul_(self.scale.view(2, 4).t())
                return x + self.total / self.scale
            if case == "result_fits_through_a_list_writer":
                # Eager multiplies by the float32 scale in float32, as mul_ does.
                torch._foreach_mul_([self.total], [self.scale])
                return x + self.total / self.scale
            if case == "result_fits_through_a_no_grad_block":
                # The block takes h, which reads 1e6, so it runs in float32. It returns
                # total, so the add_ after it writes into total too.
                h = (x + 0.25e6) / self.scale
                with torch.no_grad():
                    y = self.total.add_(h)
                y.add_(1.0)
                return x + self.total
            view = self.total.view(2, 4).t_()
            self.total.mul_(self.scale)
            self.total.index_put_((self.index,), x[:2].half())
            return x + view.flatten() / self.scale

    x = torch.zeros(8)
    eager = Model().eval()
    expected = eager(x)
    # compile runs the functional program.
    for functional in (False, True):
        settings = CompilationSettings(
            enable_autocast=True, autocast_low_precision_type=torch.float16
        )
        ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
        lowered = (ep.run_decompositions({}) if functional else ep).module()
        torch.testing.assert_close(lowered(x).float(), expected)
        torch.testing.assert_close(lowered.total, eager.total)


@pytest.mark.unit
@pytest.mark.parametrize("block", ["float16", "float32"])
def test_autocast_writes_back_what_a_no_grad_block_wrote(block):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            dtype = torch.float32 if block == "float16" else torch.float16
            self.register_buffer("total", torch.full((4,), 0.5, dtype=dtype))
            self.register_buffer("scale", torch.full((4,), 1e6))

        def forward(self, x):
            # The block runs in float16, or in float32 when it reads h, which reads
            # 1e6. c holds total from before the block, so it must not be written
            # back over what the block wrote.
            c = self.total.to(torch.float16 if block == "float16" else torch.float32)
            h = x if block == "float16" else (x + 0.25e6) / self.scale
            with torch.no_grad():
                self.total.add_(h)
                y = c * 2.0
            return y + self.total

    x = torch.full((4,), 0.25)
    eager = Model().eval()
    expected = eager(x)
    for functional in (False, True):
        settings = CompilationSettings(
            enable_autocast=True, autocast_low_precision_type=torch.float16
        )
        ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
        lowered = (ep.run_decompositions({}) if functional else ep).module()
        torch.testing.assert_close(lowered(x).float(), expected.float())
        torch.testing.assert_close(lowered.total, eager.total)


@pytest.mark.unit
def test_autocast_constant_range_skips_sparse_weights():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            table = torch.sparse_coo_tensor([[0], [1]], [1e6], (2, 2))
            self.register_buffer("table", table)

        def forward(self, x):
            return torch.sparse.mm(self.table, x)

    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    pre_export_lowering(
        torch.export.export(Model().eval(), (torch.randn(2, 8),)), settings
    )
    assert settings._autocast_constant_range_nodes == frozenset()


@pytest.mark.unit
def test_autocast_constant_range_skips_unused_weights():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.unused = nn.Parameter(torch.full((16,), 1e6))

        def forward(self, x):
            return self.linear(x)

    ep = torch.export.export(Model().eval(), (torch.randn(4, 8),))
    record_weight_magnitudes(ep)
    (unused,) = [n for n in ep.graph.find_nodes(op="placeholder") if not n.users]
    assert WEIGHT_MAGNITUDE not in unused.meta


@pytest.mark.unit
def test_autocast_keeps_the_copy_that_a_cast_made():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bound", torch.tensor(1e6))

        def forward(self, x):
            # The minimum reads 1e6 and runs in float32, so float() of it would return
            # it, and fill_ would clear it.
            h = torch.minimum(x, self.bound)
            y = h.float()
            y.fill_(0.0)
            return h, y

    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={torch.ops.aten.fill_.Scalar},
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    h, y = ep.module()(x)
    torch.testing.assert_close(h.float(), x.float())
    torch.testing.assert_close(y, torch.zeros(3))


@pytest.mark.unit
@pytest.mark.parametrize("write", ["in_place", "through_chunks", "functional"])
def test_autocast_constant_range_skips_a_buffer_the_program_writes(write):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.full((8,), 1e6))

        def forward(self, x):
            parts = self.scale.chunk(2) if write == "through_chunks" else [self.scale]
            for part in parts:
                part.fill_(2.0)
            return x * self.scale

    ep = torch.export.export(Model().eval(), (torch.randn(4, 8),))
    if write == "functional":
        # The functional program lists the write in its signature, not in the graph.
        ep = ep.run_decompositions({})
    settings, _ = _autocast_dtypes(ep)
    assert settings._autocast_constant_range_nodes == frozenset()


@pytest.mark.unit
def test_autocast_constant_range_follows_computed_constants():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((8,), 1000.0))
            self.register_buffer("running_var", torch.full((8,), 1e6))

        def forward(self, x):
            scale = self.weight * (self.running_var + 1e-5).rsqrt()
            return x * scale / torch.full((), 1e6)

    settings, dtypes = _autocast_dtypes(
        torch.export.export(Model().eval(), (torch.randn(4, 8),))
    )
    # The rsqrt reads the 1e6 that the add computes. The scale it gives fits, so the
    # op that applies it runs in float16.
    assert dtypes["rsqrt"] == torch.float32
    assert dtypes["mul_1"] == torch.float16
    # Autocast does not cast the factory op, so the div that reads it stays in float32.
    assert dtypes["div"] == torch.float32
    assert "full" not in settings._autocast_constant_range_nodes


@pytest.mark.unit
def test_autocast_constant_range_computes_constants_without_the_callers_autocast():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((4, 4), 1e6))

        def forward(self, x):
            return x / (self.weight @ self.weight)

    x = torch.randn(4, 4, device="cuda")
    ep = torch.export.export(Model().cuda().eval(), (x,))
    # In float16 the matmul of the weights gives only inf, which is not measured.
    with torch.autocast("cuda", dtype=torch.float16):
        _, dtypes = _autocast_dtypes(ep)
    assert dtypes["div"] == torch.float32


@pytest.mark.unit
def test_autocast_constant_range_follows_computed_constants_in_regions():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((8,), 1000.0))
            self.register_buffer("running_var", torch.full((8,), 1e6))

        def forward(self, x):
            with torch.autocast(x.device.type, dtype=torch.float16):
                scale = self.weight * (self.running_var + 1e-5).rsqrt()
            return x * scale

    x = torch.randn(4, 8, device="cuda")
    settings = CompilationSettings(
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_model_regions="reclassify",
    )
    ep = pre_export_lowering(torch.export.export(Model().cuda().eval(), (x,)), settings)
    (rsqrt,) = ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.rsqrt.default
    )
    assert rsqrt.meta["val"].dtype == torch.float32


@pytest.mark.unit
def test_autocast_constant_range_skips_empty_computed_constants(caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((4, 8), 1e6))

        def forward(self, x):
            # An empty slice of a large weight has no values to measure.
            return torch.cat([x, self.weight[:0]])

    with caplog.at_level(logging.WARNING):
        _autocast_dtypes(torch.export.export(Model().eval(), (torch.randn(2, 8),)))
    assert "Cannot compute" not in caplog.text


@pytest.mark.unit
def test_autocast_constant_range_warns_when_it_cannot_compute_a_constant(caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((8,), 1e6))

        def forward(self, x):
            return x * (self.weight + torch.ones(8))

    ep = torch.export.export(Model().eval(), (torch.randn(4, 8),))
    # The add then reads a weight and a factory op on different devices.
    ep.state_dict["weight"] = ep.state_dict["weight"].cuda()
    with caplog.at_level(logging.WARNING):
        _autocast_dtypes(ep)
    assert "Cannot compute add" in caplog.text


@pytest.mark.unit
def test_autocast_constant_range_does_not_measure_uninitialized_values():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((8,), 1e6))

        def forward(self, x):
            return x * torch.empty_like(self.weight)

    ep = torch.export.export(Model().eval(), (torch.randn(4, 8),))
    record_weight_magnitudes(ep)
    (empty,) = ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.empty_like.default
    )
    assert WEIGHT_MAGNITUDE not in empty.meta


@pytest.mark.unit
def test_autocast_constant_range_allows_data_dependent_shapes():
    class Model(nn.Module):
        def forward(self, x):
            return x[x > 0] * 2.0

    _, dtypes = _autocast_dtypes(
        torch.export.export(Model().eval(), (torch.randn(4, 8),))
    )
    assert dtypes["mul"] == torch.float16


@pytest.mark.unit
def test_autocast_constant_range_measures_the_part_of_a_weight_an_op_reads():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            table = torch.ones(16, 8)
            table[-1] = 1e6
            self.register_buffer("table", table)

        def forward(self, x):
            return x * self.table[:4]

    assert (
        _autocast_dtype_of_mul(Model().eval(), torch.randn(4, 8), torch.float16)
        == torch.float16
    )


@pytest.mark.unit
@pytest.mark.parametrize("fill", ["full_like", "new_full", "full"])
def test_autocast_constant_range_follows_fills_of_dynamic_shapes(fill):
    class Model(nn.Module):
        def forward(self, x):
            if fill == "full_like":
                return x / torch.full_like(x, 1e6)
            if fill == "new_full":
                return x / x.new_full((x.shape[0], 1), 1e6)
            return x / torch.full((x.shape[0], 1), 1e6)

    ep = torch.export.export(
        Model().eval(),
        (torch.randn(4, 8),),
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )
    _, dtypes = _autocast_dtypes(ep)
    assert dtypes["div"] == torch.float32


@pytest.mark.unit
@pytest.mark.parametrize(
    "value, dtype", [(65519.0, torch.bfloat16), (65519.9999, torch.float32)]
)
def test_autocast_constant_range_rounds_a_fill_to_its_type(value, dtype):
    class Model(nn.Module):
        def forward(self, x):
            # The fill holds 65536 or 65520, which is inf in float16.
            return x / torch.full((8,), value, dtype=dtype)

    _, dtypes = _autocast_dtypes(
        torch.export.export(Model().eval(), (torch.ones(4, 8),))
    )
    assert dtypes["div"] == torch.float32


@pytest.mark.unit
def test_autocast_does_not_pickle_the_refit_flag():
    class Model(nn.Module):
        def forward(self, x):
            return torch.cond(x.sum() > 0, lambda t: t + 1, lambda t: t - 1, (x,))

    # A refit lowering that raises leaves the flag on the settings.
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    with pytest.raises(RuntimeError, match="does not support models with torch.cond"):
        pre_export_lowering(
            torch.export.export(Model(), (torch.randn(4),)), settings, refit=True
        )
    assert "_autocast_refit" not in vars(pickle.loads(pickle.dumps(settings)))


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_refit_keeps_the_precisions_the_constants_chose(monkeypatch):
    class Model(nn.Module):
        def __init__(self, running_var):
            super().__init__()
            self.conv1 = nn.Conv2d(8, 16, 3, padding=1)
            self.bn = nn.BatchNorm2d(16)
            self.conv2 = nn.Conv2d(16, 8, 3, padding=1)
            with torch.no_grad():
                self.bn.running_var.fill_(running_var)

        def forward(self, x):
            return self.conv2(self.bn(self.conv1(x)))

    x = torch.randn(1, 8, 16, 16, device="cuda")
    model = Model(1e6).cuda().eval()
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        immutable_weights=False,
    )
    # Refit cannot change the engine's precisions: the BatchNorm stays in float32
    # although the new running variance fits in float16.
    new_model = Model(1.0).cuda().eval()
    new_model.load_state_dict(model.state_dict() | {"bn.running_var": torch.ones(16)})
    dtypes = []

    def lower(ep, settings, refit=False):
        assert refit
        ep = pre_export_lowering(ep, settings, refit)
        dtypes.extend(
            n.meta["val"].dtype
            for n in ep.graph.find_nodes(
                op="call_function", target=torch.ops.aten.batch_norm.default
            )
        )
        return ep

    monkeypatch.setattr("torch_tensorrt.dynamo._refit.pre_export_lowering", lower)
    refitted = torch_tensorrt.dynamo.refit_module_weights(
        trt_model, torch.export.export(new_model, (x,)), arg_inputs=[x]
    )
    assert dtypes == [torch.float32]
    ref = new_model(x)
    torch.testing.assert_close(
        refitted(x).float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item()
    )


@pytest.mark.unit
def test_autocast_refit_reuses_and_checks_the_constant_range_nodes():
    class Model(nn.Module):
        def __init__(self, running_var):
            super().__init__()
            self.bn = nn.BatchNorm1d(8)
            with torch.no_grad():
                self.bn.running_var.fill_(running_var)

        def forward(self, x):
            return self.bn(x)

    x = torch.randn(4, 8)

    def batch_norm_dtype(running_var, settings, refit=False):
        ep = pre_export_lowering(
            torch.export.export(Model(running_var).eval(), (x,)), settings, refit
        )
        (bn,) = ep.graph.find_nodes(
            op="call_function", target=torch.ops.aten.batch_norm.default
        )
        return bn.name, bn.meta["val"].dtype

    def settings():
        return CompilationSettings(
            enable_autocast=True, autocast_low_precision_type=torch.float16
        )

    compiled = settings()
    name, dtype = batch_norm_dtype(1e6, compiled)
    assert dtype == torch.float32
    assert compiled._autocast_constant_range_nodes == {name}
    # Refit keeps the BatchNorm in float32, although the new running variance fits,
    # and accepts a larger one, which it reads in float32.
    assert batch_norm_dtype(1.0, compiled, refit=True) == (name, torch.float32)
    assert batch_norm_dtype(2e6, compiled, refit=True) == (name, torch.float32)
    # A compile measures again, also with settings that a compile filled in.
    assert batch_norm_dtype(1.0, compiled) == (name, torch.float16)
    assert compiled._autocast_constant_range_nodes == frozenset()

    # Refit cannot move the BatchNorm out of float16, where the new running variance
    # becomes inf, also for an engine that was saved and loaded.
    compiled = pickle.loads(pickle.dumps(compiled))
    with pytest.raises(RuntimeError, match=f"{name}.*Compile the model again"):
        batch_norm_dtype(1e6, compiled, refit=True)

    compiled = settings()
    compiled._autocast_constant_range_nodes = frozenset({"not_a_node"})
    with pytest.raises(RuntimeError, match="not_a_node"):
        batch_norm_dtype(1e6, compiled, refit=True)

    # An engine saved before autocast kept nodes for their constants kept none, so
    # its refit raises the same way, works for weights that fit, and records nothing.
    old = settings()
    del old.__dict__["_autocast_constant_range_nodes"]
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded._autocast_constant_range_nodes is None
    with pytest.raises(RuntimeError, match=f"{name}.*Compile the model again"):
        batch_norm_dtype(1e6, loaded, refit=True)
    assert batch_norm_dtype(1.0, loaded, refit=True) == (name, torch.float16)
    assert loaded._autocast_constant_range_nodes is None


@pytest.mark.unit
@pytest.mark.parametrize("op", ["bucketize", "cumsum"])
def test_autocast_refit_skips_ops_that_autocast_does_not_cast(op):
    class Model(nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("values", torch.tensor([0.0, value]))

        def forward(self, x):
            # bucketize makes integers, and cumsum is given a dtype, so autocast never
            # casts the values they read.
            if op == "bucketize":
                return torch.bucketize(x, self.values)
            return x * 2, torch.cumsum(self.values, 0, dtype=torch.float32)

    x = torch.randn(4, 8)
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    pre_export_lowering(torch.export.export(Model(1.0).eval(), (x,)), settings)
    ep = pre_export_lowering(
        torch.export.export(Model(1e6).eval(), (x,)), settings, refit=True
    )
    target, dtype = {
        "bucketize": (torch.ops.aten.bucketize.Tensor, torch.int64),
        "cumsum": (torch.ops.aten.cumsum.default, torch.float32),
    }[op]
    (node,) = ep.graph.find_nodes(op="call_function", target=target)
    assert node.meta["val"].dtype == dtype


@pytest.mark.unit
@pytest.mark.parametrize("reader", ["mul", "add_"])
def test_autocast_refit_checks_the_dtype_an_op_runs_in(reader):
    class Model(nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.register_buffer("scale", torch.full((8,), scale))

        def forward(self, x):
            h = x * (self.scale if reader == "mul" else 2.0)
            # The write through a view(dtype) makes the mul, and the in-place ops on
            # it, run in float32.
            h.view(torch.int32).bitwise_or_(1)
            if reader == "add_":
                h.add_(self.scale)
            return h

    x = torch.randn(4, 8)
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    pre_export_lowering(torch.export.export(Model(1.0).eval(), (x,)), settings)
    # So refit to a scale that is inf in float16 is no error.
    ep = pre_export_lowering(
        torch.export.export(Model(1e6).eval(), (x,)), settings, refit=True
    )
    target = getattr(torch.ops.aten, reader).Tensor
    (node,) = ep.graph.find_nodes(op="call_function", target=target)
    assert node.meta["val"].dtype == torch.float32


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_refit_rejects_constants_that_become_inf():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3)
            self.bn = nn.BatchNorm2d(8)

        def forward(self, x):
            return self.bn(self.conv(x))

    x = torch.randn(2, 3, 16, 16, device="cuda")
    model = Model().cuda().eval()
    settings = dict(
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        immutable_weights=False,
    )
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)), arg_inputs=[x], **settings
    )
    new_model = copy.deepcopy(model)
    with torch.no_grad():
        new_model.bn.running_var.fill_(1e6)
    # The engine runs the BatchNorm in float16, where the new running variance is inf.
    with pytest.raises(RuntimeError, match="batch_norm.*Compile the model again"):
        torch_tensorrt.dynamo.refit_module_weights(
            trt_model, torch.export.export(new_model, (x,)), arg_inputs=[x]
        )
    # MutableTorchTensorRTModule then compiles the model again.
    mutable = torch_tensorrt.MutableTorchTensorRTModule(model, **settings)
    mutable(x)
    mutable.load_state_dict(new_model.state_dict())
    ref = new_model(x)
    torch.testing.assert_close(
        mutable(x).float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item()
    )


@pytest.mark.unit
def test_autocast_refit_checks_the_other_values_of_a_mask():
    class Model(nn.Module):
        def __init__(self, value):
            super().__init__()
            table = torch.tensor([torch.finfo(torch.float32).min, value])
            self.table = nn.Parameter(table, requires_grad=False)

        def forward(self, x):
            return torch.where(x > 0, self.table, x) * 2.0

    x = torch.tensor([-1.0, 1.0], device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(Model(1.0).cuda().eval(), (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        immutable_weights=False,
    )
    # The where runs in float16, where the new 1e6 is inf, although the other value of
    # the table is a mask value.
    with pytest.raises(RuntimeError, match="where.*Compile the model again"):
        torch_tensorrt.dynamo.refit_module_weights(
            trt_model,
            torch.export.export(Model(1e6).cuda().eval(), (x,)),
            arg_inputs=[x],
        )


@pytest.mark.unit
def test_autocast_refit_counts_a_mask_value_an_excluded_op_reads():
    class Model(nn.Module):
        def __init__(self, value):
            super().__init__()
            mask = torch.full((4, 4), value)
            self.mask = nn.Parameter(mask, requires_grad=False)

        def forward(self, x):
            return torch.where(x > 0, x, self.mask).softmax(-1)

    x = torch.randn(4, 4, device="cuda")
    kwargs = dict(
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops={torch.ops.aten.softmax.int},
        immutable_weights=False,
    )
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(Model(-1e4).cuda().eval(), (x,)), arg_inputs=[x], **kwargs
    )
    # The excluded softmax runs in float32, where the new mask value stays finite, but
    # the engine runs the where in float16.
    with pytest.raises(RuntimeError, match="where.*Compile the model again"):
        torch_tensorrt.dynamo.refit_module_weights(
            trt_model,
            torch.export.export(
                Model(torch.finfo(torch.float32).min).cuda().eval(), (x,)
            ),
            arg_inputs=[x],
        )


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("scale", [3.0, 1e6])
def test_autocast_refit_of_an_engine_saved_by_an_earlier_version(scale):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.scale = nn.Parameter(torch.full((8,), 2.0))

        def forward(self, x):
            return self.lin(x) / self.scale

    x = torch.randn(4, 8, device="cuda") * 100
    model = Model().cuda().eval()
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        immutable_weights=False,
    )
    # The settings of an engine saved by an earlier version do not record the ops kept
    # for their constants. That engine kept none.
    for module in trt_model.modules():
        if isinstance(module, TorchTensorRTModule):
            del module.settings.__dict__["_autocast_constant_range_nodes"]
            module.settings = pickle.loads(pickle.dumps(module.settings))
    new_model = copy.deepcopy(model)
    with torch.no_grad():
        new_model.scale.fill_(scale)
    new_program = torch.export.export(new_model, (x,))
    if scale > torch.finfo(torch.float16).max:
        # The engine runs the div in float16, where the new scale is inf.
        with pytest.raises(RuntimeError, match="div.*Compile the model again"):
            torch_tensorrt.dynamo.refit_module_weights(
                trt_model, new_program, arg_inputs=[x]
            )
        return
    refitted = torch_tensorrt.dynamo.refit_module_weights(
        trt_model, new_program, arg_inputs=[x]
    )
    ref = new_model(x)
    torch.testing.assert_close(
        refitted(x).float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item()
    )


_FLOAT32_MAX = torch.finfo(torch.float32).max


@pytest.mark.unit
@pytest.mark.parametrize(
    "low_precision_type, values, keeps",
    [
        (torch.float16, [65504.0], False),
        # Rounds to 65504, the largest float16 value.
        (torch.float16, [65519.0], False),
        (torch.float16, [65520.0], True),
        (torch.float16, [-1e6], True),
        # bfloat16 has the exponent range of float32.
        (torch.bfloat16, [1e6], False),
        (torch.bfloat16, [_FLOAT32_MAX], True),
        # NaN and inf must not hide a value that overflows.
        (torch.float16, [float("nan"), 1e6], True),
        (torch.float16, [float("inf"), 1e6], True),
        # Alone they do not count.
        (torch.float16, [float("inf"), float("-inf"), float("nan"), 1.0], False),
    ],
    ids=[
        "fp16_max",
        "fp16_rounds_to_max",
        "fp16_rounds_to_inf",
        "fp16_negative",
        "bf16_1e6",
        "bf16_fp32_max",
        "fp16_nan_and_1e6",
        "fp16_inf_and_1e6",
        "fp16_only_nan_and_inf",
    ],
)
def test_autocast_constant_range_of_weights(low_precision_type, values, keeps):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(values))

        def forward(self, x):
            return x * self.weight

    dtype = _autocast_dtype_of_mul(
        Model().eval(), torch.randn(4, len(values)), low_precision_type
    )
    assert dtype == (torch.float32 if keeps else low_precision_type)


@pytest.mark.unit
@pytest.mark.parametrize("op", ["type_as", "dropout"])
def test_autocast_constant_range_reads_through_ops_that_return_their_input(op):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1e6]))

        def forward(self, x):
            if op == "type_as":
                y = x * self.weight.type_as(x)
            else:
                y = x * nn.functional.dropout(self.weight, 0.5, training=False)
            # Refit checks this float16 type_as with the rule.
            return y + (x + 1).type_as(x)

    from torch_tensorrt.dynamo.lowering.passes.inline_autocast_regions import (
        _RAN_AGAIN,
    )

    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    x = torch.randn(4, 1)
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    (mul,) = ep.graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
    assert mul.meta["val"].dtype == torch.float32
    # The results of the ops that the rule ran again do not stay in the graph, also
    # at refit.
    assert not any(_RAN_AGAIN in n.meta for n in ep.graph.nodes)
    ep = pre_export_lowering(
        torch.export.export(Model().eval(), (x,)), settings, refit=True
    )
    assert not any(_RAN_AGAIN in n.meta for n in ep.graph.nodes)


@pytest.mark.unit
@pytest.mark.parametrize(
    "low_precision_type, value, keeps",
    [
        (torch.float16, 65504.0, False),
        (torch.float16, 65520.0, True),
        (torch.float16, 100000, True),
        (torch.float16, -1e6, True),
        (torch.float16, float("inf"), False),
        (torch.float16, float("nan"), False),
        (torch.bfloat16, 1e6, False),
    ],
    ids=[
        "fp16_max",
        "fp16_rounds_to_inf",
        "fp16_int",
        "fp16_negative",
        "fp16_inf",
        "fp16_nan",
        "bf16_1e6",
    ],
)
def test_autocast_constant_range_of_scalars(low_precision_type, value, keeps):
    class Model(nn.Module):
        def forward(self, x):
            return x * value

    dtype = _autocast_dtype_of_mul(
        Model().eval(), torch.randn(4, 8), low_precision_type
    )
    assert dtype == (torch.float32 if keeps else low_precision_type)


@pytest.mark.unit
@pytest.mark.parametrize(
    "op",
    [
        "where",
        "masked_fill",
        "index_put",
        "sdpa",
        "sdpa_masking_a_whole_row",
        "sdpa_of_a_mask_filled_in_place",
        "index_put_accumulate",
        "where_1e6",
        "where_mask_and_1e6",
        "where_computed_mask_and_1e6",
    ],
)
def test_autocast_constant_range_skips_values_an_op_only_places(op):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            mask = torch.full((8, 8), torch.finfo(torch.float32).min).triu(1)
            self.register_buffer("mask", mask)
            self.register_buffer("weight", torch.full((8, 8), 1e6))
            mixed = mask.clone()
            mixed[1, 0] = 1e6
            self.register_buffer("mixed", mixed)
            whole_row = mask.clone()
            whole_row[0] = torch.finfo(torch.float32).min
            self.register_buffer("whole_row", whole_row)

        def forward(self, x):
            if op == "where":
                return torch.where(x > 0, x, self.mask)
            if op == "where_1e6":
                # Only a value at the limit of its type stands for infinity.
                return torch.where(x > 0, x, self.weight)
            if op == "where_mask_and_1e6":
                # The other values of a mask still count.
                return torch.where(x > 0, x, self.mixed)
            if op == "where_computed_mask_and_1e6":
                # Also for a mask that the graph computes.
                return torch.where(x > 0, x, self.mixed * 1.0)
            if op == "masked_fill":
                return x.masked_fill(x > 0, self.mask[0, -1])
            if op == "index_put":
                return x.index_put((torch.tensor([0]),), self.mask)
            if op == "index_put_accumulate":
                # The values are added to x, not placed.
                return x.index_put((torch.tensor([0]),), self.mask, accumulate=True)
            # A row that masks every key holds only -inf, as without the rule.
            mask = self.whole_row if op == "sdpa_masking_a_whole_row" else self.mask
            if op == "sdpa_of_a_mask_filled_in_place":
                # masked_fill_ only places 0 into the mask, as for a causal mask.
                mask = torch.full((8, 8), torch.finfo(torch.float32).min)
                mask.masked_fill_(torch.ones(8, 8, dtype=torch.bool).tril(), 0.0)
            return torch.nn.functional.scaled_dot_product_attention(
                x, x, x, attn_mask=mask
            )

    target = {
        "where": torch.ops.aten.where.self,
        "masked_fill": torch.ops.aten.masked_fill.Tensor,
        "index_put": torch.ops.aten.index_put.default,
        "sdpa": torch.ops.aten.scaled_dot_product_attention.default,
        "sdpa_masking_a_whole_row": torch.ops.aten.scaled_dot_product_attention.default,
        "sdpa_of_a_mask_filled_in_place": (
            torch.ops.aten.scaled_dot_product_attention.default
        ),
        "index_put_accumulate": torch.ops.aten.index_put.default,
        "where_1e6": torch.ops.aten.where.self,
        "where_mask_and_1e6": torch.ops.aten.where.self,
        "where_computed_mask_and_1e6": torch.ops.aten.where.self,
    }[op]
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    ep = pre_export_lowering(
        torch.export.export(Model().eval(), (torch.randn(2, 8, 8),)), settings
    )
    # The mask value is -inf in float16 for the next op anyway, so the op that only
    # places it runs in float16. index_put with accumulate=True adds it, so it does not.
    (node,) = ep.graph.find_nodes(op="call_function", target=target)
    keeps = op in (
        "index_put_accumulate",
        "where_1e6",
        "where_mask_and_1e6",
        "where_computed_mask_and_1e6",
    )
    assert node.meta["val"].dtype == (torch.float32 if keeps else torch.float16)


@pytest.mark.unit
@pytest.mark.parametrize(
    "reader",
    [
        "softmax_in_float32",
        "excluded_softmax",
        "softmax_in_a_disabled_region",
        "kept_div",
    ],
)
def test_autocast_constant_range_counts_a_mask_value_read_in_float32(reader):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            mask = torch.full((4, 4), torch.finfo(torch.float32).min)
            self.register_buffer("mask", mask)
            self.register_buffer("weight", torch.full((4,), _FLOAT32_MAX))

        def forward(self, x):
            if reader == "kept_div":
                # The div reads the weight itself, so it runs in float32.
                return torch.where(x > 0, self.weight, x) / self.weight
            scores = torch.where(x > 0, x, self.mask)
            if reader == "softmax_in_float32":
                return scores.softmax(-1, dtype=torch.float32)
            if reader == "softmax_in_a_disabled_region":
                with torch.autocast(x.device.type, enabled=False):
                    return scores.softmax(-1)
            return scores.softmax(-1)

    model = Model().cuda().eval()
    x = torch.randn(4, 4, device="cuda")
    # Row 0 masks every key. In float32 it holds no -inf, so its softmax is finite.
    x[0] = -1.0
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_ops=(
            {torch.ops.aten.softmax.int} if reader == "excluded_softmax" else set()
        ),
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "op",
    [
        "masked_fill_",
        "index_put_",
        "fill_",
        "copy_",
        "masked_fill_of_a_number",
        "fill_of_a_number",
    ],
)
def test_autocast_constant_range_skips_values_an_in_place_op_only_places(op):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            mask = torch.full((8, 8), torch.finfo(torch.float32).min)
            self.register_buffer("mask", mask)

        def forward(self, x):
            h = x * 2.0
            if op == "masked_fill_":
                h.masked_fill_(x > 0, self.mask[0, 0])
            elif op == "masked_fill_of_a_number":
                # -1e9 counts, but masked_fill_ is the only reader of the mul, as
                # in attention scores, so it runs in float32 on a copy of the mul.
                h.masked_fill_(x > 0, -1e9)
            elif op == "fill_of_a_number":
                h[:, :4].fill_(-1e9)
            elif op == "index_put_":
                h[torch.tensor([0])] = self.mask[:1]
            elif op == "fill_":
                h[:, :4] = self.mask[0, 0]
            else:
                h[:, :4] = self.mask[:, :4]
            return h.softmax(-1)

    model = Model().eval()
    x = torch.randn(8, 8)
    # masked_fill_ leaves a key in every row.
    x[:, 0] = -1.0
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    ep = pre_export_lowering(torch.export.export(model, (x,)), settings)
    # The mask value is -inf in float16 for the softmax anyway, so the mul that the
    # in-place op writes into runs in float16. -1e9 counts for fill_, which writes
    # into a slice of the mul, a view, so the mul runs in float32 with it.
    (mul,) = ep.graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
    assert mul.meta["val"].dtype == (
        torch.float32 if op == "fill_of_a_number" else torch.float16
    )
    # A value that the in-place op only places, also a number such as -1e9, does
    # not count for the softmax that reads what it wrote.
    (softmax,) = ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.softmax.int
    )
    assert softmax.meta["val"].dtype == torch.float16
    # The softmax sees the write. index_put_ masks every key of row 0, which then
    # holds only -inf and gives NaN, so there only the other rows match eager.
    out, expected = ep.module()(x).float(), model(x)
    if op == "index_put_":
        assert out[0].isnan().all()
        out, expected = out[1:], expected[1:]
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "case",
    [
        "fill_of_a_view",
        "no_grad_block",
        "chunk_of_a_kept_op",
        "no_grad_block_on_a_large_constant",
        "in_place_fill_of_a_large_number",
        "write_into_a_copy_of_a_kept_op",
        "write_into_a_half_of_a_kept_op",
        "write_into_a_channels_last_copy",
        "write_into_a_channels_last_copy_of_a_1x1x1x1_tensor",
        "write_into_a_channels_last_copy_of_a_2x3x1x1_tensor",
        "write_into_a_contiguous_copy_of_a_channels_last_tensor",
        "view_taken_before_a_no_grad_block",
        "view_returned_by_a_no_grad_block",
        "list_writer_on_a_large_constant",
        "one_tensor_list_writer",
        "write_through_a_no_op_half",
        "no_op_float_of_a_kept_op",
        "slice_of_a_half_of_a_large_constant",
        "in_place_op_on_a_fill",
        "reader_of_a_written_fill",
        "reader_of_a_written_tensor",
        "out_into_a_bfloat16_tensor",
        "out_that_is_also_an_input",
        "in_place_op_on_an_out_tensor",
        "no_op_bfloat16_of_a_kept_op",
        "no_grad_block_that_writes_two_tensors",
    ],
)
def test_autocast_constant_range_keeps_in_place_writes(case):
    class FillOfAView(nn.Module):
        def __init__(self, value):
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.value = value

        def forward(self, x):
            h = self.linear(x)
            # -1e9 keeps the linear in float32, so fill_ writes into a view of it there,
            # not into a cast copy.
            h[:, :4] = torch.tensor(self.value)
            return h.softmax(-1)

    class NoGradBlock(FillOfAView):
        def forward(self, x):
            h = self.linear(x)
            value = torch.full((), self.value, device=x.device)
            with torch.no_grad():
                h[:, :4] = value
            return h.softmax(-1)

    class ChunkOfAKeptOp(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.full((16,), 1e6))

        def forward(self, x):
            # The clamp reads 1e6 and runs in float32, so the write into a chunk of it
            # must too, or it would write into a float16 copy.
            y = self.scale.clamp(max=1000.0)
            first, _ = y.chunk(2)
            first[:4] = 0.0
            return x * y

    class NoGradBlockOnALargeConstant(ChunkOfAKeptOp):
        def forward(self, x):
            # The block writes only into y, so it runs in float32 with y.
            y = self.scale * 1e-3
            with torch.no_grad():
                y[:4] = 0.0
            return x * y

    class InPlaceFillOfALargeNumber(FillOfAView):
        def forward(self, x):
            # masked_fill_ reads -1e9 and is the only reader of the linear, so it
            # runs in float32 on a copy of the linear, which the softmax reads.
            h = self.linear(x)
            h.masked_fill_(x > 0, self.value)
            return h.softmax(-1)

    class WriteIntoACopyOfAKeptOp(ChunkOfAKeptOp):
        def forward(self, x):
            # copy=True makes new memory, so the list writer, which also writes into
            # another tensor, does not write into y.
            y = x / self.scale
            torch._foreach_add_([y.to(torch.float32, copy=True), x * 3.0], 1.0)
            return y * 1e6

    class WriteIntoAHalfOfAKeptOp(ChunkOfAKeptOp):
        def forward(self, x):
            # half() of the float32 y makes new memory too.
            y = x / self.scale
            torch._foreach_add_([y.half(), x * 3.0], 1.0)
            return y * 1e6

    class WriteIntoACopyOfAnotherLayout(nn.Module):
        def __init__(self, shape=(2, 4, 4, 4), memory_format=torch.channels_last):
            super().__init__()
            total = torch.full(shape, 1e6, dtype=torch.bfloat16)
            if memory_format == torch.contiguous_format:
                total = total.contiguous(memory_format=torch.channels_last)
            self.register_buffer("total", total)
            self.memory_format = memory_format

        def forward(self, x):
            # A memory format that h does not have makes a copy of it though the dtype
            # stays, also channels_last of a contiguous 1x1x1x1 h, so add_, which reads
            # 1e6, runs in float32 on the copy. A weight would keep its type either way.
            h = self.total * x.abs().max().to(torch.bfloat16)
            y = h.to(torch.bfloat16, memory_format=self.memory_format)
            y.add_(1e6)
            return y.float()

    class ListWriterOnALargeConstant(ChunkOfAKeptOp):
        def forward(self, x):
            # The mul reads 1e6 and runs in float32. A list writer writes each tensor
            # in its own type, so it doubles y there and z in float16.
            y = x * self.scale
            z = x * 2
            torch._foreach_mul_([y, z], 2.0)
            return y / self.scale + z

    class OneTensorListWriter(ChunkOfAKeptOp):
        def forward(self, x):
            # The list writer writes only into y, so it runs in float32 with y.
            y = self.scale * 1e-3
            torch._foreach_add_([y], 1000.0)
            return x * y

    class ViewReturnedByANoGradBlock(ChunkOfAKeptOp):
        def forward(self, x):
            y = self.scale.clamp(max=1000.0)
            with torch.no_grad():
                first = y[:4]
            first.fill_(0.0)
            return x * y

    class WriteThroughANoOpHalf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bound", torch.tensor(1e6))

        def forward(self, x):
            # half() returned the minimum when traced, so the write must reach first.
            # The minimum reads 1e6, and in float32 half() would make a copy.
            h = torch.minimum(x.half(), self.bound)
            first = h[:, :8]
            h.half()[:, :4] = 0.0
            return x[:, :8] * first

    class NoOpFloatOfAKeptOp(ChunkOfAKeptOp):
        def forward(self, x):
            # float() of the float32 mul returns it also when the mul runs in float32,
            # so the mul is still kept.
            y = x * self.scale
            z = y.float()
            y.div_(1e6)
            return z * 1.0

    class SliceOfAHalfOfALargeConstant(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mask", torch.full((8, 16), -1e9))

        def forward(self, x):
            # half() makes a float16 copy, so the fill must write into it and not
            # into a float32 copy of its slice.
            y = self.mask.clone().half()
            y[:, :4].fill_(0.0)
            return (x + y).softmax(-1)

    class InPlaceOpOnAFill(ChunkOfAKeptOp):
        def forward(self, x):
            # Autocast never casts torch.full, so mul_, which reads 1e6, runs in
            # float32 on it.
            h = torch.full((16,), 1e-3, device=x.device)
            h.mul_(self.scale)
            return x * h

    class ReaderOfAWrittenFill(nn.Module):
        def forward(self, x):
            # mul_ writes 1e6 into s, so the div that reads s runs in float32.
            s = torch.full((16,), 1.0, device=x.device)
            s.mul_(1e6)
            return x / s * 1e6

    class ReaderOfAWrittenTensor(ChunkOfAKeptOp):
        def forward(self, x):
            # add_ adds the 1e6 of scale to y, so the div that reads y runs in float32.
            y = x * 0.0 + 1.0
            y.add_(self.scale)
            return x / y * 1e6

    class OutIntoABfloat16Tensor(ChunkOfAKeptOp):
        def forward(self, x):
            # The mul reads 1e6, so it runs in float32 and writes its result in
            # bfloat16 into total, which a view taken before sees.
            total = torch.zeros(8, 16, dtype=torch.bfloat16, device=x.device)
            view = total[:4]
            torch.mul(x.to(torch.bfloat16), self.scale, out=total)
            return view.float()

    class OutThatIsAlsoAnInput(ChunkOfAKeptOp):
        def forward(self, x):
            # The mul reads 1e6 and writes into total, which it also reads.
            total = x.to(torch.bfloat16)
            view = total[:4]
            torch.mul(total, self.scale, out=total)
            return view.float()

    class InPlaceOpOnAnOutTensor(ChunkOfAKeptOp):
        def forward(self, x):
            # The mul writes into out, not into scale, so scale still counts for the
            # mul and for its other readers, and the add_ on out runs with the mul.
            out = torch.zeros(16, device=x.device)
            torch.mul(self.scale, 2.0, out=out)
            out.add_(1.0)
            return x * self.scale / out

    class NoOpBfloat16OfAKeptOp(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "total", torch.full((8, 16), 1e6, dtype=torch.bfloat16)
            )

        def forward(self, x):
            # bfloat16() returns h, but it makes a copy of h in float16 as in float32,
            # so the mul, which reads 1e6, still runs in float32.
            h = self.total * x.abs().max().to(torch.bfloat16)
            y = h.to(torch.bfloat16)
            y.add_(1e6)
            return y.float()

    class NoGradBlockThatWritesTwoTensors(ChunkOfAKeptOp):
        def forward(self, x):
            # The div reads 1e6, so the block runs in float32 with h, and z, which
            # runs in float16, is written back after it for a view taken before.
            h = x / self.scale
            z = x * 2.0
            first = z[:4]
            with torch.no_grad():
                h.mul_(2.0)
                z.add_(1.0)
            return h[:4] * self.scale + first

    class ViewTakenBeforeANoGradBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mask", torch.full((16, 16), -1e9))

        def forward(self, x):
            mask = self.mask.clone()
            row = mask[0]
            with torch.no_grad():
                mask[:, :4] = 0.0
            return (x + row).softmax(-1)

    model = {
        "fill_of_a_view": FillOfAView(-1e9),
        "no_grad_block": NoGradBlock(-1e9),
        "chunk_of_a_kept_op": ChunkOfAKeptOp(),
        "no_grad_block_on_a_large_constant": NoGradBlockOnALargeConstant(),
        "in_place_fill_of_a_large_number": InPlaceFillOfALargeNumber(-1e9),
        "write_into_a_copy_of_a_kept_op": WriteIntoACopyOfAKeptOp(),
        "write_into_a_half_of_a_kept_op": WriteIntoAHalfOfAKeptOp(),
        "write_into_a_channels_last_copy": WriteIntoACopyOfAnotherLayout(),
        "write_into_a_channels_last_copy_of_a_1x1x1x1_tensor": (
            WriteIntoACopyOfAnotherLayout((1, 1, 1, 1))
        ),
        "write_into_a_channels_last_copy_of_a_2x3x1x1_tensor": (
            WriteIntoACopyOfAnotherLayout((2, 3, 1, 1))
        ),
        "write_into_a_contiguous_copy_of_a_channels_last_tensor": (
            WriteIntoACopyOfAnotherLayout(memory_format=torch.contiguous_format)
        ),
        "view_taken_before_a_no_grad_block": ViewTakenBeforeANoGradBlock(),
        "view_returned_by_a_no_grad_block": ViewReturnedByANoGradBlock(),
        "list_writer_on_a_large_constant": ListWriterOnALargeConstant(),
        "one_tensor_list_writer": OneTensorListWriter(),
        "write_through_a_no_op_half": WriteThroughANoOpHalf(),
        "no_op_float_of_a_kept_op": NoOpFloatOfAKeptOp(),
        "slice_of_a_half_of_a_large_constant": SliceOfAHalfOfALargeConstant(),
        "in_place_op_on_a_fill": InPlaceOpOnAFill(),
        "reader_of_a_written_fill": ReaderOfAWrittenFill(),
        "reader_of_a_written_tensor": ReaderOfAWrittenTensor(),
        "out_into_a_bfloat16_tensor": OutIntoABfloat16Tensor(),
        "out_that_is_also_an_input": OutThatIsAlsoAnInput(),
        "in_place_op_on_an_out_tensor": InPlaceOpOnAnOutTensor(),
        "no_op_bfloat16_of_a_kept_op": NoOpBfloat16OfAKeptOp(),
        "no_grad_block_that_writes_two_tensors": NoGradBlockThatWritesTwoTensors(),
    }[case]
    model = model.cuda().eval()
    x = torch.randn(8, 16, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("size", [0, 1, 2, 4])
def test_autocast_constant_range_resizes_an_out_tensor(size, dtype):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.full((4,), 1e6))

        def forward(self, x):
            # The mul reads 1e6 and runs in float32. It resizes out to its result, as
            # in eager, so the result is written back into out at that size.
            out = torch.zeros(size, dtype=dtype, device=x.device)
            torch.mul(x, self.scale, out=out)
            return out.float() / 1e6

    model = Model().cuda().eval()
    x = torch.randn(4, device="cuda") * 1e-3
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-5)


@pytest.mark.unit
def test_autocast_constant_range_keeps_what_a_no_grad_block_only_reads():
    class Model(nn.Module):
        def forward(self, x):
            # The block runs in float16 and writes only z, so x, which it gets as a
            # float16 copy of inf, keeps its value for the div, which reads 1e6.
            z = torch.zeros(4, device=x.device)
            with torch.no_grad():
                z.add_(x.sign())
            return x / 1e6, z

    x = torch.full((4,), 7e4)
    expected = Model()(x)
    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    ep = pre_export_lowering(torch.export.export(Model().eval(), (x,)), settings)
    for out, ref in zip(ep.module()(x.clone()), expected):
        torch.testing.assert_close(out.float(), ref)


@pytest.mark.unit
@pytest.mark.parametrize("size", [0, 1])
def test_autocast_constant_range_resizes_the_out_tensors_of_topk(size):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            data = torch.arange(8, dtype=torch.bfloat16) * 4096 + 1e6
            self.register_buffer("data", data)

        def forward(self, x):
            # topk reads 1e6 and runs in float32. It resizes both out tensors to 2.
            values = torch.zeros(size, dtype=torch.bfloat16, device=x.device)
            indices = torch.zeros(size, dtype=torch.int64, device=x.device)
            torch.topk(self.data, 2, out=(values, indices))
            return values.float() / 1e6 + x, indices

    model = Model().cuda().eval()
    x = torch.zeros(2, device="cuda")
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    for out, ref in zip(trt_model(x), model(x)):
        torch.testing.assert_close(out.to(ref.dtype), ref, rtol=1e-2, atol=1e-2)


@pytest.mark.unit
def test_autocast_constant_range_does_not_read_a_weight_through_an_out_op():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.full((16,), 1e6))

        def forward(self, x):
            # The mul reads 1e6, and the clone reads what the mul wrote with it, so
            # both stay in FP32. The values of buf are not those of w, so the mul
            # that reads the clone runs in float16.
            buf = torch.zeros(16, device=x.device)
            torch.mul(self.w, 1e-6, out=buf)
            return x * buf.clone()

    settings = CompilationSettings(
        enable_autocast=True, autocast_low_precision_type=torch.float16
    )
    pre_export_lowering(
        torch.export.export(Model().eval(), (torch.ones(16),)), settings
    )
    kept = settings._autocast_constant_range_nodes
    assert "mul" in kept and "mul_1" not in kept


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_keeps_the_upcast_a_view_needs(dtype):
    class Model(nn.Module):
        def forward(self, x):
            # x[::2] is strided; its .float() copy is contiguous, so view(-1) works.
            return x[::2].float().view(-1) * 2

    model = Model().cuda().eval()
    x = torch.randn(4, 4, device="cuda", dtype=dtype)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x,)),
        arg_inputs=[x],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=dtype,
    )
    torch.testing.assert_close(trt_model(x).float(), model(x), rtol=1e-2, atol=1e-2)


@pytest.mark.unit
@pytest.mark.critical
def test_autocast_keeps_the_upcast_an_in_place_op_writes():
    class Model(nn.Module):
        def forward(self, x):
            # add_ writes into the float32 copy, so x itself must stay unchanged.
            y = x.float()
            y.add_(1)
            return y * 2, x * 3

    model = Model().cuda().eval()
    x = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float16)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x.clone(),)),
        arg_inputs=[x.clone()],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
    )
    doubled, tripled = trt_model(x.clone())
    torch.testing.assert_close(doubled.float(), torch.tensor([4.0, 6.0], device="cuda"))
    torch.testing.assert_close(tripled.float(), torch.tensor([3.0, 6.0], device="cuda"))


def _add_one_under_autocast(y, bits):
    with torch.autocast(y.device.type, dtype=torch.float16):
        y.add_(1.0)


def _add_one_under_no_grad(y, bits):
    with torch.no_grad():
        y.add_(1.0)


def _double_after_a_block(y, bits):
    _add_one_under_autocast(y, bits)
    y.mul_(2)


def _add_one_to_a_row_under_autocast(y, bits):
    # The block writes y only through y[0], so it returns nothing and nothing uses it.
    with torch.autocast(y.device.type, dtype=torch.float16):
        y[0].add_(1.0)


@pytest.mark.unit
@pytest.mark.critical
@pytest.mark.parametrize(
    "write",
    [
        lambda y, bits: bits.fill_(0),
        lambda y, bits: bits[0].fill_(0x3F800000),
        lambda y, bits: y[0].view(torch.int32).fill_(0x3F800000),
        lambda y, bits: y.mul_(2),
        # y[:1] * 3 runs in float16, and index_copy_, which runs in PyTorch below,
        # needs its source in the dtype of y.
        lambda y, bits: y.index_copy_(0, torch.tensor([1], device=y.device), y[:1] * 3),
        # The products run in float16, and addmm_, which runs in PyTorch below, needs
        # its matrices in the dtype of y.
        lambda y, bits: y.addmm_(y[:, :2] * 1, y[:2] * 2),
        _add_one_under_autocast,
        _add_one_under_no_grad,
        _double_after_a_block,
        lambda y, bits: torch._foreach_add_([y], 1.0),
        # y * 2 runs in float16, and _foreach_lerp_ needs it in the dtype of y.
        lambda y, bits: torch._foreach_lerp_([y], [y * 2], 0.5),
        _add_one_to_a_row_under_autocast,
    ],
    ids=[
        "view",
        "select_of_view",
        "view_of_select",
        "viewed_tensor",
        "index_copy",
        "addmm",
        "autocast_block",
        "no_grad_block",
        "after_block",
        "list",
        "list_with_a_source",
        "write_only_block",
    ],
)
def test_autocast_keeps_writes_into_the_memory_of_a_dtype_view(write):
    class Model(nn.Module):
        def forward(self, x):
            y = x + 0
            bits = y.view(torch.int32)
            # 0x3F800000 are the bits of 1.0 in float32.
            write(y, bits)
            return y * 2, bits + 0

    model = Model().cuda().eval()
    x = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4)
    trt_model = torch_tensorrt.dynamo.compile(
        torch.export.export(model, (x.clone(),)),
        arg_inputs=[x.clone()],
        min_block_size=1,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        torch_executed_ops={
            "torch.ops.aten.index_copy.default",
            "torch.ops.aten.addmm.default",
        },
    )
    doubled, bits = trt_model(x.clone())
    expected_doubled, expected_bits = model(x.clone())
    torch.testing.assert_close(doubled.float(), expected_doubled)
    torch.testing.assert_close(bits, expected_bits)
