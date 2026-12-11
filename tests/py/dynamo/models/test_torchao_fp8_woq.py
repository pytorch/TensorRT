# type: ignore
import importlib.util
import unittest

import pytest
import torch
import torch_tensorrt as torchtrt
from torch_tensorrt.dynamo.utils import COSINE_THRESHOLD, cosine_similarity

from ..quantization_utils import quantization_available

assertions = unittest.TestCase()


def _has_fp8_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9


def _has_mslk() -> bool:
    if not quantization_available("mslk"):
        return False
    # TorchAO's Int4Tensor.from_hp raises "Requires mslk >= 1.0.0" when this import
    # fails; it does not check the version. A Python-only MSLK install
    # (MSLK_PYTHON_ONLY=1) reports 0.0.0 but provides it, so test the import itself.
    try:
        from mslk.quantize.shuffle import int4_row_quantize_zp  # noqa: F401
    except Exception:
        return False
    return True


def _promote_float8_woq(model: torch.nn.Module) -> torch.nn.Module:
    from torchao.quantization import dequantize_affine
    from torchao.quantization.quantize_.workflows import Float8Tensor

    class Float8TensorNonDecomposed(Float8Tensor):
        def dequantize(self, output_dtype=None):
            if output_dtype is None:
                output_dtype = torch.bfloat16
            return dequantize_affine(
                self.qdata,
                self.block_size,
                self.scale,
                None,
                self.qdata.dtype,
                output_dtype=output_dtype,
            )

    for param in model.parameters():
        if isinstance(param, Float8Tensor):
            param.__class__ = Float8TensorNonDecomposed
            param.requires_grad_(False)
    return model


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not _has_fp8_gpu(), "FP8 GPU (compute capability >= 9.0) is required")
def test_linear_fp8_woq():
    from torch._inductor.constant_folding import (
        _dont_constant_fold,
        add_dont_constant_fold,
    )
    from torchao.quantization import Float8WeightOnlyConfig, quantize_

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(64, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model = LinearModel().eval().to(dtype=torch.bfloat16, device="cuda")
    example_input = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
    quantize_(model, Float8WeightOnlyConfig())
    model = _promote_float8_woq(model)

    op = torch.ops.torchao.dequantize_affine.default
    add_dont_constant_fold(op)
    try:
        exp_program = torch.export.export(model, (example_input,), strict=True)
    finally:
        if op in _dont_constant_fold:
            _dont_constant_fold.remove(op)

    dq_nodes = [
        n
        for n in exp_program.graph.nodes
        if n.target == torch.ops.torchao.dequantize_affine.default
    ]
    assertions.assertTrue(
        len(dq_nodes) >= 1,
        msg="Exported graph is missing torchao.dequantize_affine",
    )

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    if isinstance(trt_out, (list, tuple)):
        trt_out = trt_out[0]
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "TorchAO FP8 WOQ TRT outputs don't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not _has_fp8_gpu(), "FP8 GPU (compute capability >= 9.0) is required")
def test_linear_fp8_static():
    import sys
    from pathlib import Path

    example_dir = (
        Path(__file__).resolve().parents[4] / "examples" / "dynamo" / "torchao"
    )
    sys.path.insert(0, str(example_dir))
    from static_fp8_utils import quantize_static_fp8

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear1 = torch.nn.Linear(32, 64, bias=False)
            self.linear2 = torch.nn.Linear(64, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear2(self.linear1(x))

    model = LinearModel().eval().to(dtype=torch.bfloat16, device="cuda")
    example_input = torch.randn(4, 32, dtype=torch.bfloat16, device="cuda")
    quantize_static_fp8(model, (example_input,), calibration_steps=3)

    exp_program = torch.export.export(model, (example_input,), strict=True)
    graph_str = str(exp_program.graph)
    assertions.assertIn(
        "quantize_affine_float8_non_decomposed",
        graph_str,
        "Exported graph is missing static FP8 quantize",
    )
    assertions.assertIn(
        "dequantize_affine_float8_non_decomposed",
        graph_str,
        "Exported graph is missing static FP8 dequantize",
    )

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    if isinstance(trt_out, (list, tuple)):
        trt_out = trt_out[0]
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "TorchAO static FP8 TRT outputs don't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@pytest.mark.parametrize(
    "weight_dtype", [torch.int8, torch.float8_e4m3fn], ids=["int8", "float8"]
)
def test_dequantize_default_output_dtype(weight_dtype):
    # torch.export drops output_dtype when it equals the schema default, float32,
    # so a graph without it must still dequantize to float32.
    if weight_dtype == torch.float8_e4m3fn and not _has_fp8_gpu():
        pytest.skip("FP8 GPU (compute capability >= 9.0) is required")
    from torch._inductor.constant_folding import (
        _dont_constant_fold,
        add_dont_constant_fold,
    )

    if weight_dtype == torch.int8:
        op = torch.ops.torchao.dequantize_affine.default
        weight = torch.randint(-128, 128, (128, 64), dtype=torch.int8)
        scale = torch.rand(128, 1) / 100 + 0.001
        output_dtype_index = 7

        def dequantize(weight, scale):
            return op(weight, [1, 64], scale, None, torch.int8)

    else:
        op = torch.ops.torchao.dequantize_affine_float8_non_decomposed.default
        weight = torch.randn(128, 64).to(torch.float8_e4m3fn)
        scale = torch.tensor(0.01)
        output_dtype_index = 2

        def dequantize(weight, scale):
            return op(weight, scale)

    class DequantizedLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("weight", weight)
            self.register_buffer("scale", scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ dequantize(self.weight, self.scale).t()

    model = DequantizedLinear().eval().cuda()
    example_input = torch.randn(8, 64, device="cuda")

    add_dont_constant_fold(op)
    try:
        exp_program = torch.export.export(model, (example_input,), strict=True)
    finally:
        if op in _dont_constant_fold:
            _dont_constant_fold.remove(op)

    dq_nodes = [n for n in exp_program.graph.nodes if n.target == op]
    assertions.assertEqual(
        len(dq_nodes), 1, msg="Exported graph is missing the dequantize op"
    )
    assertions.assertNotIn("output_dtype", dq_nodes[0].kwargs)
    assertions.assertLessEqual(len(dq_nodes[0].args), output_dtype_index)

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "Dequantize with the default output dtype doesn't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
def test_groupwise_int8_outside_int4_range_runs_in_pytorch():
    # TensorRT dequantizes group-wise int8 weights as INT4, which cannot hold these.
    from torch._inductor.constant_folding import (
        _dont_constant_fold,
        add_dont_constant_fold,
    )

    op = torch.ops.torchao.dequantize_affine.default

    class DequantizedLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "weight", torch.randint(-128, 128, (128, 64), dtype=torch.int8)
            )
            self.register_buffer("scale", torch.rand(128, 2) / 100 + 0.001)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ op(self.weight, [1, 32], self.scale, None, torch.int8).t()

    model = DequantizedLinear().eval().cuda()
    example_input = torch.randn(8, 64, device="cuda")

    add_dont_constant_fold(op)
    try:
        exp_program = torch.export.export(model, (example_input,), strict=True)
    finally:
        if op in _dont_constant_fold:
            _dont_constant_fold.remove(op)

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    pytorch_ops = [
        node.target
        for name, submodule in trt_mod.named_children()
        if name.startswith("_run_on_gpu")
        for node in submodule.graph.nodes
    ]
    assertions.assertIn(op, pytorch_ops)

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "Group-wise int8 dequantize doesn't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
def test_int4_dequantize_into_float32():
    # TensorRT-RTX fuses an INT4 dequantize with a constant scale into a float32
    # matmul, and then cannot create the execution context. So on TensorRT-RTX the
    # dequantize runs in PyTorch.
    from torch._inductor.constant_folding import (
        _dont_constant_fold,
        add_dont_constant_fold,
    )

    op = torch.ops.torchao.dequantize_affine.default

    class DequantizedLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "weight", torch.randint(-8, 8, (128, 64), dtype=torch.int8)
            )
            self.register_buffer("scale", torch.rand(128, 2) / 100 + 0.001)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ op(self.weight, [1, 32], self.scale, None, torch.int8).t()

    model = DequantizedLinear().eval().cuda()
    example_input = torch.randn(8, 64, device="cuda")

    add_dont_constant_fold(op)
    try:
        exp_program = torch.export.export(model, (example_input,), strict=True)
    finally:
        if op in _dont_constant_fold:
            _dont_constant_fold.remove(op)

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )
    pytorch_ops = [
        node.target
        for name, submodule in trt_mod.named_children()
        if name.startswith("_run_on_gpu")
        for node in submodule.graph.nodes
    ]
    if torchtrt.ENABLED_FEATURES.tensorrt_rtx:
        assertions.assertIn(op, pytorch_ops)
    else:
        assertions.assertNotIn(op, pytorch_ops)

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "INT4 dequantize into float32 doesn't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(
    importlib.util.find_spec("triton") is None,
    "TorchAO INT4 dependencies require Triton, which is unavailable",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@unittest.skipIf(not _has_mslk(), "TorchAO INT4 requires mslk >= 1.0.0")
def test_linear_int4_woq():
    import sys
    from pathlib import Path

    example_dir = (
        Path(__file__).resolve().parents[4] / "examples" / "dynamo" / "torchao"
    )
    sys.path.insert(0, str(example_dir))
    from int4_utils import pre_process_model_for_export, quantize_linear_int4_symmetric
    from utils import exclude_dq_from_constant_folding

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(64, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model = LinearModel().eval().to(dtype=torch.bfloat16, device="cuda")
    example_input = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
    quantize_linear_int4_symmetric(model, group_size=32)
    model = pre_process_model_for_export(model)
    assertions.assertTrue(
        torch.all(model.linear.weight.zero_point == 0).item(),
        msg="INT4 WOQ test expected symmetric zero_point",
    )

    with exclude_dq_from_constant_folding():
        exp_program = torch.export.export(model, (example_input,), strict=True)

    dq_nodes = [
        n
        for n in exp_program.graph.nodes
        if n.target == torch.ops.torchao.dequantize_affine.default
    ]
    assertions.assertTrue(
        len(dq_nodes) >= 1,
        msg="Exported graph is missing torchao.dequantize_affine",
    )

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        immutable_weights=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    if isinstance(trt_out, (list, tuple)):
        trt_out = trt_out[0]
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "TorchAO INT4 WOQ TRT outputs don't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


def _has_nvfp4_support() -> bool:
    if not quantization_available("torchao"):
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return False
    try:
        import tensorrt as trt
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor  # noqa: F401

        return hasattr(trt.DataType, "FP4")
    except Exception:
        return False


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@unittest.skipIf(not _has_nvfp4_support(), "TensorRT FP4 DataType is required")
def test_linear_nvfp4_woq():
    import sys
    from pathlib import Path

    example_dir = (
        Path(__file__).resolve().parents[4] / "examples" / "dynamo" / "torchao"
    )
    sys.path.insert(0, str(example_dir))
    from nvfp4_utils import pre_process_model_for_export, quantize_linear_nvfp4

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(64, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model = LinearModel().eval().to(dtype=torch.bfloat16, device="cuda")
    example_input = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
    quantize_linear_nvfp4(model)
    model = pre_process_model_for_export(model)

    exp_program = torch.export.export(model, (example_input,), strict=True)

    dq_nodes = [
        n
        for n in exp_program.graph.nodes
        if n.target == torch.ops.torchao_trt.dequantize_nvfp4.default
    ]
    assertions.assertTrue(
        len(dq_nodes) >= 1,
        msg="Exported graph is missing torchao_trt.dequantize_nvfp4",
    )

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        immutable_weights=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    if isinstance(trt_out, (list, tuple)):
        trt_out = trt_out[0]
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "TorchAO NVFP4 WOQ TRT outputs don't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()


def _has_mxfp4_support() -> bool:
    if not quantization_available("torchao"):
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return False
    try:
        import tensorrt as trt
        from torchao.prototype.mx_formats.mx_tensor import MXTensor  # noqa: F401

        return hasattr(trt.DataType, "FP4") and hasattr(trt.DataType, "E8M0")
    except Exception:
        return False


@pytest.mark.unit
@unittest.skipIf(
    not quantization_available("torchao"),
    "torchao not installed or quantization tests disabled",
)
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@unittest.skipIf(
    not _has_mxfp4_support(), "TensorRT FP4 and E8M0 DataTypes are required"
)
def test_linear_mxfp4():
    import sys
    from pathlib import Path

    example_dir = (
        Path(__file__).resolve().parents[4] / "examples" / "dynamo" / "torchao"
    )
    sys.path.insert(0, str(example_dir))
    from mxfp4_utils import pre_process_model_for_export, quantize_linear_mxfp4

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(64, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    model = LinearModel().eval().to(dtype=torch.bfloat16, device="cuda")
    example_input = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
    quantize_linear_mxfp4(model)
    model = pre_process_model_for_export(model)

    exp_program = torch.export.export(model, (example_input,), strict=True)

    dq_nodes = [
        n
        for n in exp_program.graph.nodes
        if n.target == torch.ops.torchao_trt.dequantize_mxfp4.default
    ]
    assertions.assertTrue(
        len(dq_nodes) >= 1,
        msg="Exported graph is missing torchao_trt.dequantize_mxfp4",
    )

    trt_mod = torchtrt.dynamo.compile(
        exp_program,
        inputs=[example_input],
        min_block_size=1,
        require_full_compilation=True,
        immutable_weights=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
    )

    with torch.no_grad():
        eager_out = model(example_input)
        trt_out = trt_mod(example_input)
    if isinstance(trt_out, (list, tuple)):
        trt_out = trt_out[0]
    cos_sim = cosine_similarity(eager_out, trt_out)
    assertions.assertTrue(
        cos_sim > COSINE_THRESHOLD,
        msg=(
            "TorchAO MXFP4 TRT outputs don't match eager. "
            f"Cosine sim score: {cos_sim} Threshold: {COSINE_THRESHOLD}"
        ),
    )
    torch._dynamo.reset()
