"""Explicit GPU/QDP smoke tests; CPU runs skip these, never simulate them."""

from pathlib import Path

import pytest
import torch

from moe_kernel_lab.candidate import seal, write_json
from moe_kernel_lab.harness import evaluate


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Torch-TensorRT QDP"
)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("backend", ["cuda", "cutile"])
def test_starter_kernel_eager_and_trt(tmp_path, dtype, backend):
    source = Path(__file__).resolve().parents[1] / (
        "silu_mul.cu" if backend == "cuda" else "silu_mul_cutile.py"
    )
    manifest = tmp_path / "candidate.json"
    candidate = seal(source, manifest, dtype, backend=backend)
    workload = tmp_path / "workload.json"
    write_json(
        workload,
        dict(
            schema=1,
            dtype=dtype,
            experts_per_rank=2,
            rows=5,
            hidden=11,
            intermediate=33,
        ),
    )
    result = evaluate(manifest, workload, iterations=3, warmup=2)
    assert result["status"] == "verified"
    assert result["candidate_id"] == candidate.identity
    assert result["verified_cases"] >= 20
    assert result["deployment_accepted"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and QDP")
@pytest.mark.parametrize("strided", [False, True])
def test_bfloat16_plugin_tensor_is_zero_copy(strided):
    import tensorrt as trt
    import tensorrt.plugin as trtp
    from torch_tensorrt.dynamo.conversion.plugins._generate_plugin import (
        _plugin_tensor_to_torch,
    )

    source = torch.randn(3, 10, device="cuda", dtype=torch.bfloat16)
    if strided:
        source = source[:, ::2]
    descriptor = trtp.Tensor()
    descriptor.data_ptr = source.data_ptr()
    descriptor.dtype = trt.bfloat16
    descriptor.shape = source.shape
    descriptor.strides = source.stride()
    descriptor.format = trt.TensorFormat.LINEAR
    view = _plugin_tensor_to_torch(descriptor, torch.cuda.current_stream().cuda_stream)
    assert view.data_ptr() == source.data_ptr()
    assert view.stride() == source.stride()
    torch.testing.assert_close(view, source)
    view.fill_(2)
    torch.testing.assert_close(source, torch.full_like(source, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA C++ runtime")
def test_runtime_rejects_failed_plugin_enqueue():
    from torch_tensorrt.dynamo.conversion.plugins import custom_op
    from moe_kernel_lab.harness import compile_full, disable_profiling

    state = {"fail": False}

    @torch.library.custom_op(
        "qwen_moe_test::enqueue_failure", mutates_args=(), device_types="cuda"
    )
    def operation(x: torch.Tensor) -> torch.Tensor:
        if state["fail"]:
            raise RuntimeError("intentional enqueue failure")
        return x + 1

    @operation.register_fake
    def fake(x):
        return torch.empty_like(x)

    custom_op("qwen_moe_test::enqueue_failure", use_aot_if_available=False)

    class Module(torch.nn.Module):
        def forward(self, x):
            return operation(x)

    x = torch.ones(8, device="cuda")
    compiled = compile_full(Module(), x)
    disable_profiling(compiled)
    torch.testing.assert_close(compiled(x), x + 1)
    state["fail"] = True
    with pytest.raises(RuntimeError, match="enqueueV3 failed"):
        compiled(x)
