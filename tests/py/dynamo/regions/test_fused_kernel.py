# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise automatic region registration through the public compile API."""

from dataclasses import replace
from functools import partial
from threading import Lock
from types import SimpleNamespace

import pytest
import torch
import torch_tensorrt
from torch_tensorrt import kernels, region
from torch_tensorrt.dynamo.region_compilation import (
    audit_region_placement,
    get_region_records,
)
from torch_tensorrt.region import RegionCaptureError, RegionError

from ._utils import capture_regions as _capture
from ._utils import compile_regions as _compile

# Use test-level skips: collection skips omit the JUnit ``type`` attribute and
# cannot be consumed by the CI results reporter on Windows and TensorRT RTX.
try:
    import tensorrt.plugin as trtp
    import triton
    import triton.language as tl
except ImportError:
    triton = None

pytestmark = pytest.mark.skipif(
    triton is None, reason="Triton and TensorRT QDP plugin support are required"
)

requires_cuda_qdp = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch_tensorrt.ENABLED_FEATURES.qdp_plugin,
    reason="CUDA and TensorRT QDP plugin support are required",
)
BLOCK = 128


if triton is not None:

    @triton.jit
    def _unary_kernel(x, n, y, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(x + offsets, offsets < n, other=0.0) + 0.25
        tl.store(y + offsets, tl.where(values < 0, 0.0, values), offsets < n)

    @triton.jit
    def _row_kernel(x, cols, y, row_sum, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        values = tl.load(x + row * cols + offsets, offsets < cols, other=0.0)
        shifted = values + 0.25
        tl.store(
            y + row * cols + offsets,
            tl.where(shifted < 0, 0.0, shifted),
            offsets < cols,
        )
        tl.store(row_sum + row, tl.sum(values, 0))

    @triton.jit
    def _bias_kernel(x, bias, n, y, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(x + offsets, offsets < n, other=0.0)
        values += tl.load(bias + offsets, offsets < n, other=0.0)
        tl.store(y + offsets, tl.where(values < 0, 0.0, values), offsets < n)

    @triton.jit
    def _subtract_kernel(first, second, n, result, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lhs = tl.load(first + offsets, offsets < n, other=0.0)
        rhs = tl.load(second + offsets, offsets < n, other=0.0)
        tl.store(result + offsets, lhs - rhs, offsets < n)


def _grid(inputs, outputs):
    return (trtp.cdiv(inputs[0].shape_expr.numel(), BLOCK),)


def _extras(inputs, outputs):
    return [trtp.SymInt32(inputs[0].shape_expr.numel())]


def _fused(kernel=lambda: _unary_kernel, **overrides):
    options = dict(constexprs={"BLOCK": BLOCK}, grid=_grid, extra_args_fn=_extras)
    options.update(overrides)
    return region.fused_kernel(kernel=kernel, **options)


@pytest.mark.parametrize(
    "input_dtype, output_dtype, input_type, output_type",
    [
        (torch.float16, torch.float32, "*fp16", "*fp32"),
        (torch.bfloat16, torch.int64, "*bf16", "*i64"),
        (torch.bool, torch.float8_e4m3fn, "*i1", "*fp8e4nv"),
    ],
)
def test_triton_auto_signature_uses_analyzer_contract(
    monkeypatch, input_dtype, output_dtype, input_type, output_type
):
    from torch_tensorrt.dynamo.region_compilation._plugins import (
        _TensorBoundary,
        _triton_signature,
    )
    from torch_tensorrt.kernels import _triton

    # The analyzer may be re-exported from shared helpers without its private tables.
    monkeypatch.setattr(
        kernels, "_triton", SimpleNamespace(analyze_signature=_triton.analyze_signature)
    )
    registration = partial(
        kernels.triton_op, kernel=_unary_kernel, constexprs={"BLOCK": BLOCK}
    )
    inputs = [_TensorBoundary((BLOCK,), input_dtype, torch.device("cuda"))]
    outputs = [_TensorBoundary((BLOCK,), output_dtype, torch.device("cuda"))]
    assert _triton_signature(registration, inputs, outputs, "activation") == {
        "x": input_type,
        "n": "i32",
        "y": output_type,
    }
    with pytest.raises(
        RegionError, match="dtype unsupported by Triton QDP: torch.float64"
    ):
        _triton_signature(
            registration,
            [replace(inputs[0], dtype=torch.float64)],
            outputs,
            "activation",
        )


class Unary(torch.nn.Module):
    def forward(self, x):
        with _fused(name="activation"):
            y = torch.relu(x + 0.25)
        return y


class CudaUnary(torch.nn.Module):
    def __init__(self):
        super().__init__()
        spec = kernels.KernelSpec(
            kernel_source=r"""
            extern "C" __global__ void relu_add(const float* x, int n, float* y) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) y[i] = fmaxf(x[i] + 0.25f, 0.0f);
            }
            """,
            kernel_name="relu_add",
            extras=[kernels.Numel("arg0")],
            geometry=kernels.Elementwise(),
        )
        # Local kernel descriptors stay outside Dynamo's graph.
        self.kernel_factory = lambda: spec

    def forward(self, x):
        with region.fused_kernel(kernel=self.kernel_factory):
            y = torch.relu(x + 0.25)
        return y


def _assert_plugin_ownership(compiled, count):
    records = [
        record for record in get_region_records(compiled) if record.route == "plugin"
    ]
    assert len(records) == count
    engine_ids = [
        region_id
        for module in compiled.modules()
        for region_id in getattr(module, "_torch_tensorrt_plugin_regions", ())
    ]
    assert sorted(engine_ids) == sorted(record.id for record in records)
    assert all(record.owner.startswith("_run_on_acc") for record in records)
    # No plugin call may remain outside an engine.
    for module in compiled.modules():
        if isinstance(module, torch.fx.GraphModule):
            assert not any(
                node.op == "call_function" and node.target == record.plugin_op
                for node in module.graph.nodes
                for record in records
            )
    return records


@requires_cuda_qdp
def test_triton_region_is_one_plugin_in_a_real_engine():
    x = torch.randn(3, 129, device="cuda")
    model = Unary().eval()
    with torch.inference_mode():
        compiled = _compile(model, [x], require_full_compilation=True)
        records = _assert_plugin_ownership(compiled, 1)
        torch.testing.assert_close(compiled(x), model(x))
        other = torch.randn_like(x)
        torch.testing.assert_close(compiled(other), model(other))

        # Eager dispatch must respect the captured shape and dtype.
        op = records[0].plugin_op
        torch.testing.assert_close(op(x), model(x))
        with pytest.raises(RegionError, match="captured static shapes"):
            op(torch.randn(4, 129, device="cuda"))
        with pytest.raises(RegionError, match="captured static shapes"):
            op(x.to(torch.float16))

        engine = compiled.get_submodule(records[0].owner)
        assert str(op) in engine.get_layer_info()
        graph = torch.fx.Graph()
        graph.output(graph.call_module("nested", (graph.placeholder("x"),)))
        wrapper = torch.fx.GraphModule({"nested": compiled}, graph)
        nested_record = replace(records[0], owner=None)
        audit_region_placement(wrapper, [nested_record], require_plugins_in_trt=True)
        assert wrapper.get_submodule(nested_record.owner) is engine


def test_plugin_inputs_must_be_listed_for_multiple_tensors():
    class Unlisted(torch.nn.Module):
        def forward(self, x, y):
            with _fused(lambda: _subtract_kernel):
                result = y - x
            return result

    with pytest.raises(TypeError, match="tuple or list of tensors"):
        with _fused(inputs=torch.ones(2)):
            pass
    # Capture rejects the ambiguous binding before any CUDA or TensorRT work.
    with pytest.raises(RegionCaptureError, match="fused_kernel .* pass inputs="):
        _capture(Unlisted(), torch.ones(2, 8), torch.ones(2, 8))


@requires_cuda_qdp
def test_cuda_region_checks_engine_pointer_dtypes_before_launch(monkeypatch):
    import tensorrt as trt
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch_tensorrt.dynamo.region_compilation._plugins import register_region_plugin
    from torch_tensorrt.kernels import _derive, _register
    from torch_tensorrt.region._plugin import prepare_plugin

    class Launch:
        def __init__(self):
            self.lock = Lock()

        def __call__(self, *args):
            raise RuntimeError("launch callback reached")

    launch = Launch()
    spec = kernels.KernelSpec(
        "unused source",
        "kernel",
        extras=[],
        include_paths=[],
        geometry=kernels.Custom(launch),
    )
    captured_spec = prepare_plugin(spec)
    spec.extras.append(kernels.Numel("arg0"))
    spec.include_paths.append("changed_after_capture")
    assert not captured_spec.extras and not captured_spec.include_paths
    assert captured_spec.geometry.fn is launch
    with torch._subclasses.fake_tensor.FakeTensorMode():
        child = make_fx(lambda x: (x + 1,))(torch.empty(8, device="cuda"))
    captured = {}

    def capture_registration(**kwargs):
        captured.update(kwargs)
        namespace, name = kwargs["op_name"].split("::")
        monkeypatch.setattr(
            getattr(torch.ops, namespace),
            name,
            SimpleNamespace(default=object()),
            raising=False,
        )

    monkeypatch.setattr(
        _derive, "_compile_kernel", lambda spec: (b"unused PTX", None, None)
    )
    monkeypatch.setattr(
        _register, "register_precompiled_qdp_plugin", capture_registration
    )
    register_region_plugin(child, captured_spec, region_id="pointer-dtype")
    actual = SimpleNamespace(dtype=trt.float32)
    wrong = SimpleNamespace(dtype=trt.float16)
    for inputs, outputs in (([wrong], [actual]), ([actual], [wrong])):
        with pytest.raises(ValueError, match="descriptor has dtype"):
            captured["aot_fn"](inputs, outputs, 0)
    with pytest.raises(RuntimeError, match="launch callback reached"):
        captured["aot_fn"]([actual], [actual], 0)


@requires_cuda_qdp
def test_plugin_region_rejects_final_pytorch_fallback():
    x = torch.randn(3, 17, device="cuda")
    with pytest.raises(RegionError, match="must run in a TensorRT plugin"):
        # The one custom op is smaller than the requested minimum partition.
        _compile(Unary().eval(), [x], min_block_size=10)


@requires_cuda_qdp
@pytest.mark.parametrize("model_type", [Unary, CudaUnary])
def test_plugin_region_rejects_hardware_compatible_engines(monkeypatch, model_type):
    def unexpected(*args, **kwargs):
        raise AssertionError("A conflicting region attempted kernel registration")

    monkeypatch.setattr(kernels, "triton_op", unexpected)
    monkeypatch.setattr(kernels, "cuda_kernel_op", unexpected)
    # Plugin PTX targets the compiling GPU: stop before compiling any kernel.
    with pytest.raises(RegionError, match="incompatible with hardware_compatible=True"):
        _compile(
            model_type().eval(),
            [torch.randn(3, 17, device="cuda")],
            hardware_compatible=True,
        )


@requires_cuda_qdp
@pytest.mark.parametrize("invalid", ["dtype", "extras", "constexpr", "grid"])
def test_plugin_region_rejects_invalid_launch_contract(invalid):
    class InvalidLaunch(torch.nn.Module):
        def forward(self, x):
            with region.fused_kernel(
                kernel=lambda: _unary_kernel,
                name="launch",
                signature=(
                    {"x": "*fp16", "n": "i32", "y": "*fp32"}
                    if invalid == "dtype"
                    else None
                ),
                constexprs={} if invalid == "constexpr" else {"BLOCK": BLOCK},
                grid=None if invalid == "grid" else _grid,
                extra_args_fn=None if invalid == "extras" else _extras,
            ):
                y = torch.relu(x + 0.25)
            return y

    error = {
        "dtype": "signature parameter",
        "extras": "no extra_args_fn",
        "constexpr": "missing constexpr values",
        "grid": "requires a grid callback",
    }[invalid]
    with pytest.raises((RegionError, ValueError), match=error) as caught:
        _compile(InvalidLaunch().eval(), [torch.randn(3, 17, device="cuda")])
    # Name the user's region, not only the generated plugin operator.
    caught.match("'launch#0'")
