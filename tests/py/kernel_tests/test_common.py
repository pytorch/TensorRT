# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Behavior shared by the compiled-kernel frontends: capability guards and options."""

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch_tensorrt.kernels as ttk
from torch_tensorrt.kernels import _common, _cutile, _register, _triton

from .conftest import (
    assert_ran_in_engine,
    compile_op,
    register_once,
    skip_no_cuda,
    skip_no_cuda_python,
    skip_no_qdp,
)


def _validator(frontend, user_validator=None, shared_mem=0):
    if frontend == "cutile":
        layout = _cutile.validate_cutile_config(
            "test_common::op", {"x": "fp32", "out": "fp32"}, {}, (1, 1)
        )
        return _cutile.make_dtype_capability_validator(
            "test_common::op", layout, user_validator
        )

    layout = _triton.analyze_signature({"x": "*fp32", "out": "*fp32"}, (1, 1))
    artifact = _triton.CompiledTritonArtifact(
        b"ptx", "kernel", 4, shared_mem, SimpleNamespace(arch=90), 90
    )
    return _triton.make_dtype_capability_validator(
        "test_common::op", layout, user_validator, artifact=artifact
    )


@pytest.fixture
def reject_target_check(monkeypatch):
    monkeypatch.setattr(
        _triton,
        "validate_target",
        lambda *args, **kwargs: pytest.fail(
            "Declined conversion checked its GPU target"
        ),
    )


@pytest.mark.parametrize("frontend", ["triton", "cutile"])
def test_frontend_declines_missing_positional_arguments(frontend, reject_target_check):
    node = SimpleNamespace(args=None, meta={"val": torch.empty(1)})

    assert _validator(frontend)(node) is False


@pytest.mark.parametrize("frontend", ["triton", "cutile"])
def test_frontend_user_rejection_precedes_metadata_and_target_checks(
    frontend, reject_target_check, monkeypatch
):
    class UnavailableMetadata:
        @property
        def args(self):
            pytest.fail("Explicitly declined conversion inspected input metadata")

        @property
        def meta(self):
            pytest.fail("Explicitly declined conversion inspected output metadata")

    node = UnavailableMetadata()
    settings = SimpleNamespace(device=SimpleNamespace(gpu_id=2))
    seen = []

    def decline(actual_node, actual_settings):
        seen.append((actual_node, actual_settings))
        return False

    monkeypatch.setattr(
        _common,
        "load_ptx",
        lambda *args: pytest.fail("Declined conversion read the shared memory limit"),
    )
    validate = _validator(frontend, decline, shared_mem=64 * 1024)
    assert validate(node, settings) is False
    assert seen == [(node, settings)]


class _FakeNode:
    """Minimal stand-in for the torch.fx.Node a capability validator receives."""

    def __init__(self, arg_dtypes, out_dtype):
        self.args = [
            SimpleNamespace(
                meta={"val": torch.empty(2, dtype=d)} if d is not None else {}
            )
            for d in arg_dtypes
        ]
        if isinstance(out_dtype, list):
            produced = [
                torch.empty(2, dtype=d) if d is not None else None for d in out_dtype
            ]
        else:
            produced = (
                torch.empty(2, dtype=out_dtype) if out_dtype is not None else None
            )
        self.meta = {"val": produced}


@pytest.mark.parametrize(
    "inputs, output, expected",
    [
        pytest.param([torch.float32], torch.float16, True, id="mixed-dtype-match"),
        pytest.param([torch.float16], torch.float16, False, id="input-dtype"),
        pytest.param([torch.float32], torch.float32, False, id="output-dtype"),
        pytest.param([None], torch.float16, False, id="missing-input-metadata"),
        pytest.param([torch.float32], None, False, id="missing-output-metadata"),
        pytest.param([], torch.float16, False, id="missing-input"),
        pytest.param(
            [torch.float32, torch.float32], torch.float16, False, id="extra-input"
        ),
        pytest.param(
            [torch.float32], [torch.float16, torch.float16], False, id="extra-output"
        ),
    ],
)
def test_dtype_guard(inputs, output, expected):
    validate = _common.make_dtype_capability_validator(
        "test_common::op", "test", [torch.float32], [torch.float16]
    )
    assert validate(_FakeNode(inputs, output)) is expected


@pytest.mark.parametrize("frontend", ["triton", "cutile"])
def test_frontend_dtype_guard(frontend, monkeypatch):
    monkeypatch.setattr(_triton, "validate_target", lambda *a, **k: None)
    validate = _validator(frontend)
    assert validate(_FakeNode([torch.float32], torch.float32)) is True
    assert validate(_FakeNode([torch.float16], torch.float32)) is False
    assert (
        validate(SimpleNamespace(args=_FakeNode([torch.float32], None).args)) is False
    )


@pytest.mark.parametrize("target_tied", [False, True])
def test_hardware_compatible_engines_decline_target_tied_kernels(target_tied):
    seen = []
    validate = _common.make_dtype_capability_validator(
        "test_common::op",
        "kernel",
        [torch.float32],
        [torch.float32],
        target_validator=seen.append if target_tied else None,
    )
    settings = SimpleNamespace(hardware_compatible=True)
    assert validate(_FakeNode([torch.float32], torch.float32), settings) is (
        not target_tied
    )
    assert seen == []


def test_unspecified_target_uses_current_device():
    seen = []
    validate = _common.make_dtype_capability_validator(
        "test_common::op",
        "kernel",
        [torch.float32],
        [torch.float32],
        target_validator=seen.append,
    )
    settings = SimpleNamespace(device=SimpleNamespace(gpu_id=-1))
    assert validate(_FakeNode([torch.float32], torch.float32), settings)
    assert seen == [None]


@skip_no_qdp
@pytest.mark.parametrize(
    "preserve_input_dtype", [False, True], ids=["cast", "preserve"]
)
def test_generated_descriptor_preserves_meta_dtype(preserve_input_dtype):
    import tensorrt as trt
    import tensorrt.plugin as trtp
    from tensorrt.plugin._lib import QDP_REGISTRY
    from torch_tensorrt.dynamo.conversion.plugins._generate_plugin import (
        _generate_plugin,
    )
    from torch_tensorrt.kernels._register import _register_pytorch_op

    op_name = f"ttk_test::descriptor_dtype_{preserve_input_dtype}"

    def meta(x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == (torch.float16 if preserve_input_dtype else torch.float32)
        return (
            torch.empty_like(x)
            if preserve_input_dtype
            else torch.empty_like(x, dtype=torch.float16)
        )

    def register():
        _register_pytorch_op(op_name, meta, None)
        _generate_plugin(op_name)

    register_once(op_name, register)
    shape = trtp.ShapeExprs(1)
    shape[0] = 16
    input_desc = trtp.TensorDesc(
        shape, dtype=trt.float16 if preserve_input_dtype else trt.float32
    )
    (output_desc,) = QDP_REGISTRY[op_name].register_func(input_desc)
    assert output_desc.dtype == trt.float16
    assert output_desc.ndim == input_desc.ndim


@pytest.mark.parametrize("frontend", ["triton_op", "cutile_op", "cutedsl_op"])
def test_alignment_option_is_spelled_the_same_on_every_frontend(frontend):
    """The default assumes only each pointer's element alignment."""
    parameters = inspect.signature(getattr(ttk, frontend)).parameters
    assert parameters["pointer_alignment"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["pointer_alignment"].default is None
    assert "aligned_io" not in parameters


@pytest.mark.parametrize("value", [1, 2, 16, 256])
def test_pointer_alignment_accepts_powers_of_two_up_to_256(value):
    _common.validate_pointer_alignment("ns::op", value, frontend="triton_op")


@pytest.mark.parametrize("value", [0, -16, 3, 24, 512, True, 16.0, "16", None])
def test_pointer_alignment_must_be_a_power_of_two_up_to_256(value):
    with pytest.raises(
        ValueError,
        match=r"cutile_op 'ns::op' pointer_alignment for 'x' must be a power of two "
        r"between 1 and 256 bytes",
    ):
        _common.validate_pointer_alignment(
            "ns::op", value, frontend="cutile_op", pointer="x"
        )


@pytest.mark.parametrize("extra_bytes, accepted", [(0, True), (16, False)])
def test_kernels_above_48_kib_of_shared_memory_are_declined(
    extra_bytes, accepted, caplog
):
    shared_mem = 48 * 1024 + extra_bytes
    validate = _common.make_dtype_capability_validator(
        "test_common::op",
        "kernel",
        [torch.float32],
        [torch.float32],
        shared_mem=shared_mem,
    )
    with caplog.at_level("WARNING", logger=_common.__name__):
        assert validate(_FakeNode([torch.float32], torch.float32)) is accepted
    assert bool(caplog.records) is not accepted
    if not accepted:
        assert "49168 bytes" in caplog.text

    # Without an eager_fn, registration must fail exactly where conversion declines.
    expectation = (
        contextlib.nullcontext()
        if accepted
        else pytest.raises(RuntimeError, match="49168 bytes")
    )
    with expectation:
        _common.require_eager_fn_above_shared_mem_limit(
            "test_common::op", "kernel", shared_mem, None
        )

    caplog.clear()
    with caplog.at_level("INFO", logger=_common.__name__):
        _common.require_eager_fn_above_shared_mem_limit(
            "test_common::op", "kernel", shared_mem, lambda x: x
        )
    assert [r.levelname for r in caplog.records] == ([] if accepted else ["WARNING"])
    assert ("never lowered to TensorRT" in caplog.text) is not accepted


# Adds 1 to each element; the optional static array is the only thing that varies.
_SHARED_MEM_PTX = """
.version 7.0
.target sm_70
.address_size 64
{static_decl}
.visible .entry add_one(.param .u64 x, .param .u64 out)
{{
 .reg .b32 %r<5>; .reg .b64 %rd<6>; .reg .f32 %f<3>;
 ld.param.u64 %rd1, [x]; ld.param.u64 %rd2, [out];
 cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;
 mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
 mad.lo.s32 %r4, %r1, %r2, %r3; mul.wide.s32 %rd3, %r4, 4;
 add.s64 %rd4, %rd1, %rd3; add.s64 %rd5, %rd2, %rd3;
 ld.global.f32 %f1, [%rd4];
 {static_use}
 add.f32 %f2, %f1, 0f3F800000; st.global.f32 [%rd5], %f2;
 ret;
}}
"""


def _shared_mem_ptx(static_bytes):
    return _SHARED_MEM_PTX.format(
        static_decl=(
            f".shared .align 4 .b8 sbuf[{static_bytes}];" if static_bytes else ""
        ),
        static_use="st.volatile.shared.f32 [sbuf], %f1;" if static_bytes else "",
    )


def _register_shared_mem_op(op_name, static_bytes, shared_mem_by_tactic):
    """Keys are tactics, or the types of an autotune on the default tactic."""
    from typing import List, Tuple

    import tensorrt as trt
    import tensorrt.plugin as trtp

    import torch_tensorrt.kernels as ttk

    ptx = _shared_mem_ptx(static_bytes)
    dtypes = {"FP32": trt.float32, "FP16": trt.float16}

    def aot(inputs, outputs, tactic):
        params = trtp.KernelLaunchParams()
        params.grid_x = trtp.cdiv(inputs[0].shape_expr.numel(), 128)
        params.block_x = 128
        key = tactic
        if key not in shared_mem_by_tactic:
            key = next(
                name for name, dtype in dtypes.items() if dtype == inputs[0].dtype
            )
        params.shared_mem = shared_mem_by_tactic[key]
        return params

    ttk.ptx_op(
        op_name,
        ptx.encode(),
        "add_one",
        meta_fn=lambda x: torch.empty_like(x),
        eager_fn=lambda x: x + 1,
        aot_fn=aot,
        schema="(Tensor x) -> Tensor",
    )
    if 0 not in shared_mem_by_tactic:

        @trtp.autotune(op_name)
        def _tactics(
            x: trtp.TensorDesc, outputs: Tuple[trtp.TensorDesc]
        ) -> List[trtp.AutoTuneCombination]:
            names = [name for name in shared_mem_by_tactic if name in dtypes]
            if names:
                combination = "|".join(names)
                return [
                    trtp.AutoTuneCombination(f"{combination}, {combination}", "LINEAR")
                ]
            return [
                trtp.AutoTuneCombination(
                    "FP32, FP32", "LINEAR", list(shared_mem_by_tactic)
                )
            ]


@skip_no_cuda
@skip_no_qdp
@pytest.mark.parametrize(
    "static_bytes, shared_mem_by_tactic, builds, message",
    [
        pytest.param(
            0,
            {0: 48 * 1024 + 16},
            False,
            "needs 49168 bytes of dynamic",
            marks=skip_no_cuda_python,
        ),
        (16 * 1024, {0: 32 * 1024}, True, None),
        pytest.param(
            16 * 1024,
            {0: 32 * 1024 + 16},
            False,
            "at most 32768 bytes",
            marks=skip_no_cuda_python,
        ),
        # With more than 48 KiB of static arrays, a kernel can launch with more.
        pytest.param(64 * 1024, {0: 64 * 1024}, True, None, marks=skip_no_cuda_python),
        # TensorRT can drop a custom tactic that cannot launch and build with another.
        pytest.param(
            0,
            {1: 64 * 1024, 2: 32 * 1024},
            True,
            "If TensorRT uses this launch (tactic 1)",
            marks=skip_no_cuda_python,
        ),
        # Likewise for a type combination the engine does not use.
        pytest.param(
            0,
            {"FP32": 0, "FP16": 64 * 1024},
            True,
            "If TensorRT uses this launch (tactic 0)",
            marks=skip_no_cuda_python,
        ),
    ],
)
def test_aot_launch_shared_memory_limit_at_engine_build(
    static_bytes, shared_mem_by_tactic, builds, message, caplog, monkeypatch
):
    monkeypatch.setattr(_register, "_OVER_LIMIT_TACTICS", set())
    if static_bytes > 48 * 1024:
        err, _ = _common.load_ptx(_shared_mem_ptx(static_bytes), "add_one")
        if int(err):
            pytest.skip("this GPU cannot load more than 48 KiB of static shared memory")
        optin = torch.cuda.get_device_properties().shared_memory_per_block_optin
        if static_bytes + max(shared_mem_by_tactic.values()) > optin:
            pytest.skip("this GPU has too little shared memory for this launch")
    tactics = "_".join(map(str, shared_mem_by_tactic.values()))
    op_name = f"test_common::smem_{static_bytes}_{tactics}"
    register_once(
        op_name,
        lambda: _register_shared_mem_op(op_name, static_bytes, shared_mem_by_tactic),
    )
    x = torch.randn(1024, device="cuda")
    if not builds:
        with pytest.raises(RuntimeError, match="could not build the engine") as error:
            compile_op(op_name, [x])
        assert message in str(error.value)
        return
    with caplog.at_level("WARNING", logger=_register.__name__):
        trt_module = compile_op(op_name, [x])
    assert_ran_in_engine(trt_module, op_name)
    torch.testing.assert_close(trt_module(x), x + 1)
    if message:
        assert message in caplog.text


@skip_no_cuda
@skip_no_cuda_python
def test_opt_in_shared_memory_limit_leaves_out_static_shared_memory():
    error, limit = _common.load_ptx(_shared_mem_ptx(16 * 1024), "add_one", opt_in=True)
    assert int(error) == 0
    block = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert limit == block.shared_memory_per_block_optin - 16 * 1024


def _no_cuda_python(ptx, kernel_name, opt_in=False):
    raise ImportError("no cuda-python")


def _cuda_python_fails(ptx, kernel_name, opt_in=False):
    raise RuntimeError("Function cuModuleLoadData not found")


@pytest.mark.parametrize(
    "load_ptx, shared_mem, warning",
    [
        (_no_cuda_python, 64 * 1024, "cuda-python is not installed"),
        (_cuda_python_fails, 64 * 1024, "cuModuleLoadData not found"),
        (lambda ptx, kernel_name, opt_in: (1, 0), 64 * 1024, "could not load its PTX"),
        (_no_cuda_python, object(), "depends on input shapes"),
    ],
    ids=["no_cuda_python", "cuda_python_error", "driver_error", "shape_dependent"],
)
def test_unchecked_shared_memory_warns_once_per_kernel(
    fresh_shared_mem_limits, monkeypatch, caplog, load_ptx, shared_mem, warning
):
    monkeypatch.setattr(_common, "load_ptx", load_ptx)
    monkeypatch.setattr(_register, "_UNCHECKED_SHARED_MEM_KERNELS", set())
    params = SimpleNamespace(shared_mem=shared_mem)
    with caplog.at_level("WARNING"):
        # Without a limit the build goes on, as it did before the check existed:
        # with more than 48 KiB of static arrays, a kernel can launch with more
        # than 48 KiB on some GPUs. Two kernels that share an entry name each
        # warn once.
        for ptx in ("ptx", "ptx", "other ptx", "other ptx"):
            _register._check_aot_shared_mem("add_one", ptx, params, 0)
    assert len(caplog.records) == 2
    assert warning in caplog.text


def test_unread_shared_memory_limit_is_read_again(fresh_shared_mem_limits, monkeypatch):
    monkeypatch.setattr(_common, "load_ptx", _no_cuda_python)
    assert _common.read_max_shared_mem("ptx", "add_one") is None
    monkeypatch.setattr(_common, "load_ptx", lambda ptx, kernel_name, opt_in: (0, 1000))
    assert _common.read_max_shared_mem("ptx", "add_one") == 1000


def test_shared_memory_limit_is_read_per_gpu(fresh_shared_mem_limits, monkeypatch):
    device = 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(
        _common, "load_ptx", lambda ptx, name, opt_in: (0, 1000 + device)
    )
    assert _common.read_max_shared_mem("ptx", "add_one") == 1000
    device = 1
    assert _common.read_max_shared_mem("ptx", "add_one") == 1001


def test_negative_shared_memory_is_checked_like_an_over_limit_launch(
    monkeypatch, caplog
):
    monkeypatch.setattr(_register, "_OVER_LIMIT_TACTICS", set())
    params = SimpleNamespace(shared_mem=-5)
    with pytest.raises(ValueError, match="negative shared_mem of -5"):
        _register._check_aot_shared_mem("add_one", "ptx", params, 0)
    with caplog.at_level("WARNING", logger=_register.__name__):
        _register._check_aot_shared_mem("add_one", "ptx", params, 1)
    assert "negative shared_mem of -5. If TensorRT uses this launch" in caplog.text


def test_over_limit_custom_tactic_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(_register, "_OVER_LIMIT_TACTICS", set())
    monkeypatch.setattr(_common, "read_max_shared_mem", lambda ptx, name: 16 * 1024)
    params = SimpleNamespace(shared_mem=32 * 1024)
    with caplog.at_level("WARNING", logger=_register.__name__):
        for tactic in (1, 1, 2):
            _register._check_aot_shared_mem("add_one", "ptx", params, tactic)
    assert len(caplog.records) == 2
