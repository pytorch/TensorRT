# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

"""Place whole submodules in regions with ``regions=`` rules, ahead of time."""

import importlib.util
import re
import sys

import pytest
import torch
import torch_tensorrt
from torch_tensorrt import region
from torch_tensorrt._compile import _trace_with_regions
from torch_tensorrt.dynamo._compiler import _copy_program_graph
from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
    DYNAMO_ATEN_CONVERTERS,
    ConverterSupport,
)
from torch_tensorrt.dynamo.lowering._buffer_lifting import erase_export_guards
from torch_tensorrt.dynamo.region_compilation import (
    audit_region_placement,
    check_decomposed_regions,
    get_region_records,
    has_region_markers,
    materialize_regions,
    normalize_region_scopes,
    select_exported_regions,
)
from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
from torch_tensorrt.region import (
    ExecuteInTorch,
    FusedKernel,
    FusedOp,
    RegionCaptureError,
    RegionError,
)

# Use test-level skips: collection skips omit the JUnit ``type`` attribute and
# cannot be consumed by the CI results reporter on Windows and TensorRT RTX.
try:
    import tensorrt.plugin as trtp
    import triton
    import triton.language as tl
except ImportError:
    triton = None

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)
requires_cuda_qdp = pytest.mark.skipif(
    triton is None
    or not torch.cuda.is_available()
    or not torch_tensorrt.ENABLED_FEATURES.qdp_plugin,
    reason="CUDA, Triton and TensorRT QDP plugin support are required",
)
BLOCK = 128
EPS = 1e-6
_calls = []


# The operators record each call. plus_hundred deliberately differs from every
# module it replaces; the others compute what their module computes, and their
# results change when their arguments are bound in another order.
@torch.library.custom_op("ttrt_region_rules_test::plus_hundred", mutates_args=())
def _plus_hundred(x: torch.Tensor) -> torch.Tensor:
    _calls.append("plus_hundred")
    return x + 100


@_plus_hundred.register_fake
def _plus_hundred_fake(x):
    return torch.empty_like(x)


@torch.library.custom_op("ttrt_region_rules_test::weighted_difference", mutates_args=())
def _weighted_difference(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    _calls.append("weighted_difference")
    return first - 2 * second


@_weighted_difference.register_fake
def _weighted_difference_fake(first, second):
    return torch.empty_like(first)


@torch.library.custom_op("ttrt_region_rules_test::scale_shift", mutates_args=())
def _scale_shift(
    x: torch.Tensor, weight: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    _calls.append("scale_shift")
    return x * weight + shift


@_scale_shift.register_fake
def _scale_shift_fake(x, weight, shift):
    return torch.empty_like(x)


@torch.library.custom_op("ttrt_region_rules_test::affine", mutates_args=())
def _affine(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    _calls.append("affine")
    return x @ weight.T + bias


@_affine.register_fake
def _affine_fake(x, weight, bias):
    return x.new_empty(*x.shape[:-1], weight.shape[0])


@torch.library.custom_op("ttrt_region_rules_test::halves", mutates_args=())
def _halves(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _calls.append("halves")
    return x.clamp(min=0), x.clamp(max=0)


@_halves.register_fake
def _halves_fake(x):
    return torch.empty_like(x), torch.empty_like(x)


def _two_halves_fake(x):
    return tuple(x.new_empty(x.shape[0], x.shape[1] // 2) for _ in range(2))


@torch.library.custom_op("ttrt_region_rules_test::chunks", mutates_args=())
def _chunks(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _calls.append("chunks")
    low, high = x.chunk(2, dim=-1)
    return low.clone(), high.clone()


_chunks.register_fake(_two_halves_fake)


@torch.library.custom_op("ttrt_region_rules_test::doubled_chunks", mutates_args=())
def _doubled_chunks(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _calls.append("doubled_chunks")
    low, high = (x * 2).chunk(2, dim=-1)
    return low.clone(), high.clone()


_doubled_chunks.register_fake(_two_halves_fake)

# Operators that a rule must refuse when it is created.
_invalid = torch.library.Library("ttrt_region_rules_invalid", "DEF")
_invalid.define("scalar(Tensor x, int count) -> Tensor")
_invalid.define("alias(Tensor(a) x) -> Tensor(a)")
_invalid.define("mutate(Tensor(a!) x) -> Tensor")


if triton is not None:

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

    @triton.jit
    def _weighted_difference_kernel(first, second, n, result, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lhs = tl.load(first + offsets, offsets < n, other=0.0)
        rhs = tl.load(second + offsets, offsets < n, other=0.0)
        tl.store(result + offsets, lhs - 2.0 * rhs, offsets < n)

    @triton.jit
    def _halves_kernel(x, n, high, low, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(x + offsets, offsets < n, other=0.0)
        tl.store(high + offsets, tl.where(values > 0, values, 0.0), offsets < n)
        tl.store(low + offsets, tl.where(values < 0, values, 0.0), offsets < n)

    @triton.jit
    def _rms_norm_kernel(x, weight, cols, y, BLOCK: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        values = tl.load(x + row * cols + offsets, offsets < cols, other=0.0)
        scale = tl.rsqrt(tl.sum(values * values, 0) / cols + EPS)
        gains = tl.load(weight + offsets, offsets < cols, other=0.0)
        tl.store(y + row * cols + offsets, gains * values * scale, offsets < cols)


def _grid(inputs, outputs):
    return (trtp.cdiv(inputs[0].shape_expr.numel(), BLOCK),)


def _extras(inputs, outputs):
    return [trtp.SymInt32(inputs[0].shape_expr.numel())]


def _kernel_rule(kernel, **overrides):
    options = dict(constexprs={"BLOCK": BLOCK}, grid=_grid, extra_args_fn=_extras)
    options.update(overrides)
    return FusedKernel(kernel, **options)


class Activation(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x)


class SmoothActivation(Activation):
    def forward(self, x):
        return torch.tanh(x)


class Scale(torch.nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 2.0, width))
        self.register_buffer("shift", torch.linspace(-1.0, 1.0, width))

    def forward(self, x):
        return x * self.weight + self.shift


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.act = Activation()
        self.scale = Scale()

    def forward(self, x):
        return self.scale(self.act(x) + 1)


class Stack(torch.nn.Module):
    """Blocks in a ModuleList, a module that runs no operations and a Sequential."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(), Block()])
        self.skip = torch.nn.Identity()
        self.head = torch.nn.Sequential(torch.nn.Linear(8, 8), SmoothActivation())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x - 0.5)
        return self.head(self.skip(x)) * 2


class Sandwich(torch.nn.Module):
    """Two modules, each between operations that TensorRT converts."""

    def __init__(self, width=8):
        super().__init__()
        self.act = Activation()
        self.scale = Scale(width)

    def forward(self, x):
        x = self.act(x + 1)
        x = self.scale(x * 3)
        return x - 2


class WeightedDifference(torch.nn.Module):
    def forward(self, first, second, factor=2.0):
        # The product reads second before the sum reads first.
        return second * -factor + first


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x):
        return self.linear(x)


class Wrapped(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wrapper = Projection()

    def forward(self, x):
        return self.wrapper(x + 1) * 2


class Annotated(torch.nn.Module):
    """One scope written in forward between modules that rules can select."""

    def __init__(self):
        super().__init__()
        self.act = Activation()
        self.difference = WeightedDifference()
        self.scale = Scale()

    def forward(self, x):
        x = self.act(x + 1)
        with region.execute_in_torch(name="written"):
            y = torch.cos(x) * 3
        return self.scale(self.difference(x, second=y)) - 1


class Around(torch.nn.Module):
    """Operations before and after one module."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x + 1) * 2


class InPlaceBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)
        self.act = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.linear(x))


class HalfActivation(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x) * torch.tensor(0.5)


def _materialize(program, rules=None):
    """Select and capture regions as dynamo.compile does, without building engines."""
    program = _copy_program_graph(program)
    if rules:
        select_exported_regions(program, rules)
    for entry in program.module_call_graph:
        if entry.fqn:
            entry.signature = None
    program = normalize_region_scopes(program)
    captured = program.graph_module
    program = program.run_decompositions()
    check_decomposed_regions(captured, program.graph_module)
    graph = materialize_regions(program.module(), captured)
    erase_export_guards(graph)
    graph.graph.lint()
    graph.recompile()
    return graph


def _trace(model, rules, *inputs, strict=False):
    """Trace a model as torch_tensorrt.compile(model, regions=rules) does."""
    options = {"regions": rules, "strict": strict, "device": inputs[0].device}
    return _trace_with_regions(model, list(inputs), {}, options)


SOURCES = ["program", "strict program", "model", "strict model"]


def _capture(source, model, rules, *inputs, preserve=()):
    """Capture rules on a program exported from the model, or on the model itself."""
    strict = source.startswith("strict")
    if source.endswith("model"):
        return _materialize(*_trace(model, rules, *inputs, strict=strict))
    program = torch.export.export(
        model, inputs, strict=strict, preserve_module_call_signature=preserve
    )
    return _materialize(program, rules)


def _compile(model_or_program, inputs, **options):
    return torch_tensorrt.compile(
        model_or_program, inputs=list(inputs), ir="dynamo", min_block_size=1, **options
    )


def _summary(graph):
    return [
        (record.id, record.backend, record.route, record.operator_key)
        for record in get_region_records(graph)
    ]


def _names(graph):
    return [record.name for record in get_region_records(graph)]


def _operations(module):
    return [
        node.target._schema.name.split("::")[-1]
        for node in module.graph.nodes
        if isinstance(node.target, torch._ops.OpOverload)
    ]


def _bodies(graph):
    """The operations each region runs, in program order."""
    return [
        _operations(graph.get_submodule(record.child_target))
        for record in get_region_records(graph)
    ]


def _compiled_body(compiled, record):
    """The operations of a region that a compiled model keeps in PyTorch."""
    owner = compiled.get_submodule(record.owner)
    return _operations(owner.get_submodule(record.child_target))


def _assert_compiled_close(actual, expected):
    # TensorRT may merge float32 arithmetic. The operators that differ from
    # their modules on purpose differ by 100.
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def _engines(compiled):
    return [m for m in compiled.modules() if isinstance(m, TorchTensorRTModule)]


def _assert_outside_engines(compiled, records):
    """The regions that stay in PyTorch are called once, outside every engine."""
    audit_region_placement(compiled, get_region_records(compiled))
    for record in records:
        assert record.route == "torch"
        assert record.owner is not None
        assert not record.owner.startswith("_run_on_acc")


def _assert_inside_engines(compiled, records):
    """Each kernel region is one plugin layer of an engine, called nowhere else."""
    audit_region_placement(compiled, get_region_records(compiled))
    for record in records:
        assert record.route == "plugin"
        assert record.owner.startswith("_run_on_acc")
        engine = compiled.get_submodule(record.owner)
        assert record.id in engine._torch_tensorrt_plugin_regions
        assert str(record.plugin_op) in engine.get_layer_info()
    for module in compiled.modules():
        if isinstance(module, torch.fx.GraphModule):
            assert not any(
                node.target == record.plugin_op
                for node in module.graph.nodes
                for record in records
            )


def test_class_lookup_does_not_import_the_module_a_program_names(tmp_path, monkeypatch):
    # A module that could be imported and holds a class of the recorded name.
    name = "region_rules_module_nobody_imported"
    (tmp_path / f"{name}.py").write_text(
        "import torch\n\n\nclass Activation(torch.nn.Module):\n    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    x = torch.ones(2, 8)
    program = torch.export.export(Sandwich().eval(), (x,))
    # Make the program name that class for one of its modules.
    for node in program.graph.nodes:
        stack = node.meta.get("nn_module_stack")
        if stack:
            node.meta["nn_module_stack"] = {
                key: (path, f"{name}.Activation" if path == "act" else kind)
                for key, (path, kind) in stack.items()
            }
    with pytest.raises(RegionCaptureError, match="matched no module call"):
        _materialize(program, {Activation: ExecuteInTorch()})
    assert name not in sys.modules
    # Once the module is loaded, the class is found by the recorded name.
    spec = importlib.util.spec_from_file_location(name, tmp_path / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    graph = _materialize(program, {module.Activation: ExecuteInTorch()})
    assert _names(graph) == ["act"]
    assert _bodies(graph) == [["relu"]]


@pytest.mark.parametrize(
    "selector, container",
    [
        ("layers", "'layers'"),
        ("skip", None),
        (torch.nn.ModuleList, "torch.nn.modules.container.ModuleList"),
        (torch.nn.Identity, None),
    ],
    ids=["module list", "identity", "module list class", "identity class"],
)
def test_rule_that_selects_only_modules_without_operations_is_rejected(
    selector, container
):
    # A ModuleList is never called, and an Identity runs no operations.
    no_call = (
        "matched no module call in the traced program; its modules include "
        "'layers.0', 'layers.0.act'.* A container such as a ModuleList is never "
        "called: select its children"
    )
    for source in SOURCES:
        message = no_call
        if container and source.endswith("model"):
            # The model shows that the rule selected nothing but containers.
            message = "^" + re.escape(
                f"Region rule {container} selects only containers that are never "
                "called ('layers'); select their children, for example 'layers.*'"
            )
        with pytest.raises(RegionCaptureError, match=message + "$"):
            _capture(
                source, Stack().eval(), {selector: ExecuteInTorch()}, torch.ones(2, 8)
            )


@requires_cuda
@pytest.mark.parametrize(
    "entry", ["model", "model, module object", "program", "dynamo program"]
)
def test_execute_in_torch_rule_keeps_the_module_between_engines(entry):
    x = torch.randn(2, 8, device="cuda")
    model = Sandwich().cuda().eval()
    rules = {"act": ExecuteInTorch()}
    with torch.no_grad():
        if entry == "model":
            compiled = _compile(model, [x], regions=rules)
        elif entry == "model, module object":
            compiled = _compile(model, [x], regions={model.act: ExecuteInTorch()})
        elif entry == "program":
            compiled = _compile(torch.export.export(model, (x,)), [x], regions=rules)
        else:
            compiled = torch_tensorrt.dynamo.compile(
                torch.export.export(model, (x,)),
                inputs=[x],
                min_block_size=1,
                regions=rules,
            )
        # The activation splits what would otherwise be one engine.
        assert len(_engines(compiled)) == 2
        (record,) = get_region_records(compiled)
        assert (record.id, record.backend) == ("act#0", "eager")
        _assert_outside_engines(compiled, [record])
        assert _compiled_body(compiled, record) == ["relu"]
        _assert_compiled_close(compiled(x), model(x))
        if entry == "model":
            assert len(_engines(_compile(model, [x]))) == 1


@requires_cuda
@pytest.mark.parametrize("entry", ["model", "program"])
def test_fused_op_rule_runs_the_operator_between_engines(entry, monkeypatch):
    def unexpected_converter(*args, **kwargs):
        raise AssertionError("The rule's operator was incorrectly sent to TensorRT")

    monkeypatch.setitem(
        DYNAMO_ATEN_CONVERTERS,
        torch.ops.ttrt_region_rules_test.plus_hundred.default,
        [ConverterSupport(unexpected_converter)],
    )
    x = torch.randn(2, 8, device="cuda")
    model = Sandwich().cuda().eval()
    source = model if entry == "model" else torch.export.export(model, (x,))
    with torch.no_grad():
        compiled = _compile(source, [x], regions={Activation: FusedOp(_plus_hundred)})
        assert len(_engines(compiled)) == 2
        (record,) = get_region_records(compiled)
        assert record.operator_key == "ttrt_region_rules_test::plus_hundred.default"
        _assert_outside_engines(compiled, [record])
        _calls.clear()
        # The operator's result replaces the module's.
        _assert_compiled_close(compiled(x), model.scale((x + 1 + 100) * 3) - 2)
        assert _calls == ["plus_hundred"]


class BiasedActivation(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(3, 17))

    def forward(self, x):
        return torch.relu(x.float() + self.bias)


class KernelModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.biased = BiasedActivation()
        self.difference = WeightedDifference()

    def forward(self, x):
        hidden = x * 2
        # hidden is read again after the first module's no-op cast returned it.
        y = self.biased(hidden)
        return self.difference(y, factor=1.0, second=hidden + 1) - 1


@requires_cuda_qdp
@pytest.mark.parametrize("entry", ["model", "program"])
def test_fused_kernel_rules_run_as_plugins_in_an_engine(entry):
    x = torch.randn(3, 17, device="cuda")
    model = KernelModel().cuda().eval()
    rules = {
        "biased": _kernel_rule(lambda: _bias_kernel, inputs=[0, "bias"]),
        "difference": _kernel_rule(
            lambda: _subtract_kernel, inputs=[0, 1], name="subtract"
        ),
    }
    with torch.no_grad():
        if entry == "model":
            source = model
        else:
            source = torch.export.export(
                model, (x,), preserve_module_call_signature=("difference",)
            )
        compiled = _compile(source, [x], regions=rules)
        records = get_region_records(compiled)
        assert [record.id for record in records] == ["biased#0", "subtract#1"]
        _assert_inside_engines(compiled, records)
        _assert_compiled_close(compiled(x), model(x))
        other = torch.randn_like(x)
        _assert_compiled_close(compiled(other), model(other))
        # The kernels take their arguments in the order the rules list them.
        bias, subtract = (record.plugin_op for record in records)
        torch.testing.assert_close(
            bias(x * 2, model.biased.bias), torch.relu(x * 2 + model.biased.bias)
        )
        torch.testing.assert_close(subtract(x, other), x - other)


@pytest.mark.parametrize(
    "make, error, message",
    [
        (lambda: ExecuteInTorch(backend="unknown"), ValueError, "backend"),
        (lambda: ExecuteInTorch(backend=3), TypeError, "backend must be a string"),
        (lambda: ExecuteInTorch(name=3), TypeError, "name must be a string or None"),
        (
            lambda: FusedOp("ttrt_region_rules_test::plus_hundred"),
            TypeError,
            "custom_op function or torch.ops",
        ),
        # A built-in operator is not a replacement the caller wrote.
        (
            lambda: FusedOp(torch.ops.aten.relu),
            TypeError,
            "fused_op requires a registered torch custom operator",
        ),
        (
            lambda: FusedOp(torch.ops.aten.relu.default),
            TypeError,
            "fused_op requires a registered torch custom operator",
        ),
        (
            lambda: FusedOp(torch.ops.ttrt_region_rules_invalid.mutate),
            RegionCaptureError,
            "fused_op does not support a mutating operator schema",
        ),
        (
            lambda: FusedOp(torch.ops.ttrt_region_rules_invalid.alias.default),
            RegionCaptureError,
            "fused_op does not support an aliasing operator schema",
        ),
        (
            lambda: FusedOp(torch.ops.ttrt_region_rules_invalid.scalar),
            RegionCaptureError,
            "fused_op requires positional Tensor inputs and Tensor outputs",
        ),
        (lambda: FusedOp(_plus_hundred, inputs="weight"), TypeError, "tuple or list"),
        (lambda: FusedOp(_plus_hundred, inputs=[0.5]), TypeError, "positions"),
        (lambda: FusedOp(_plus_hundred, inputs=[True]), TypeError, "positions"),
        (lambda: FusedOp(_plus_hundred, inputs=[-1]), ValueError, "negative"),
        (lambda: FusedOp(_plus_hundred, name=3), TypeError, "name must be a string"),
        (
            lambda: FusedKernel(_plus_hundred),
            TypeError,
            "kernel=lambda: my_kernel; got CustomOpDef",
        ),
        (
            lambda: FusedKernel(lambda: None, grid=3),
            TypeError,
            "grid must be a function or functools.partial; got int",
        ),
        (
            lambda: FusedKernel(lambda: None, inputs=[None]),
            TypeError,
            "FusedKernel inputs must be a tuple or list",
        ),
    ],
)
def test_rule_arguments_are_checked_when_the_rule_is_created(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_parameter_name_is_not_looked_up_in_a_child_of_the_selected_module():
    # Only a tied weight, which lies outside the selected module, is found
    # under another module's name: the wrapper has no weight of its own.
    rules = {"wrapper": FusedOp(_affine, inputs=[0, "weight", "bias"])}
    for source in SOURCES:
        with pytest.raises(
            RegionCaptureError,
            match="Region rule 'wrapper' at 'wrapper': cannot find the parameter "
            r"or buffer 'weight'; the module reads .*linear\.weight.*linear\.bias",
        ):
            _capture(source, Wrapped().eval(), rules, torch.ones(2, 8))


class SameTensorTwice(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.difference = WeightedDifference()

    def forward(self, x):
        y = x + 1
        return self.difference(y, y) * 2


@requires_cuda_qdp
def test_kernel_takes_one_tensor_passed_twice_as_two_arguments():
    x = torch.randn(3, 17, device="cuda")
    model = SameTensorTwice().cuda().eval()
    rules = {
        "difference": _kernel_rule(lambda: _weighted_difference_kernel, inputs=[0, 1])
    }
    with torch.no_grad():
        compiled = _compile(model, [x], regions=rules)
        (record,) = get_region_records(compiled)
        assert len(record.input_names) == 2
        _assert_inside_engines(compiled, [record])
        assert len(_engines(compiled)) == 1
        # first - 2 * second, with the one tensor as both.
        _assert_compiled_close(compiled(x), -(x + 1) * 2)
        _assert_compiled_close(compiled(x), model(x))


class Halves(torch.nn.Module):
    def forward(self, x):
        # The second result is computed first.
        low = x.clamp(max=0)
        high = x.clamp(min=0)
        return high, low


class HalvesCaller(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.halves = Halves()

    def forward(self, x):
        high, low = self.halves(x + 0.1)
        return high * 2 - low * 3


def test_fused_op_rule_outputs_follow_the_order_the_module_returns():
    x = torch.randn(2, 8)
    model = HalvesCaller().eval()
    rules = {"halves": FusedOp(_halves)}
    key = "ttrt_region_rules_test::halves.default"
    for source in SOURCES:
        # The model's trace records the call; a program has to be asked to.
        graph = _capture(source, model, rules, x, preserve=("halves",))
        assert _summary(graph) == [("halves#0", "eager", "torch", key)], source
        assert _bodies(graph) == [["halves"]], source
        assert "clamp" not in _operations(graph), source
        _calls.clear()
        # The operator returns (high, low) as the module does.
        torch.testing.assert_close(graph(x), model(x))
        assert _calls == ["halves"], source


@requires_cuda_qdp
@pytest.mark.parametrize("entry", ["model", "program"])
def test_fused_kernel_rule_outputs_follow_the_order_the_module_returns(entry):
    x = torch.randn(3, 17, device="cuda")
    model = HalvesCaller().cuda().eval()
    rules = {"halves": _kernel_rule(lambda: _halves_kernel)}
    with torch.no_grad():
        if entry == "model":
            source = model
        else:
            source = torch.export.export(
                model, (x,), preserve_module_call_signature=("halves",)
            )
        compiled = _compile(source, [x], regions=rules)
        (record,) = get_region_records(compiled)
        assert record.id == "halves#0"
        assert len(record.output_names) == 2
        _assert_inside_engines(compiled, [record])
        assert len(_engines(compiled)) == 1
        # The kernel writes (high, low) in the order the module returns them.
        _assert_compiled_close(compiled(x), model(x))
        other = torch.randn_like(x)
        _assert_compiled_close(compiled(other), model(other))
        if entry == "program":
            with pytest.raises(
                RegionCaptureError,
                match="fused_kernel region 'halves#0': the selected module "
                "returns 2 tensors .* does not record the order it returns them",
            ):
                _compile(torch.export.export(model, (x,)), [x], regions=rules)


class WritesInput(torch.nn.Module):
    def forward(self, x):
        return x.relu_() * 3


class WritesSharedTemporary(torch.nn.Module):
    def forward(self, x):
        y = x * 3
        flat = y.view(-1)
        y.relu_()
        # flat reads the tensor that the activation wrote.
        return y + flat.view(y.shape)


def test_fused_rule_replaces_a_module_that_writes_a_tensor_it_just_created():
    x = torch.randn(2, 8)
    model = Around(InPlaceBlock()).eval()
    rules = {"inner": FusedOp(_affine, inputs=[0, "linear.weight", "linear.bias"])}
    for source in SOURCES:
        graph = _capture(source, model, rules, x)
        assert _bodies(graph) == [["affine"]], source
        _calls.clear()
        # The affine operator stands in for the layer and its activation.
        torch.testing.assert_close(graph(x), model.inner.linear(x + 1) * 2)
        assert _calls == ["affine"], source


@pytest.mark.parametrize(
    "inner",
    [lambda: torch.nn.ReLU(inplace=True), WritesInput, WritesSharedTemporary],
    ids=["in-place activation", "its input", "a tensor that is read elsewhere"],
)
def test_rule_over_a_module_that_writes_a_tensor_others_read_is_rejected(inner):
    for rule in (ExecuteInTorch(), FusedOp(_plus_hundred)):
        for source in SOURCES:
            with pytest.raises(
                RegionCaptureError,
                match="Mutation or effects inside regions are unsupported: "
                "aten.relu_.default in 'inner#0'$",
            ):
                _capture(
                    source, Around(inner()).eval(), {"inner": rule}, torch.ones(2, 8)
                )


@pytest.mark.parametrize(
    "inputs, message",
    [
        ([0], "inputs must list every tensor the module reads; add "),
        (
            None,
            r"the module reads 2 tensors; list them with inputs=\[...\] in the "
            r"order the replacement takes them\. They are: position 0, ",
        ),
    ],
    ids=["position", "omitted"],
)
def test_fused_rule_selects_a_module_that_creates_a_tensor_constant(inputs, message):
    x = torch.randn(2, 8)
    model = Around(HalfActivation()).eval()
    for source in SOURCES:
        # The constant is a tensor the module reads: the rule has to list it,
        # under the name torch.export gave it.
        with pytest.raises(
            RegionCaptureError,
            match="Region rule 'inner' at 'inner': " + message + "'lifted_tensor_0' "
            r"\(a tensor the module creates in forward\)$",
        ):
            _capture(source, model, {"inner": FusedOp(_plus_hundred, inputs=inputs)}, x)
        # An operator that takes the constant gets it where the rule lists it.
        rules = {"inner": FusedOp(_weighted_difference, inputs=[0, "lifted_tensor_0"])}
        graph = _capture(source, model, rules, x)
        assert _bodies(graph) == [["weighted_difference"]], source
        _calls.clear()
        torch.testing.assert_close(graph(x), (x + 1 - 2 * 0.5) * 2)
        assert _calls == ["weighted_difference"], source


@pytest.mark.parametrize("source", SOURCES)
def test_rule_around_a_scope_written_in_forward_is_rejected(source):
    x = torch.randn(2, 8)
    model = Around(Annotated()).eval()
    with pytest.raises(
        RegionCaptureError,
        match="A region rule selects 'inner', whose operations surround "
        "'written', a region written in the model's source; regions cannot nest$",
    ):
        _capture(source, model, {"inner": ExecuteInTorch()}, x)
    # A rule may select a module beside the scope.
    graph = _capture(source, model, {"inner.act": ExecuteInTorch()}, x)
    assert [record.id for record in get_region_records(graph)] == [
        "inner.act#0",
        "written#1",
    ]
    torch.testing.assert_close(graph(x), model(x))


NOT_A_MAPPING = (
    "^regions must map module paths, module classes or modules to region rules, "
    r"such as \{.+\}$"
)


def test_trace_does_not_take_rules():
    # Rules select modules when a model is compiled; a trace would drop them.
    with pytest.raises(ValueError, match="not to torch_tensorrt.dynamo.trace$"):
        torch_tensorrt.dynamo.trace(
            Sandwich().eval(),
            arg_inputs=[torch.ones(2, 8)],
            regions={"act": ExecuteInTorch()},
        )


@requires_cuda
@pytest.mark.parametrize(
    "regions, error, message",
    [
        ([("act", ExecuteInTorch())], TypeError, NOT_A_MAPPING),
        (
            {3: ExecuteInTorch()},
            TypeError,
            "by module class, or by the module itself; got 3$",
        ),
        ({"act": "eager"}, TypeError, "must be ExecuteInTorch, FusedOp or FusedKernel"),
        ({"": ExecuteInTorch()}, ValueError, "cannot select the whole model"),
        (
            {Activation(): ExecuteInTorch()},
            RegionCaptureError,
            "selects a module object, which an exported program does not hold",
        ),
    ],
    ids=["list", "number selector", "string rule", "empty path", "module object"],
)
def test_compiling_a_program_checks_the_rules(regions, error, message):
    x = torch.ones(2, 8, device="cuda")
    program = torch.export.export(Sandwich().cuda().eval(), (x,))
    with pytest.raises(error, match=message):
        torch_tensorrt.dynamo.compile(program, inputs=[x], regions=regions)
    with pytest.raises(error, match=message):
        torch_tensorrt.compile(program, inputs=[x], ir="dynamo", regions=regions)


@requires_cuda
def test_rules_cannot_be_used_where_weights_are_rebuilt_in_place():
    x = torch.randn(2, 8, device="cuda")
    model = Sandwich().cuda().eval()
    rules = {"act": ExecuteInTorch()}
    mutable = torch_tensorrt.MutableTorchTensorRTModule(
        model, min_block_size=1, regions=rules
    )
    with pytest.raises(RegionError, match="incompatible with immutable_weights=False"):
        mutable(x)
    with torch.no_grad():
        compiled = _compile(model, [x], regions=rules)
        with pytest.raises(
            RegionError,
            match="A model compiled with regions cannot be refitted; compile it "
            "again with the new weights$",
        ):
            torch_tensorrt.dynamo.refit_module_weights(
                compiled, torch.export.export(model, (x,)), arg_inputs=[x]
            )
        # The refused refit left the compiled model as it was.
        _assert_compiled_close(compiled(x), model(x))


@requires_cuda
@pytest.mark.parametrize("selector", ["scale", Scale], ids=["path", "class"])
def test_saved_program_without_region_code_compiles_with_rules(tmp_path, selector):
    x = torch.randn(2, 8, device="cuda")
    model = Sandwich().cuda().eval()
    path = tmp_path / "plain.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    program = torch.export.load(path)
    assert not has_region_markers(program.graph_module)
    rules = {
        "act": ExecuteInTorch(),
        selector: FusedOp(_scale_shift, inputs=[0, "weight", "shift"]),
    }
    with torch.no_grad():
        compiled = _compile(program, [x], regions=rules)
        key = "ttrt_region_rules_test::scale_shift.default"
        assert _summary(compiled) == [
            ("act#0", "eager", "torch", ""),
            ("scale#1", "eager", "torch", key),
        ]
        _assert_outside_engines(compiled, get_region_records(compiled))
        # The engines hold what runs before, between and after the two modules.
        assert len(_engines(compiled)) == 3
        _calls.clear()
        _assert_compiled_close(compiled(x), model(x))
        assert _calls == ["scale_shift"]
