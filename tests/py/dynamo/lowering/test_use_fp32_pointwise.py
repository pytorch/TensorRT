# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import io
import operator
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
import torch_tensorrt
from parameterized import parameterized
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata
from torch.utils._python_dispatch import TorchDispatchMode
from torch_tensorrt.dynamo import CompilationSettings, _compiler, refit_module_weights
from torch_tensorrt.dynamo._settings import settings_are_compatible
from torch_tensorrt.dynamo.conversion._conversion import interpret_module_to_result
from torch_tensorrt.dynamo.conversion._TRTInterpreter import TRTInterpreter
from torch_tensorrt.dynamo.lowering import get_decompositions, post_lowering
from torch_tensorrt.dynamo.lowering.passes.use_fp32_pointwise import use_fp32_pointwise
from torch_tensorrt.dynamo.tuning.cache import resolve_partition_tuning_cache_path
from torch_tensorrt.dynamo.tuning.sweeper import (
    _cache_graph,
    _restore_fx_meta,
    _snapshot_fx_meta,
)

ON = CompilationSettings(use_fp32_pointwise=True)
TO_COPY = torch.ops.aten._to_copy.default
LINEAR = torch.ops.aten.linear.default
MATMUL = torch.ops.aten.matmul.default
EXPAND = torch.ops.aten.expand.default
_HAS_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


class Block(torch.nn.Module):
    """A residual add, an RMSNorm and a GELU, optionally with a linear layer between them."""

    def __init__(self, linear: bool) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(256) * 0.1)
        self.linear = torch.nn.Linear(256, 256) if linear else torch.nn.Identity()

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        h = (x.float() + r).to(x.dtype)
        v = h.float().pow(2).mean(-1, keepdim=True)
        n = (h.float() * torch.rsqrt(v + 1e-6)).to(h.dtype) * (1.0 + self.weight)
        return torch.nn.functional.gelu(self.linear(n) * 3.0, approximate="tanh") * h


class Fn(torch.nn.Module):
    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return self.fn(x, r)


class WithBuffer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("cos", torch.randn(256).bfloat16())

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return F.gelu(x * self.cos + r) * 2.0


class WithScale(torch.nn.Module):
    """Reads a float32 buffer, which a loaded graph reads at each use."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn
        self.register_buffer("scale", torch.rand(256))

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return self.fn(x, r, self.scale)


def _masked_attention(x: torch.Tensor) -> torch.Tensor:
    # Loading a saved graph computes the mask into a constant.
    i = torch.arange(x.shape[-2], device=x.device)
    q = x.unsqueeze(1)
    mask = i[None, :] <= i[:, None]
    return F.scaled_dot_product_attention(q, q, q, attn_mask=mask).squeeze(1)


def _attention_scaled_by_position(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    # Loading folds the scale, which shares the mask's arange, into one constant
    # that the where reads twice.
    i = torch.arange(x.shape[-2], device=x.device)
    q = x.unsqueeze(1)
    mask = i[None, :] <= i[:, None]
    scale = (i.to(x.dtype) / 64)[:, None]
    out = F.scaled_dot_product_attention(q, q, q, attn_mask=mask).squeeze(1)
    return torch.where(r > 0, scale, scale) * out


WEIGHT = torch.randn(8, 4).bfloat16()
# X16 and 3 * THIRD are exact in float16 and float32, but round to 1.0 in bfloat16.
X16 = torch.full((4,), 1.0009765625, dtype=torch.float16)
X32 = X16.float()
ONE = torch.ones(4, dtype=torch.bfloat16)
THIRD = torch.full((4,), 1 / 3, dtype=torch.bfloat16)


def _split_by_cumsum(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    a = x * 2.0 + r
    return (torch.cumsum(a, -1) + a).sigmoid() * 3.0


def _normalize_after_cast(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    h = x.half()
    return h * torch.rsqrt((h * h).mean())


def _inputs(device: str, dtype: torch.dtype = torch.bfloat16, shape=(2, 64, 256)):
    return tuple(torch.randn(*shape, device=device, dtype=dtype) for _ in range(2))


def _graph(module: torch.nn.Module, inputs) -> torch.fx.GraphModule:
    program = torch.export.export(module, inputs)
    return program.run_decompositions(get_decompositions()).module()


def _rewritten(module: torch.nn.Module, inputs) -> torch.fx.GraphModule:
    return use_fp32_pointwise(post_lowering(_graph(module, inputs), ON), ON)


def _dtype(node: torch.fx.Node):
    return node.meta["val"].dtype


def _save_and_load(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """gm as tuning's child process gets it, from a plain module as a partition is."""
    gm = torch.fx.GraphModule(gm, gm.graph)
    snapshot = _snapshot_fx_meta(gm)
    buffer = io.BytesIO()
    torch.save(gm, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    _restore_fx_meta(loaded, snapshot)
    return loaded


def _compile(module: torch.nn.Module, inputs, frontend: str, **settings):
    if frontend == "torch_compile":
        torch._dynamo.reset()
        return torch.compile(
            module, backend="tensorrt", dynamic=False, options=settings
        )
    if frontend == "dynamic":
        length = torch.export.Dim("length", min=2, max=128)
        program = torch.export.export(
            module, inputs, dynamic_shapes=({1: length}, {1: length})
        )
        specs = [
            torch_tensorrt.Input(
                min_shape=(x.shape[0], 2, x.shape[2]),
                opt_shape=x.shape,
                max_shape=(x.shape[0], 128, x.shape[2]),
                dtype=x.dtype,
            )
            for x in inputs
        ]
        return torch_tensorrt.dynamo.compile(program, specs, **settings)
    return torch_tensorrt.dynamo.compile(
        torch.export.export(module, inputs), inputs, **settings
    )


def _pytorch_parts(module: torch.nn.Module):
    """Each part of a compiled module, with the ops and dtypes of the parts that run
    in PyTorch."""
    return [
        (
            name,
            (
                [
                    (str(n.target), n.meta["val"].dtype)
                    for n in part.graph.nodes
                    if n.op == "call_function"
                    and isinstance(n.meta.get("val"), torch.Tensor)
                ]
                if isinstance(part, torch.fx.GraphModule)
                else None
            ),
        )
        for name, part in [("", module), *module.named_children()]
    ]


class TestUseFp32Pointwise(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    @parameterized.expand(
        [
            ("setting_off", Block(linear=True), CompilationSettings()),
            (
                "casts_only",
                Fn(lambda x, r: (x.float() + r.float()).to(torch.bfloat16)),
                ON,
            ),
            ("own_output_dtype", Fn(lambda x, r: x.sum(-1, dtype=torch.bfloat16)), ON),
            (
                "exact_ops_only",
                Fn(lambda x, r: torch.relu(x).reshape(2, -1).maximum(r.reshape(2, -1))),
                ON,
            ),
            # No 16-bit value enters this float32 region.
            (
                "float32_round_trip",
                Fn(lambda x, r: (x * 3.0).bfloat16().float() * 2.0),
                ON,
                torch.float32,
            ),
            # Each 16-bit value that enters comes from a rounding the model asks for.
            (
                "chained_float32_round_trips",
                Fn(lambda x, r: (x.bfloat16().float() + r).bfloat16().float() * 2.0),
                ON,
                torch.float32,
            ),
            (
                "chained_round_trips_through_a_clone",
                Fn(
                    lambda x, r: (x.bfloat16().clone().float() + r).bfloat16().float()
                    * 2.0
                ),
                ON,
                torch.float32,
            ),
            # One add of two 16-bit tensors rounds once either way.
            ("lone_tensor_add", Fn(lambda x, r: x + r), ON),
            # So does a mul by a number that bfloat16 holds exactly.
            ("lone_exact_scalar_mul", Fn(lambda x, r: x * 0.125), ON),
            ("add_scalar", Fn(lambda x, r: torch.ops.aten.add.Scalar(x, 0.5)), ON),
            ("mul_scalar", Fn(lambda x, r: torch.ops.aten.mul.Scalar(x, 0.125)), ON),
            ("sub_scalar", Fn(lambda x, r: torch.ops.aten.sub.Scalar(x, 2.0)), ON),
            # The cumsum ends the region, so its bfloat16 result enters it.
            (
                "round_trip_of_an_outside_value",
                Fn(lambda x, r: (x - x.bfloat16().float()) * r.bfloat16().cumsum(-1)),
                ON,
                torch.float32,
            ),
        ]
    )
    def test_leaves_graph_alone(
        self, _, module, settings, dtype=torch.bfloat16
    ) -> None:
        gm = post_lowering(_graph(module.eval().to(dtype), _inputs("cpu", dtype)), ON)
        self.assertEqual(use_fp32_pointwise(gm, settings).code, gm.code)

    @parameterized.expand(
        [
            ("inexact", lambda x, r: x * 0.0883883),
            ("too_many_bits", lambda x, r: x * 257),
            # The clamp rounds its bound, so the region rounds twice.
            ("inexact_clamp_bound", lambda x, r: x.clamp(max=0.3) + r),
        ]
    )
    def test_number_bfloat16_rounds_is_rewritten(self, _, fn) -> None:
        gm = post_lowering(_graph(Fn(fn).eval(), _inputs("cpu")), ON)
        self.assertNotEqual(use_fp32_pointwise(gm, ON).code, gm.code)

    def test_casts_at_region_boundaries(self) -> None:
        gm = _rewritten(Block(linear=True).eval().bfloat16(), _inputs("cpu"))
        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]

        # Only the linear layer and the casts back into it and to the output stay in bfloat16.
        self.assertEqual(
            [n.target for n in nodes if _dtype(n) == torch.bfloat16],
            [TO_COPY, LINEAR, TO_COPY],
        )
        # Each bfloat16 value that enters a region is cast to float32 once.
        sources = [
            n.args[0]
            for n in nodes
            if n.target == TO_COPY
            and _dtype(n) == torch.float32
            and _dtype(n.args[0]) == torch.bfloat16
        ]
        self.assertEqual(
            sorted(s.op if s.op != "call_function" else str(s.target) for s in sources),
            ["aten.linear.default", "get_attr", "placeholder", "placeholder"],
        )

    @parameterized.expand(
        [
            ("direct", lambda x: x.bfloat16(), 8),
            ("split_piece", lambda x: x.bfloat16().split(4, -1)[1], 4),
            ("split_by_sizes_piece", lambda x: x.bfloat16().split([4, 4], -1)[1], 4),
        ]
    )
    def test_only_math_reading_a_cast_between_16_bit_dtypes_stays(
        self, _, cast, width
    ) -> None:
        module = Fn(lambda x, r: ((cast(x) * 3.0 - r) * r).relu() + r)
        inputs = (torch.randn(4, 8).half(), torch.randn(4, width).bfloat16())
        gm = _rewritten(module.eval(), inputs)
        nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target is not operator.getitem
            and isinstance(n.meta["val"], torch.Tensor)
        ]

        # The rest of the chain still moves to float32.
        self.assertEqual(
            [str(n.target) for n in nodes if _dtype(n) == torch.bfloat16],
            ["aten._to_copy.default", "aten.mul.Tensor", "aten._to_copy.default"],
        )

    def test_views_of_outside_values_stay(self) -> None:
        module = Fn(lambda x, r: torch.cat([x, r], -1)[..., ::2] * 0.3)
        gm = _rewritten(module.eval(), _inputs("cpu"))
        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]

        # The cast to float32 comes after the slice, so the concatenation stays in bfloat16.
        self.assertEqual(
            [(str(n.target), _dtype(n)) for n in nodes],
            [
                ("aten.cat.default", torch.bfloat16),
                ("aten.slice.Tensor", torch.bfloat16),
                ("aten._to_copy.default", torch.float32),
                ("aten.mul.Tensor", torch.float32),
                ("aten._to_copy.default", torch.bfloat16),
            ],
        )

    def test_deep_chain_from_an_outside_value(self) -> None:
        # Each concatenation reads the level below twice, so a walk back that visits
        # a node more than once, or recurses per level, does not finish.
        def fn(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            h = x.expand(2, 8)
            for _ in range(400):
                h = torch.cat([h, h], -1)[..., :8]
            return h.bfloat16() * r * 3.0

        inputs = (torch.randn(1, 8), torch.randn(2, 8).bfloat16())
        gm = _rewritten(Fn(fn).eval(), inputs)

        # The cast of the outside value keeps its rounding.
        (cast,) = [
            n
            for n in gm.graph.nodes
            if n.target == TO_COPY and n.args[0].target == torch.ops.aten.slice.Tensor
        ]
        self.assertEqual(_dtype(cast), torch.bfloat16)

    @parameterized.expand(
        [
            ("into_math", lambda h, w: (h + 1.0) * 2.0, torch.float32),
            ("through_a_view", lambda h, w: h.reshape(2, -1) * 2.0, torch.float32),
            ("into_math_and_matmul", lambda h, w: (h @ w) * h, torch.bfloat16),
            ("through_a_cast", lambda h, w: h.float() * 2.0, torch.float32),
            ("through_an_integer_cast", lambda h, w: h.long() + 1, torch.bfloat16),
            (
                "through_a_cast_into_matmul",
                lambda h, w: h.half() @ w.half(),
                torch.bfloat16,
            ),
        ]
    )
    def test_concatenation_with_an_outside_value(self, _, tail, dtype) -> None:
        weight = torch.randn(256, 256, dtype=torch.bfloat16)
        module = Fn(lambda x, r: tail(torch.cat([x, r * 3.0], 1), weight))
        gm = _rewritten(module.eval(), _inputs("cpu"))
        cat = next(n for n in gm.graph.nodes if n.target == torch.ops.aten.cat.default)

        # Into math, r * 3.0 is not rounded before the concatenation. Into a matrix
        # multiply, the outside x is not cast in full.
        self.assertEqual(_dtype(cat), dtype)

    def test_concatenation_into_math_that_stays_in_16_bits(self) -> None:
        # The multiply reads a cast between float16 and bfloat16, so it stays in
        # bfloat16, and the outside x is not cast to float32 and back for it.
        module = Fn(lambda x, r: torch.cat([x, r * 0.3]) * x.half().bfloat16())
        inputs = (torch.randn(1, 8).bfloat16(), torch.randn(1, 8).bfloat16())
        gm = _rewritten(module.eval(), inputs)
        cat = next(n for n in gm.graph.nodes if n.target == torch.ops.aten.cat.default)

        self.assertEqual(_dtype(cat), torch.bfloat16)

    @parameterized.expand(
        [
            # x * r + r is rounded to bfloat16 before .float() widens it for the
            # matrix multiply, as without the setting.
            (
                "widening_cast",
                Fn(lambda x, r: (x * r + r).float() @ WEIGHT.float()),
                torch.bfloat16,
                ["aten._to_copy.default"],
            ),
            # A cast of the float32 cache r does not pull the concatenation it extends
            # into float32.
            (
                "cast_into_a_concatenation",
                Fn(lambda x, r: torch.cat([r.bfloat16(), x * 0.3]) @ WEIGHT),
                torch.float32,
                [
                    "aten._to_copy.default",
                    "aten._to_copy.default",
                    "aten.cat.default",
                    "aten.matmul.default",
                ],
            ),
        ]
    )
    def test_cast_into_a_matrix_multiply_stays(self, _, module, r_dtype, ops) -> None:
        inputs = (torch.randn(4, 8).bfloat16(), torch.randn(4, 8, dtype=r_dtype))
        gm = _rewritten(module.eval(), inputs)
        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]

        self.assertEqual(
            [str(n.target) for n in nodes if _dtype(n) == torch.bfloat16], ops
        )

    def test_product_is_rounded_before_a_region(self) -> None:
        module = Fn(lambda x, r: (x @ r) * 3.0 - 1.0)
        inputs = (torch.randn(4, 8).half(), torch.randn(8, 8).half())
        gm = _rewritten(module.eval(), inputs)
        product = next(n for n in gm.graph.nodes if n.target == MATMUL)

        self.assertEqual(_dtype(product), torch.float16)
        self.assertEqual(
            [(str(u.target), _dtype(u)) for u in product.users],
            [("aten._to_copy.default", torch.float32)],
        )

    @parameterized.expand(
        [
            # x * r + r is cast back to bfloat16 before the expand.
            (
                "into_matmul",
                lambda x, r: (x * r + r)[:, None].expand(4, 2, 8) @ WEIGHT,
            ),
            # A cast to float16 keeps its rounding, so it ends the region too.
            (
                "into_a_float16_cast",
                lambda x, r: (x * r + r)[:, None].expand(4, 2, 8).half() * 3.0,
            ),
            # x is cast to float32 before the expand.
            ("from_outside", lambda x, r: x[:, None].expand(4, 2, 8) * 0.3),
        ]
    )
    def test_casts_land_before_an_expand(self, _, fn) -> None:
        inputs = (torch.randn(4, 8).bfloat16(), torch.randn(4, 8).bfloat16())
        gm = _rewritten(Fn(fn).eval(), inputs)
        expand = next(n for n in gm.graph.nodes if n.target == EXPAND)

        self.assertEqual(expand.args[0].meta["val"].shape, (4, 1, 8))
        self.assertEqual(expand.args[0].target, TO_COPY)
        with torch.no_grad():
            self.assertEqual(gm(*inputs).dtype, fn(*inputs).dtype)

    @parameterized.expand(
        [
            ("view", Fn(lambda x, r: (x + r).reshape(2, -1) * 3.0), (2, 64, 256)),
            (
                "type_as",
                Fn(lambda x, r: ((x + r).float() * 2.0).type_as(x) * 3.0),
                (2, 64, 256),
            ),
            (
                "channels_last_cast",
                Fn(
                    lambda x, r: ((x + r).float() * 2.0).to(
                        torch.bfloat16, memory_format=torch.channels_last
                    )
                    * 3.0
                ),
                (2, 4, 8, 8),
            ),
            (
                "more_pointwise_ops",
                Fn(
                    lambda x, r: F.hardsigmoid(
                        F.leaky_relu(F.elu(torch.expm1(torch.log1p(F.softplus(x + r)))))
                    )
                    * 3.0
                ),
                (2, 64, 256),
            ),
            (
                "round_trip_cast",
                Fn(
                    lambda x, r: ((x.float() * 3.0).bfloat16().float() * 2.0).bfloat16()
                ),
                (2, 64, 256),
            ),
            # The concatenation reads region math, so the cast after it joins.
            (
                "cast_of_a_concatenation",
                Fn(
                    lambda x, r: torch.cat([x.float() * 3.0, r.float()], -1).bfloat16()
                    * 2.0
                ),
                (2, 64, 256),
            ),
            # The add is not rounded before the float32 multiply after it.
            (
                "one_add_then_float32_math",
                Fn(lambda x, r: ((x + r).float() * 3.0).bfloat16()),
                (2, 64, 256),
            ),
        ]
    )
    def test_views_and_casts_inside_a_region(self, _, module, shape) -> None:
        inputs = _inputs("cpu", shape=shape)
        gm = _rewritten(module.eval(), inputs)
        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]

        self.assertEqual(
            [n.target for n in nodes if _dtype(n) == torch.bfloat16], [TO_COPY]
        )
        with torch.no_grad():
            output, expected = gm(*inputs), module(*inputs)
        self.assertEqual(output.stride(), expected.stride())
        torch.testing.assert_close(output, expected)

    @parameterized.expand(
        [
            ("view", lambda v: torch.as_strided(v[1:], (2,), (1,), 1)),
            ("split", lambda v: torch.as_strided(v[1:].split(2)[1], (2,), (1,), 3)),
        ]
    )
    def test_view_whose_memory_is_read_ends_the_region(self, _, read) -> None:
        module = Fn(lambda x, r: read(x * 3.0 + r))
        inputs = (torch.arange(8, dtype=torch.bfloat16), torch.ones(8).bfloat16())
        gm = _rewritten(module.eval(), inputs)

        with torch.no_grad():
            torch.testing.assert_close(gm(*inputs), module(*inputs))

    @parameterized.expand(
        [
            ("mean", Fn(lambda x, r: x * torch.rsqrt((x * x).mean()))),
            ("sum", Fn(lambda x, r: x * torch.rsqrt((x * x).sum() / x.numel()))),
        ]
    )
    def test_whole_tensor_reductions_join(self, _, module) -> None:
        inputs = (torch.full((64, 256), 300.0).half(), torch.zeros(64, 256).half())
        gm = _rewritten(module.eval(), inputs)

        with torch.no_grad():
            torch.testing.assert_close(gm(*inputs), torch.ones_like(inputs[0]))
        # x enters the region through 3 uses, and is cast once.
        x = next(n for n in gm.graph.nodes if n.op == "placeholder")
        self.assertEqual(len([u for u in x.users if u.target == TO_COPY]), 1)

    def test_region_fed_by_a_cast_to_16_bits_joins(self) -> None:
        # The region casts nowhere to 16 bits, so it computes in float32 and x * x
        # does not overflow float16.
        module = Fn(_normalize_after_cast)
        inputs = (torch.full((64, 256), 300.0), torch.zeros(64, 256))
        gm = _rewritten(module.eval(), inputs)

        with torch.no_grad():
            torch.testing.assert_close(
                gm(*inputs), torch.ones(64, 256, dtype=torch.float16)
            )

    def test_split_after_a_rewritten_region_is_not_a_rounding(self) -> None:
        # The first region rounds twice, so a cast back to bfloat16 feeds the split.
        # That cast is not a rounding the model asked for, so the second region is
        # rewritten too.
        def fn(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            p, q = (x * r + 1.0).split(128, -1)
            return (p.float() * q.float()).bfloat16() + 1.0

        gm = _rewritten(Fn(fn).eval(), _inputs("cpu"))

        (output,) = [n for n in gm.graph.nodes if n.op == "output"][0].args[0]
        self.assertEqual(
            (output.target, _dtype(output.args[0])), (TO_COPY, torch.float32)
        )

    # Each attribute that holds a branch is replaced, also when two share one module
    # or one sits in a submodule, and in the graph a tuning child loads.
    @parameterized.expand([("distinct",), ("shared",), ("nested",), ("tuning_child",)])
    def test_cond_branches_join(self, layout) -> None:
        module = Fn(
            lambda x, r: torch.cond(
                r.sum() >= 0,
                lambda x: x * torch.rsqrt((x * x).mean()),
                lambda x: x * torch.rsqrt((x * x).mean()),
                (x,),
            )
        )
        x = torch.full((64, 256), 300.0).half()
        gm = post_lowering(_graph(module.eval(), (x, torch.zeros_like(x))), ON)
        cond = next(
            n for n in gm.graph.nodes if n.target is torch.ops.higher_order.cond
        )
        true, false = cond.args[1:3]
        if layout == "shared":
            setattr(gm, false.target, getattr(gm, true.target))
        elif layout == "nested":
            gm.add_submodule("nested.branch", getattr(gm, true.target))
            true.target = "nested.branch"
            gm.recompile()
        elif layout == "tuning_child":
            gm = _save_and_load(gm)
        gm = use_fp32_pointwise(gm, ON)

        with torch.no_grad():
            for sign in (1.0, -1.0):
                r = torch.full_like(x, sign)
                torch.testing.assert_close(gm(x, r), torch.ones_like(x))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_cond_branches_join_in_the_engine(self) -> None:
        module = Fn(
            lambda x, r: torch.cond(
                r.sum() >= 0,
                lambda x: x * torch.rsqrt((x * x).mean()),
                lambda x: -x * torch.rsqrt((x * x).mean()),
                (x,),
            )
        ).eval()
        x = torch.full((64, 256), 300.0, device="cuda").half()
        inputs = (x, torch.ones_like(x))
        with torch.no_grad():
            trt_module = torch_tensorrt.dynamo.compile(
                torch.export.export(module, inputs),
                inputs,
                use_fp32_pointwise=True,
                min_block_size=1,
            )
            for sign in (1.0, -1.0):
                r = torch.full_like(x, sign)
                torch.testing.assert_close(trt_module(x, r), r)

    @parameterized.expand(
        [
            ("abs", torch.abs, torch.ops.aten.abs.default),
            ("cos", torch.cos, torch.ops.aten.cos.default),
            ("erf", torch.erf, torch.ops.aten.erf.default),
            ("exp", torch.exp, torch.ops.aten.exp.default),
            ("log", torch.log, torch.ops.aten.log.default),
            ("neg", torch.neg, torch.ops.aten.neg.default),
            ("sigmoid", torch.sigmoid, torch.ops.aten.sigmoid.default),
            ("sin", torch.sin, torch.ops.aten.sin.default),
            ("tanh", torch.tanh, torch.ops.aten.tanh.default),
            ("clamp", lambda a: a.clamp(-1.0, 1.0), torch.ops.aten.clamp.default),
            (
                "maximum",
                lambda a: torch.maximum(a, a.sin()),
                torch.ops.aten.maximum.default,
            ),
            (
                "minimum",
                lambda a: torch.minimum(a, a.sin()),
                torch.ops.aten.minimum.default,
            ),
            ("pow", lambda a: a ** a.sin(), torch.ops.aten.pow.Tensor_Tensor),
            (
                "where",
                lambda a: torch.where(a > 0, a, a.sin()),
                torch.ops.aten.where.self,
            ),
            ("amax", lambda a: a.amax(-1, keepdim=True), torch.ops.aten.amax.default),
            ("amin", lambda a: a.amin(-1, keepdim=True), torch.ops.aten.amin.default),
            ("mean", lambda a: a.mean(-1, keepdim=True), torch.ops.aten.mean.dim),
            ("sum", lambda a: a.sum(-1, keepdim=True), torch.ops.aten.sum.dim_IntList),
            ("permute", lambda a: a.permute(1, 0), torch.ops.aten.permute.default),
            ("select", lambda a: a[0], torch.ops.aten.select.int),
            ("squeeze", lambda a: a[None].squeeze(0), torch.ops.aten.squeeze.dim),
            (
                "squeeze_dims",
                lambda a: a[None].squeeze((0,)),
                torch.ops.aten.squeeze.dims,
            ),
        ]
    )
    def test_each_listed_op_joins(self, _, fn, op) -> None:
        module = Fn(lambda x, r: fn(x * 3.0 + r) * 3.0)
        inputs = (torch.randn(4, 8).bfloat16(), torch.randn(4, 8).bfloat16())
        gm = _rewritten(module.eval(), inputs)

        self.assertEqual(
            {_dtype(n) for n in gm.graph.nodes if n.target == op}, {torch.float32}
        )

    @parameterized.expand(
        [
            ("device", {"device": torch.device("meta")}),
            ("layout", {"layout": torch.sparse_coo}),
        ]
    )
    def test_cast_to_another_device_or_layout_stays(self, _, kwargs) -> None:
        # Without the cast, the region is a lone multiply that needs no casts.
        module = Fn(lambda x, r: (x * r).float() * 3.0)
        gm = post_lowering(_graph(module.eval(), _inputs("cpu")), ON)
        cast = next(n for n in gm.graph.nodes if n.target == TO_COPY)
        cast.kwargs = {**cast.kwargs, **kwargs}
        cast.meta["val"] = torch.empty(
            cast.meta["val"].shape, dtype=torch.float32, **kwargs
        )
        gm.recompile()

        self.assertEqual(use_fp32_pointwise(gm, ON).code, gm.code)

    def test_node_without_meta_stays(self) -> None:
        module = Fn(lambda x, r: (x * 2.0).float() + r * 3.0)
        gm = post_lowering(_graph(module.eval(), _inputs("cpu")), ON)
        first, _, scaled = [n for n in gm.graph.nodes if n.op == "call_function"][:3]
        del first.meta["val"]
        gm = use_fp32_pointwise(gm, ON)

        scaled = next(n for n in gm.graph.nodes if n.name == scaled.name)
        self.assertEqual(_dtype(scaled), torch.float32)

    @parameterized.expand(
        [
            ("bfloat16", torch.bfloat16, "export"),
            ("float16", torch.float16, "export"),
            ("dynamic_length", torch.bfloat16, "dynamic"),
            # Weights are engine inputs here, not constants.
            ("torch_compile", torch.bfloat16, "torch_compile"),
        ]
    )
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_rounds_less(self, _, dtype, frontend) -> None:
        if dtype == torch.bfloat16 and not _HAS_BF16:
            self.skipTest("BF16 needs an Ampere or newer GPU")
        model = Block(linear=False).eval().cuda()
        model_16 = copy.deepcopy(model).to(dtype)
        inputs = _inputs("cuda", dtype)
        with torch.no_grad():
            reference = model(*(x.float() for x in inputs))
            errors, engines = [], []
            for enabled in (False, True):
                trt_module = _compile(
                    model_16, inputs, frontend, use_fp32_pointwise=enabled
                )
                output = trt_module(*inputs)
                self.assertEqual(output.dtype, dtype)
                errors.append((output.float() - reference).abs().mean())
                if frontend != "torch_compile":
                    names = dict(trt_module.named_children())
                    engines.append([n for n in names if "_run_on_acc" in n])
        if engines:
            self.assertTrue(engines[0])
            self.assertEqual(engines[0], engines[1])
        self.assertLess(errors[1], errors[0] / 2)

    @parameterized.expand(
        [
            # The pass adds a cast to float32 after the cast to bfloat16.
            ("outside_value", lambda x, y: y * x.bfloat16() * 3.0 - 3.0, X32, ONE),
            (
                "expanded_outside_value",
                lambda x, y: y * torch.cat([x.expand(2), x.expand(2)]).bfloat16() * 3.0
                - 3.0,
                X32[:1],
                ONE,
            ),
            # The pass adds a cast to bfloat16 before the cast to float16.
            ("exit_then_half", lambda x, y: (x * y * 3.0).half() - 1.0, ONE, THIRD),
            # Math after a cast between float16 and bfloat16, through copies or views.
            (
                "copies",
                lambda x, y: x.relu().bfloat16().clone().to(torch.bfloat16, copy=True)
                * 3.0
                - 3.0 * y,
                X16,
                ONE,
            ),
            (
                "views",
                lambda x, y: x.bfloat16().reshape(2, 2).reshape(4) * 3.0 - 3.0 * y,
                X16,
                ONE,
            ),
            (
                "whole_split",
                lambda x, y: x.bfloat16().split(4)[0] * 3.0 - 3.0 * y,
                X16,
                ONE,
            ),
            (
                "through_float32",
                lambda x, y: x.float().bfloat16() * 3.0 - 3.0 * y,
                X16,
                ONE,
            ),
            (
                "views_around_float32",
                lambda x, y: x.reshape(2, 2).float().reshape(4).bfloat16() * 3.0
                - 3.0 * y,
                X16,
                ONE,
            ),
            (
                "copy_in_float32",
                lambda x, y: x.float().clone().bfloat16() * 3.0 - 3.0 * y,
                X16,
                ONE,
            ),
            ("times_one", lambda x, y: x.bfloat16() * 1.0 * 3.0 - 3.0 * y, X16, ONE),
            ("divided_by_one", lambda x, y: x.bfloat16() / 1 * 3.0 - 3.0 * y, X16, ONE),
            (
                "one_tensor_concatenation",
                lambda x, y: torch.cat([x.bfloat16()]) * 3.0 - 3.0 * y,
                X16,
                ONE,
            ),
        ]
    )
    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    def test_kept_roundings_survive_in_the_engine(self, _, fn, x, y) -> None:
        module = Fn(fn).eval()
        inputs = (x.cuda(), y.cuda())
        with torch.no_grad():
            trt_module = torch_tensorrt.dynamo.compile(
                torch.export.export(module, inputs),
                inputs,
                use_fp32_pointwise=True,
                require_full_compilation=True,
                min_block_size=1,
            )
            torch.testing.assert_close(trt_module(*inputs), module(*inputs))

    @parameterized.expand(
        [
            # x * 3.0 is 3.0234375, which rounds to 3.03125 in bfloat16.
            (
                "graph",
                lambda x, r: x * 3.0 - r,
                torch.full((4,), 1.0078125, dtype=torch.bfloat16),
                False,
            ),
            # x * x overflows float16, so only rewritten branches give a finite value.
            (
                "cond_branches",
                lambda x, r: torch.cond(
                    r.sum() >= 0,
                    lambda x: x * x * 0.001,
                    lambda x: -x * x * 0.001,
                    (x,),
                ),
                torch.full((64, 256), 300.0, dtype=torch.float16),
                True,
            ),
        ]
    )
    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    def test_failed_build_falls_back_to_the_original_graph(
        self, _, fn, x, fast_partitioner
    ) -> None:
        module = Fn(fn).eval()
        x = x.cuda()
        r = torch.full_like(x, 3.0)
        torch._dynamo.reset()
        compiled = torch.compile(
            module,
            backend="tensorrt",
            dynamic=False,
            options={
                "use_fp32_pointwise": True,
                "use_distributed_mode_trace": True,
                "use_fast_partitioner": fast_partitioner,
                "min_block_size": 1,
            },
        )
        with mock.patch.object(TRTInterpreter, "run", side_effect=RuntimeError):
            with torch.no_grad():
                output = compiled(x, r)
        torch.testing.assert_close(output, module(x, r), rtol=0, atol=0)

    def test_tuning_child_rewrites_the_graph_it_loads(self) -> None:
        # Loading a saved graph runs the code of each cast on a buffer and keeps the
        # result as a constant, so the child must get the graph before the pass.
        gm = post_lowering(_graph(WithBuffer().eval(), _inputs("cpu")), ON)
        with mock.patch.multiple(
            "torch_tensorrt.dynamo.tuning",
            should_run_tuning=mock.Mock(return_value=True),
            require_global_perf_tuning=mock.DEFAULT,
            validate_tuning_options=mock.DEFAULT,
            tune_subgraph=mock.DEFAULT,
        ) as tuning:
            interpret_module_to_result(gm, [], ON)
        loaded = _save_and_load(tuning["tune_subgraph"].call_args.args[0])
        self.assertIn(
            ("get_attr", torch.float32),
            [
                (n.args[0].op, n.kwargs.get("dtype"))
                for n in use_fp32_pointwise(loaded, ON).graph.nodes
                if n.target == TO_COPY
            ],
        )

    # A loaded graph takes its inputs first, reads a buffer at each use, and folds a
    # mask built from arange into a constant, also in the branch of a torch.cond.
    @parameterized.expand(
        [
            ("node_between_inputs", Fn(lambda x, r: x.float() * r), True),
            (
                "buffer_read_after_an_op",
                WithScale(lambda x, r, scale: F.gelu(x) * scale + r),
                False,
            ),
            (
                "buffer_read_twice",
                WithScale(lambda x, r, scale: x * scale + r * scale),
                False,
            ),
            (
                "buffer_read_twice_by_one_op",
                WithScale(lambda x, r, scale: torch.where(r > 0, scale, scale) * x),
                False,
            ),
            ("folded_constant", Fn(lambda x, r: _masked_attention(x) + r), False),
            (
                "folded_constant_read_twice_by_one_op",
                Fn(_attention_scaled_by_position),
                False,
            ),
            (
                "folded_constant_in_a_branch",
                Fn(
                    lambda x, r: torch.cond(
                        r.sum() >= 0, _masked_attention, lambda x: -x, (x,)
                    )
                ),
                False,
            ),
        ]
    )
    def test_tuning_restores_meta_onto_the_right_nodes(
        self, _, module, node_between_inputs
    ) -> None:
        inputs = _inputs("cpu")
        gm = post_lowering(_graph(module.eval(), inputs), CompilationSettings())
        if node_between_inputs:
            r = [n for n in gm.graph.nodes if n.op == "placeholder"][1]
            next(n for n in gm.graph.nodes if n.target == TO_COPY).append(r)
            gm.recompile()
        loaded = _save_and_load(gm)
        for part in loaded.modules():
            if not isinstance(part, torch.fx.GraphModule):
                continue
            # Running the loaded graph gives the true dtype and shape of each node.
            # A branch takes x.
            ShapeProp(part).propagate(*(inputs if part is loaded else inputs[:1]))
            for n in part.graph.nodes:
                truth = n.meta.get("tensor_meta")
                if n.op in ("placeholder", "call_function") and isinstance(
                    truth, TensorMetadata
                ):
                    self.assertEqual(
                        (_dtype(n), n.meta["val"].shape), (truth.dtype, truth.shape)
                    )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_tuning_child_plans_the_regions_of_a_build(self) -> None:
        # The child gets meta values on the CPU, while the type_as cast names the GPU.
        module = Fn(lambda x, r: (x.float() * 2.0 + r).type_as(x) * 3.0)
        gm = post_lowering(_graph(module.eval(), _inputs("cuda")), ON)

        def ops(g: torch.fx.GraphModule):
            return [
                (n.target, _dtype(n)) for n in g.graph.nodes if n.op == "call_function"
            ]

        build = use_fp32_pointwise(gm, ON)
        self.assertNotEqual(ops(build), ops(gm))
        self.assertEqual(ops(use_fp32_pointwise(_save_and_load(gm), ON)), ops(build))

    def test_tuning_child_copies_no_meta_values(self) -> None:
        # The child's meta values are real tensors, so each copy would fill memory.
        gm = _save_and_load(
            post_lowering(_graph(Block(linear=False).eval(), _inputs("cpu")), ON)
        )

        class Ops(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.ops = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(func)
                return func(*args, **(kwargs or {}))

        with Ops() as ops:
            rewritten = use_fp32_pointwise(gm, ON)
        self.assertNotEqual(rewritten.code, gm.code)
        self.assertNotIn(TO_COPY, ops.ops)

    def test_tuning_cache_is_kept_per_setting(self) -> None:
        # With the setting, a sweep builds other engines, so it must not continue
        # from the trials of a sweep without it.
        gm = post_lowering(_graph(Block(linear=False).eval(), _inputs("cpu")), ON)
        off, on = (
            resolve_partition_tuning_cache_path(
                "tune.jsonl",
                _cache_graph(
                    gm, CompilationSettings(**setting, tuning_cache_file="tune.jsonl")
                ),
            )
            for setting in ({}, {"use_fp32_pointwise": True})
        )
        self.assertEqual(off, resolve_partition_tuning_cache_path("tune.jsonl", gm))
        self.assertNotEqual(on, off)

    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    def test_build_frees_the_frozen_parameters(self) -> None:
        inputs = _inputs("cuda")
        gm = post_lowering(
            _graph(Block(linear=True).eval().cuda().bfloat16(), inputs), ON
        )

        def frozen(module):
            return [a for a in dir(module) if a.startswith("_frozen_param")]

        self.assertTrue(frozen(gm))
        rewritten, held = [], []

        def rewrite(module, settings):
            rewritten.append(use_fp32_pointwise(module, settings))
            return rewritten[-1]

        # The engine is built from a copy that shares the weights of gm, so the
        # release frees them only if both graphs drop them first.
        with (
            mock.patch(
                "torch_tensorrt.dynamo.lowering.passes.use_fp32_pointwise.use_fp32_pointwise",
                rewrite,
            ),
            mock.patch(
                "torch_tensorrt.dynamo.conversion._conversion.release_host_and_device_memory",
                side_effect=lambda: held.append(frozen(gm) + frozen(rewritten[0])),
            ),
        ):
            interpret_module_to_result(
                gm, [torch_tensorrt.Input.from_tensor(x) for x in inputs], ON
            )
        self.assertIsNot(rewritten[0], gm)
        self.assertEqual(held, [[]])

    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit, "Refit feature required"
    )
    def test_cached_engine_is_reused_only_with_the_same_setting(self) -> None:
        inputs = _inputs("cuda")
        module = Block(linear=True).eval().cuda().bfloat16()
        builds = []
        run = TRTInterpreter.run

        def counted_run(interpreter, *args, **kwargs):
            builds.append(interpreter.compilation_settings.use_fp32_pointwise)
            return run(interpreter, *args, **kwargs)

        outputs = []
        with tempfile.TemporaryDirectory() as cache_dir, torch.no_grad():
            with mock.patch.object(TRTInterpreter, "run", counted_run):
                for setting in (True, True, False):
                    trt_module = torch_tensorrt.dynamo.compile(
                        torch.export.export(module, inputs),
                        inputs,
                        use_fp32_pointwise=setting,
                        immutable_weights=False,
                        cache_built_engines=True,
                        reuse_cached_engines=True,
                        engine_cache_dir=cache_dir,
                        min_block_size=1,
                    )
                    outputs.append(trt_module(*inputs))
        # The second compile refits the cached engine from the rewritten graph.
        self.assertEqual(builds, [True, False])
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
        # The setting must be in the cache key, since the key hashes the graph before
        # the pass rewrites it.
        self.assertFalse(settings_are_compatible(CompilationSettings(), ON)[0])

    # The settings are built before any Windows library is needed, so the cross
    # compile row skips the feature check. It checks for x86-64 Linux first, so the
    # platform is patched for Windows runners.
    @parameterized.expand(
        [
            (
                "cross_compile_for_windows",
                _compiler.cross_compile_for_windows.__wrapped__,
            ),
            (
                "serialized_engine",
                _compiler.convert_exported_program_to_serialized_trt_engine,
            ),
        ]
    )
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_other_entry_points_pass_the_setting(self, _, entry) -> None:
        inputs = _inputs("cuda")
        program = torch.export.export(Fn(lambda x, r: x + r), inputs)
        with (
            mock.patch.object(_compiler.platform, "system", return_value="Linux"),
            mock.patch.object(
                _compiler.platform, "architecture", return_value=("64bit", "ELF")
            ),
            mock.patch.object(
                _compiler, "CompilationSettings", side_effect=RuntimeError
            ) as settings,
            self.assertRaises(RuntimeError),
        ):
            entry(program, inputs, use_fp32_pointwise=True)
        self.assertTrue(settings.call_args.kwargs["use_fp32_pointwise"])

    # Without a low precision type, autocast adds no casts.
    @parameterized.expand(
        [
            ("bfloat16", True, True, torch.bfloat16, True),
            ("none", True, True, None, False),
            ("setting_off", False, True, torch.bfloat16, False),
            ("autocast_off", True, False, torch.bfloat16, False),
        ]
    )
    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    def test_warns_with_enable_autocast(
        self, _, setting, autocast, low_precision_type, warns
    ) -> None:
        inputs = _inputs("cuda", torch.float32)
        module = Fn(lambda x, r: (x + r) * 3.0).eval().cuda()
        with mock.patch.object(_compiler.logger, "warning") as warning:
            torch_tensorrt.dynamo.compile(
                torch.export.export(module, inputs),
                inputs,
                use_fp32_pointwise=setting,
                enable_autocast=autocast,
                autocast_low_precision_type=low_precision_type,
                min_block_size=1,
            )
        self.assertEqual(
            any("for little gain" in str(c.args[0]) for c in warning.call_args_list),
            warns,
        )

    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    def test_code_left_to_pytorch_does_not_change(self) -> None:
        module = Fn(_split_by_cumsum).eval().cuda().bfloat16()
        inputs = _inputs("cuda")
        parts, outputs = [], []
        with torch.no_grad():
            for enabled in (False, True):
                trt_module = torch_tensorrt.dynamo.compile(
                    torch.export.export(module, inputs),
                    inputs,
                    use_fp32_pointwise=enabled,
                    torch_executed_ops={"torch.ops.aten.cumsum.default"},
                    use_fast_partitioner=False,
                    min_block_size=1,
                )
                parts.append(_pytorch_parts(trt_module))
                # The second engine checks the dtype the cumsum hands it.
                outputs.append(trt_module(*inputs))
        # x * 2.0 + r feeds both the cumsum, which runs in PyTorch, and the second engine.
        engines = [name for name, _ in parts[1] if name.startswith("_run_on_acc")]
        self.assertEqual(len(engines), 2)
        self.assertEqual(parts[0], parts[1])
        self.assertEqual(outputs[1].dtype, outputs[0].dtype)

    @unittest.skipUnless(_HAS_BF16, "BF16 needs an Ampere or newer GPU")
    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit, "Refit feature required"
    )
    def test_refit(self) -> None:
        inputs = _inputs("cuda")
        programs = [
            torch.export.export(Block(linear=True).eval().cuda().bfloat16(), inputs)
            for _ in range(2)
        ]
        with torch.no_grad():
            trt_module = torch_tensorrt.dynamo.compile(
                programs[0],
                inputs,
                use_fp32_pointwise=True,
                immutable_weights=False,
                min_block_size=1,
            )
            refitted = refit_module_weights(trt_module, programs[1], inputs)
            expected = torch_tensorrt.dynamo.compile(
                programs[1], inputs, use_fp32_pointwise=True, min_block_size=1
            )
            output, reference = refitted(*inputs).float(), expected(*inputs).float()
        # The two engines can pick different kernels, so compare the mean error.
        error = (output - reference).abs().mean() / reference.abs().mean()
        self.assertLess(error, 0.01)


if __name__ == "__main__":
    unittest.main()
