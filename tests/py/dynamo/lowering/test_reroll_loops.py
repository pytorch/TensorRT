# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_tensorrt
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering import (
    get_decompositions,
    post_lowering,
    pre_export_lowering,
)


class _ProjLoop(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.proj, *args)


def _denoise(steps: int = 4, use_ctx: bool = False) -> nn.Module:
    def body(p, x, ts, ctx=None):
        for i in range(steps):
            h = p(x) * ts[i] + (ctx if use_ctx else 0)
            x = x + 0.1 * torch.tanh(h)
        return x

    return _ProjLoop(body)


def _lower(
    model: nn.Module,
    inputs: tuple,
    *,
    reroll_loops: bool = True,
    dynamic_shapes=None,
    decompose_attention: bool = False,
    **kwargs,
) -> torch.fx.GraphModule:
    settings = CompilationSettings(
        min_block_size=1,
        reroll_loops=reroll_loops,
        decompose_attention=decompose_attention,
        **kwargs,
    )
    ep = pre_export_lowering(
        torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes), settings
    )
    ep = ep.run_decompositions(
        get_decompositions(False, decompose_attention=decompose_attention)
    )
    return post_lowering(ep.module(), settings)


def _scan_nodes(gm: torch.fx.GraphModule):
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.higher_order.scan
    ]


class TestRerollLoops(TestCase):
    def _compile_and_check(
        self,
        model: nn.Module,
        inputs: tuple,
        *,
        expected_scans: int,
        rtol: float = 1e-3,
        atol: float = 1e-3,
        dynamic_shapes=None,
        require_full_compilation: bool = True,
        **compile_kwargs,
    ):
        model = model.eval().cuda()
        lower_keys = {
            "torch_executed_ops",
            "torch_executed_modules",
            "decompose_attention",
        }
        gm = _lower(
            model,
            inputs,
            dynamic_shapes=dynamic_shapes,
            **{k: v for k, v in compile_kwargs.items() if k in lower_keys},
        )
        scans = _scan_nodes(gm)
        self.assertEqual(len(scans), expected_scans, f"Graph:\n{gm.graph}")

        with torch.no_grad():
            ref, fx_out = model(*inputs), gm(*inputs)
        torch.testing.assert_close(fx_out, ref, rtol=1e-5, atol=1e-5)

        ep = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
        trt_mod = torch_tensorrt.dynamo.compile(
            ep,
            list(inputs),
            min_block_size=1,
            reroll_loops=True,
            require_full_compilation=require_full_compilation,
            **compile_kwargs,
        )
        with torch.no_grad():
            trt_out = trt_mod(*inputs)
        torch.testing.assert_close(trt_out, ref, rtol=rtol, atol=atol)
        return gm, scans

    def test_off_by_default(self):
        inputs = (torch.randn(2, 8, device="cuda"), torch.randn(4, 1, device="cuda"))
        self.assertEqual(
            len(
                _scan_nodes(
                    _lower(_denoise(4).eval().cuda(), inputs, reroll_loops=False)
                )
            ),
            0,
        )

    def test_indexed_timesteps_zero_copy(self):
        inputs = (
            torch.randn(4, 8, device="cuda"),
            torch.linspace(1.0, 0.1, 6, device="cuda")[:, None],
            torch.randn(8, device="cuda"),
        )
        gm, scans = self._compile_and_check(_denoise(6, True), inputs, expected_scans=1)
        self.assertEqual(scans[0].args[2][0].op, "placeholder")
        self.assertFalse(
            any(n.startswith("_rerolled_scan_xs") for n, _ in gm.named_buffers())
        )

    def test_sliced_timesteps(self):
        def body(p, x, ts):
            for i in range(5):
                x = x + 0.1 * torch.tanh(p(x) * ts[i : i + 1])
            return x

        inputs = (
            torch.randn(2, 8, device="cuda"),
            torch.linspace(1.0, 0.2, 5, device="cuda")[:, None],
        )
        self._compile_and_check(_ProjLoop(body), inputs, expected_scans=1)

    def test_constant_folded_euler_timesteps(self):
        def body(p, x, ctx):
            for i in range(4):
                t = torch.full((1,), 1.0 - 0.25 * i, device=x.device)
                x = x + 0.25 * torch.tanh(p(x) * t + ctx)
            return x

        inputs = (torch.randn(2, 8, device="cuda"), torch.randn(8, device="cuda"))
        gm, _ = self._compile_and_check(_ProjLoop(body), inputs, expected_scans=1)
        self.assertFalse(
            any(n.startswith("_frozen_param") for n, _ in gm.named_parameters())
        )

    def test_varying_scalar_multipliers(self):
        def body(p, x):
            for s in (0.1, 0.2, 0.3, 0.4, 0.5):
                x = x + s * torch.tanh(p(x))
            return x

        self._compile_and_check(
            _ProjLoop(body), (torch.randn(2, 8, device="cuda"),), expected_scans=1
        )

    def test_pure_carry_without_per_step_input(self):
        def body(p, x):
            for _ in range(5):
                x = torch.tanh(p(x))
            return x

        self._compile_and_check(
            _ProjLoop(body), (torch.randn(3, 8, device="cuda"),), expected_scans=1
        )

    def test_multi_carry_loop(self):
        class TwoCarry(nn.Module):
            def __init__(self):
                super().__init__()
                self.w_h, self.w_c = nn.Linear(8, 8), nn.Linear(8, 8)

            def forward(self, h, c, xs):
                for i in range(5):
                    g = torch.sigmoid(self.w_h(h) + xs[i])
                    c = c * g + torch.tanh(self.w_c(xs[i]))
                    h = torch.tanh(c) * g
                return h, c

        inputs = (
            torch.randn(2, 8, device="cuda"),
            torch.randn(2, 8, device="cuda"),
            torch.randn(5, 2, 8, device="cuda"),
        )
        _, scans = self._compile_and_check(TwoCarry(), inputs, expected_scans=1)
        self.assertEqual(len(scans[0].args[1]), 2)

    def test_stacked_and_mid_step_outputs(self):
        def body(p, x, ts):
            ys, means = [], []
            for i in range(5):
                x = x + 0.1 * torch.tanh(p(x) * ts[i])
                ys.append(x)
                means.append(x.mean(-1))
            return x, torch.stack(means, dim=0), ys[1] + ys[3]

        inputs = (
            torch.randn(3, 8, device="cuda"),
            torch.linspace(1.0, 0.2, 5, device="cuda")[:, None],
        )
        gm, _ = self._compile_and_check(_ProjLoop(body), inputs, expected_scans=1)
        self.assertFalse(
            any(n.target == torch.ops.aten.stack.default for n in gm.graph.nodes)
        )

    def test_prefix_loop_suffix_with_resource_partitioning(self):
        class Whole(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
                self.step, self.head = nn.Linear(16, 16), nn.Linear(16, 4)

            def forward(self, x, cond, ts):
                ctx = self.enc(cond)
                for i in range(6):
                    x = x + 0.1 * torch.tanh(self.step(x) * ts[i] + ctx)
                return self.head(x)

        inputs = (
            torch.randn(2, 16, device="cuda"),
            torch.randn(2, 16, device="cuda"),
            torch.linspace(1.0, 0.1, 6, device="cuda")[:, None],
        )
        self._compile_and_check(
            Whole(), inputs, expected_scans=1, max_partition_size=1 << 20
        )

    def test_sequential_extra_twice_and_perturbed_loops(self):
        def extra_calls(p, x, ts):
            x = F.gelu(p(x))
            for i in range(4):
                x = x + 0.1 * torch.tanh(p(x) * ts[i])
            return F.silu(p(x))

        def twice_per_iter(p, x, ts):
            for i in range(4):
                x = x + 0.1 * torch.tanh(p(torch.relu(p(x) * ts[i])))
            return x

        def mid_perturb(p, x, ts):
            for i in range(6):
                x = x + 0.1 * torch.tanh(p(x) * ts[i])
                if i == 2:
                    x = x * 2.0
            return x

        class TupleBody(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm, self.proj = nn.LayerNorm(8), nn.Linear(8, 16)

            def forward(self, x, ts):
                for i in range(4):
                    a, b = self.proj(self.norm(x)).chunk(2, dim=-1)
                    x = x + 0.1 * (a * torch.sigmoid(b) * ts[i])
                return x

        x = torch.randn(2, 8, device="cuda")
        ts4, ts6 = torch.randn(4, 1, device="cuda"), torch.randn(6, 1, device="cuda")
        for name, mod, ts, exp in (
            ("ExtraCalls", _ProjLoop(extra_calls), ts4, 1),
            ("TwicePerIter", _ProjLoop(twice_per_iter), ts4, 1),
            ("MidPerturb", _ProjLoop(mid_perturb), ts6, 2),
            ("TupleBody", TupleBody(), ts4, 1),
        ):
            with self.subTest(mod=name):
                self._compile_and_check(mod, (x, ts), expected_scans=exp)

    def test_torch_compile_backend(self):
        model = _denoise(5).eval().cuda()
        inputs = (
            torch.randn(2, 8, device="cuda"),
            torch.linspace(1.0, 0.2, 5, device="cuda")[:, None],
        )
        torch._dynamo.reset()
        compiled = torch.compile(
            model,
            backend="torch_tensorrt",
            options={"min_block_size": 1, "reroll_loops": True},
        )
        with (
            self.assertLogs(
                "torch_tensorrt.dynamo.lowering.passes.reroll_loops", level="DEBUG"
            ) as logs,
            torch.no_grad(),
        ):
            out, ref = compiled(*inputs), model(*inputs)
        torch._dynamo.reset()
        self.assertIn("Rerolled 1 unrolled loop(s)", "\n".join(logs.output))
        torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)

    def test_vla_style_multilayer_transformer_denoiser(self):
        def heads(t, h):
            b, s, d = t.shape
            return t.view(b, s, h, d // h).transpose(1, 2)

        class Block(nn.Module):
            def __init__(self, d=32, h=4):
                super().__init__()
                self.h = h
                self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
                self.q, self.k, self.v, self.o = (
                    nn.Linear(d, d, bias=False) for _ in range(4)
                )
                self.gate, self.up, self.down = (
                    nn.Linear(d, d * 2, bias=False),
                    nn.Linear(d, d * 2, bias=False),
                    nn.Linear(d * 2, d, bias=False),
                )

            def forward(self, x, kk, vv, te):
                b, s, d = x.shape
                h = self.n1(x) + te
                q = heads(self.q(h), self.h)
                k = torch.cat([kk, heads(self.k(h), self.h)], 2)
                v = torch.cat([vv, heads(self.v(h), self.h)], 2)
                attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
                x = x + self.o(attn.reshape(b, s, d))
                h2 = self.n2(x)
                return x + self.down(F.silu(self.gate(h2)) * self.up(h2))

        class MiniFlowMatcher(nn.Module):
            def __init__(self, n_layers=3, d=32, h=4, n_steps=10):
                super().__init__()
                self.n_steps, self.h = n_steps, h
                self.pk = nn.ModuleList(
                    [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
                )
                self.pv = nn.ModuleList(
                    [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
                )
                self.time_mlp = nn.Sequential(
                    nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d)
                )
                self.in_proj, self.out_proj = nn.Linear(8, d), nn.Linear(d, 8)
                self.blocks = nn.ModuleList([Block(d, h) for _ in range(n_layers)])

            def forward(self, prefix, noise):
                kvs = [
                    (heads(lk(prefix), self.h), heads(lv(prefix), self.h))
                    for lk, lv in zip(self.pk, self.pv)
                ]
                x, dt = noise, -1.0 / self.n_steps
                for i in range(self.n_steps):
                    te = self.time_mlp(
                        torch.full(
                            (prefix.shape[0], 1, 1), 1.0 + i * dt, device=x.device
                        )
                    )
                    h = self.in_proj(x)
                    for blk, (kk, vv) in zip(self.blocks, kvs):
                        h = blk(h, kk, vv, te)
                    x = x + dt * self.out_proj(h)
                return x

        inputs = (
            torch.randn(1, 12, 32, device="cuda"),
            torch.randn(1, 6, 8, device="cuda"),
        )
        _, scans = self._compile_and_check(
            MiniFlowMatcher(),
            inputs,
            expected_scans=1,
            rtol=1e-2,
            atol=1e-2,
            decompose_attention=True,
            max_partition_size=1 << 20,
        )
        self.assertEqual(scans[0].args[2][0].meta["val"].shape[0], 10)

    def test_negative_cases_stay_unrolled(self):
        class DistinctMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
                self.register_buffer("scale", torch.ones(8))

            def forward(self, x):
                for layer in self.layers:
                    x = x + 0.1 * torch.tanh(layer(x) * self.scale)
                return x

        parallel = _ProjLoop(
            lambda p, xs: torch.stack([torch.tanh(p(xs[i])) for i in range(4)], 0)
        )
        mixed = _ProjLoop(
            lambda p, x: (
                (x := x + torch.tanh(p(x))),
                (x := x + torch.relu(p(x))),
                x + torch.tanh(p(x)),
            )[-1]
        )

        x, ts = torch.randn(4, 8, device="cuda"), torch.randn(4, 1, device="cuda")
        self._compile_and_check(DistinctMLP(), (x,), expected_scans=0)
        self._compile_and_check(
            parallel, (torch.randn(4, 2, 8, device="cuda"),), expected_scans=0
        )
        self._compile_and_check(mixed, (x,), expected_scans=0)
        self._compile_and_check(
            _denoise(4),
            (x, ts),
            expected_scans=0,
            require_full_compilation=False,
            torch_executed_ops={"torch.ops.aten.tanh.default"},
        )
        batch = torch.export.Dim("batch", min=2, max=8)
        self._compile_and_check(
            _denoise(4), (x, ts), expected_scans=0, dynamic_shapes=(({0: batch}, {}),)
        )


if __name__ == "__main__":
    run_tests()
