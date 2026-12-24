import torch
import torch.nn as nn
from parameterized import parameterized
from torch._dynamo.exc import BackendCompilerFailed
from torch._higher_order_ops.scan import scan
from torch.testing._internal.common_utils import run_tests

from .harness import DispatchTestCase


class TestScanConverter(DispatchTestCase):
    @parameterized.expand([("one_step", 1), ("ten_steps", 10)])
    def test_scan_carry_and_stacked_outputs(self, _, length):
        class Accumulate(nn.Module):
            def forward(self, x, xs):
                def step(carry, row):
                    carry = carry * 0.5 + row
                    return carry, carry.sum(-1)

                return scan(step, x, xs)

        self.run_test(
            Accumulate(),
            [torch.randn(2, 4), torch.randn(length, 2, 4)],
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_scan_two_carries(self):
        class TwoCarries(nn.Module):
            def forward(self, a, b, xs):
                def step(carries, row):
                    a, b = carries
                    return (a + row, b * row), a - b

                (a, b), ys = scan(step, (a, b), xs)
                return a, b, ys

        self.run_test(
            TwoCarries(),
            [torch.randn(3, 4), torch.randn(3, 4), torch.rand(5, 3, 4) + 0.5],
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_scan_reads_weights_and_inputs_from_outside(self):
        class Denoise(nn.Module):
            """A carry updated by the same layer once per timestep, as a flow-matching sampler does."""

            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(8, 8)

            def forward(self, x, timesteps, context):
                def step(x_t, t):
                    x_next = x_t + 0.1 * torch.tanh(self.proj(x_t) * t + context)
                    return x_next, x_next.mean(-1)

                return scan(step, x, timesteps)

        self.run_test(
            Denoise(),
            [torch.randn(4, 8), torch.linspace(1, 0.1, 10)[:, None], torch.randn(8)],
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_scan_body_makes_tensors(self):
        class CacheLike(nn.Module):
            """A body that starts a tensor empty and concatenates onto it, as a Hugging Face cache does,
            and reads a tensor it makes: run_decompositions can't functionalize either in a scan body.
            """

            def forward(self, x, keys, xs):
                def step(carry, row):
                    full = torch.cat([torch.tensor([], device=keys.device), keys], -2)
                    scale = torch.tensor([0.5, 2.0], device=keys.device)
                    return carry * scale.sum() * 0.3 + full.sum() * row, ()

                last, _ = scan(step, x, xs)
                return last

        self.run_test(
            CacheLike(),
            [torch.randn(2, 4), torch.randn(3, 4), torch.randn(6, 2, 4)],
            use_dynamo_tracer=True,
            enable_passes=True,
        )

    def test_scan_length_unknown_to_tensorrt(self):
        class Model(nn.Module):
            def forward(self, x):
                # The -1 is 4 in the graph. TensorRT cannot infer it, because torch.compile
                # passes x.shape[1] as an input of its own.
                rows = x.view(2, x.shape[1], -1, 4).mean(1).transpose(0, 1)

                def step(carry, row):
                    return carry * 0.5 + row, ()

                return scan(step, torch.zeros_like(rows[0]), rows)[0]

        model = Model().eval().cuda()
        x, longer = torch.randn(2, 6, 16).cuda(), torch.randn(2, 9, 16).cuda()

        def second_result(**options):
            torch._dynamo.reset()
            options["min_block_size"] = 1
            compiled = torch.compile(model, backend="torch_tensorrt", options=options)
            torch.testing.assert_close(compiled(x), model(x))
            # The second length makes torch.compile build again with a dynamic length.
            return compiled(longer)

        # By default, PyTorch runs the graph.
        torch.testing.assert_close(second_result(), model(longer))
        with self.assertRaisesRegex(BackendCompilerFailed, "length of the scan"):
            second_result(pass_through_build_failures=True)
        ops = {torch.ops.higher_order.scan}  # The error names this way out.
        result = second_result(pass_through_build_failures=True, torch_executed_ops=ops)
        torch.testing.assert_close(result, model(longer))


if __name__ == "__main__":
    run_tests()
