# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Model and input factories for the evaluate_candidate tests."""

import torch
from torch_tensorrt.verification import InputSample


class ReluAffine(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x)) * 2.0 + 1.0


def make_model(exported: bool = False, dynamic_batch: bool = False):
    model = ReluAffine().cuda().eval()
    if dynamic_batch:
        return torch.export.export(
            model,
            (torch.randn(4, 16, device="cuda"),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}},
        )
    if exported:
        return torch.export.export(model, (torch.randn(4, 16, device="cuda"),))
    return model


def make_inputs(samples: int = 1, batch: int = 4):
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [
        InputSample(
            args=(torch.randn(batch, 16, device="cuda", generator=generator),),
            sample_id=str(index),
        )
        for index in range(samples)
    ]


class SumOfBatches(torch.nn.Module):
    def forward(self, x, y, z):
        torch._check(z.shape[0] == x.shape[0] + y.shape[0])
        return x + 1, y + 1, z + 1


class MultipleOfThree(torch.nn.Module):
    def forward(self, x):
        torch._check(x.shape[0] % 3 == 0)
        return x + 1


class TwiceBatch(torch.nn.Module):
    def forward(self, x, y):
        return x + 1, y + 1


class Constant(torch.nn.Module):
    def forward(self):
        return torch.arange(4, device="cuda") + 1


def make_input_contract_model(case: str):
    if case == "constant":
        return Constant()
    model_cls = {
        "sum": SumOfBatches,
        "divisible": MultipleOfThree,
        "twice": TwiceBatch,
    }[case]
    sizes = {"sum": (3, 4, 7), "divisible": (6,), "twice": (8, 4)}[case]
    args = make_input_contract_inputs(sizes)
    if case == "twice":
        batch = torch.export.Dim("batch", min=1, max=8)
        shapes = ({0: 2 * batch}, {0: batch})
    else:
        shapes = tuple({0: torch.export.Dim.AUTO} for _ in sizes)
    return torch.export.export(
        model_cls(),
        args,
        dynamic_shapes=shapes,
        prefer_deferred_runtime_asserts_over_guards=case == "divisible",
    )


def make_input_contract_inputs(sizes):
    return tuple(
        torch.arange(n * 4, device="cuda").reshape(n, 4).float() for n in sizes
    )
