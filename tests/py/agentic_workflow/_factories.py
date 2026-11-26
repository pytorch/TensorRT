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


def make_model(exported: bool = False):
    model = ReluAffine().cuda().eval()
    if exported:
        return torch.export.export(model, (torch.randn(4, 16, device="cuda"),))
    return model


def make_inputs(samples: int = 1):
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [
        InputSample(
            args=(torch.randn(4, 16, device="cuda", generator=generator),),
            sample_id=str(index),
        )
        for index in range(samples)
    ]
