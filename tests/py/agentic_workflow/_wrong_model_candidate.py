# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""A source-level rewrite that changes numerics; validation must reject it.

If the evaluator applied ``transform_model`` to the reference instead of a
copy, the reference would change too and validation would wrongly pass.
"""

import torch


def transform_model(model: torch.nn.Module) -> torch.nn.Module:
    with torch.no_grad():
        model.linear.bias.add_(1.0)
    return model
