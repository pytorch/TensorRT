# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""A deliberately wrong rewrite: relu becomes abs in the exported graph only."""

import torch


def transform_exported_program(ep: torch.export.ExportedProgram):
    for node in ep.graph_module.graph.nodes:
        if node.target == torch.ops.aten.relu.default:
            node.target = torch.ops.aten.abs.default
    ep.graph_module.recompile()
    return ep
