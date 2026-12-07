"""
.. _quantize_linear_int8_woq:

TorchAO INT8 Weight-Only Quantization (Linear)
==============================================

Quantize an ``nn.Linear`` with TorchAO ``Int8WeightOnlyConfig`` (v2, one
symmetric INT8 scale per output channel). Torch-TensorRT lowers the exported
``dequantize_affine`` to ``IDequantizeLayer``. On a supported TensorRT build,
the GEMM reads INT8 weights and dequantizes them as it loads them. Activations
and matrix multiplication stay BF16; this is not INT8-by-INT8 compute.

Run this example first to check whether your TensorRT build retains the INT8
weight in the engine. This path was validated on an RTX 5090 with a TensorRT
development build that supports INT8 weight-only GEMMs. On the same GPU,
TensorRT 11.5.0 compiled and ran the example but did not retain INT8 weights.
"""

# %%
# Imports
# -------

import sys
from pathlib import Path

_EXAMPLE_DIR = str(Path(__file__).resolve().parent)
if sys.path and Path(sys.path[0]).resolve() == Path(_EXAMPLE_DIR):
    sys.path.pop(0)

import torch
import torch_tensorrt

sys.path.insert(0, _EXAMPLE_DIR)
from int8_utils import int8_weight_count, prepare_int8_weight_only
from utils import exclude_dq_from_constant_folding

# %%
# Quantize, export and compile
# ---------------------------

torch.manual_seed(0)
model = torch.nn.Linear(3072, 4096, device="cuda", dtype=torch.bfloat16).eval()
x = torch.randn(1000, 3072, device="cuda", dtype=torch.bfloat16)
prepare_int8_weight_only(model)

with torch.no_grad(), exclude_dq_from_constant_folding():
    exported = torch.export.export(model, (x,), strict=True)
    assert any(
        node.target == torch.ops.torchao.dequantize_affine.default
        for node in exported.graph.nodes
    ), "Export did not retain weight dequantization"
    with torch_tensorrt.dynamo.Debugger(
        log_level="warning", save_layer_info=True, engine_builder_monitor=False
    ):
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            inputs=[x],
            min_block_size=1,
            require_full_compilation=True,
            immutable_weights=True,
        )
    expected, actual = model(x), compiled(x)

# %%
# Check correctness and engine weight storage
# ------------------------------------------
# Numerical agreement alone does not show whether the engine retained INT8.

torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
count = int8_weight_count(compiled)
if count == 0:
    raise RuntimeError(
        "The engine did not retain INT8 weights. Use a TensorRT build and GPU "
        "with INT8 weight-only GEMM support."
    )

print(f"INT8 weight constants: {count}")
print(
    f"Max abs error versus TorchAO: {(actual.float() - expected.float()).abs().max().item():.6g}"
)
