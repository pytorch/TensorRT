"""Export helpers for symmetric per-channel TorchAO INT8 weight-only models."""

import json

import torch
from torchao.quantization import Int8WeightOnlyConfig, dequantize_affine, quantize_
from torchao.quantization.granularity import PerRow
from torchao.quantization.quantize_.workflows import Int8Tensor


class Int8WeightOnlyTensor(Int8Tensor):
    """Expose weight dequantization instead of TorchAO's eager matmul path."""

    def dequantize(self, output_dtype=None):
        return dequantize_affine(
            self.qdata,
            tuple(self.block_size),
            self.scale,
            None,
            torch.int8,
            -128,
            127,
            output_dtype=self.dtype if output_dtype is None else output_dtype,
        )


@Int8WeightOnlyTensor.implements([torch.ops.aten.linear.default])
@Int8WeightOnlyTensor.implements_torch_function([torch.nn.functional.linear])
def _linear(func, types, args, kwargs):
    x, weight = args[:2]
    bias = args[2] if len(args) > 2 else (kwargs or {}).get("bias")
    return torch.nn.functional.linear(x, weight.dequantize(x.dtype), bias)


def prepare_int8_weight_only(model, *, filter_fn=None):
    """Quantize selected linears and keep explicit dequantize_affine in export."""
    quantize_(
        model,
        Int8WeightOnlyConfig(
            version=2, granularity=PerRow(), set_inductor_config=False
        ),
        filter_fn=filter_fn,
    )
    return prepare_int8_for_export(model)


def prepare_int8_for_export(model):
    """Prepare an already-quantized model; reject dynamic and group-wise INT8."""
    weights = [p for p in model.parameters() if isinstance(p, Int8Tensor)]
    if not weights:
        raise ValueError("Expected TorchAO Int8WeightOnlyConfig v2 weights")
    for weight in weights:
        if weight.act_quant_kwargs is not None or tuple(weight.block_size) != (
            1,
            weight.shape[-1],
        ):
            raise ValueError("Expected symmetric per-channel INT8 weight-only weights")
    for weight in weights:
        weight.__class__ = Int8WeightOnlyTensor
        weight.requires_grad_(False)
    return len(weights)


def int8_weight_count(compiled):
    """Count distinct INT8 weight constants, including packed GEMM layouts."""
    return sum(
        len(
            {
                constant["Name"]
                for layer in json.loads(module.get_layer_info())["Layers"]
                for constant in layer.get("Constants", [])
                if constant["Datatype"] == "Int8" and len(constant["Dimensions"]) >= 2
            }
        )
        for module in compiled.modules()
        if hasattr(module, "get_layer_info")
    )
