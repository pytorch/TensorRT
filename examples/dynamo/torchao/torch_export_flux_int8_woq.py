"""
.. _torch_export_flux_int8_woq:

Compiling FLUX.1-dev with TorchAO INT8 weight-only quantization
==============================================================

Quantize the FLUX.1-dev transformer's Linear weights with TorchAO
``Int8WeightOnlyConfig`` and compile it with Torch-TensorRT Dynamo. The
text encoders and VAE stay in eager BF16. Run :ref:`quantize_linear_int8_woq`
first to check that your TensorRT build retains INT8 weights.

You need access to ``black-forest-labs/FLUX.1-dev`` on Hugging Face or a local
copy. This example quantizes on CPU before moving the transformer to GPU.
It releases the text encoders after prompt encoding and parks the VAE on
CPU while building the engine.

.. code-block:: bash

    pip install torchao diffusers transformers accelerate sentencepiece protobuf
    python torch_export_flux_int8_woq.py --steps 20
"""

# %%
# Imports
# -------

import argparse
import gc
import sys
from contextlib import nullcontext
from pathlib import Path

_EXAMPLE_DIR = str(Path(__file__).resolve().parent)
if sys.path and Path(sys.path[0]).resolve() == Path(_EXAMPLE_DIR):
    sys.path.pop(0)

import torch
import torch_tensorrt
from diffusers import FluxPipeline
from transformers import CLIPTextModel, T5EncoderModel

sys.path.insert(0, _EXAMPLE_DIR)
from int8_utils import (
    int8_weight_count,
    prepare_int8_for_export,
    prepare_int8_weight_only,
)
from utils import exclude_dq_from_constant_folding

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16


class CompiledTransformer(torch.nn.Module):
    """Expose the attributes Diffusers needs when using a compiled denoiser."""

    device = DEVICE
    dtype = DTYPE
    cache_context = staticmethod(lambda _: nullcontext())

    def __init__(self, compiled, config):
        super().__init__()
        self.compiled = compiled
        self.config = config

    def forward(self, *args, **kwargs):
        return self.compiled(*args, **kwargs)


# %%
# Load and quantize the transformer
# --------------------------------


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument(
        "--prequantized",
        action="store_true",
        help="Load a trusted local TorchAO INT8 FLUX pipeline with a pickled transformer",
    )
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("flux_int8_woq.png"))
    args = parser.parse_args()
    if args.size <= 0 or args.size % 16 or args.steps <= 0:
        parser.error(
            "--size must be a positive multiple of 16 and --steps must be positive"
        )

    if args.prequantized:
        checkpoint = Path(args.model)
        if not checkpoint.is_dir():
            parser.error("--prequantized requires a trusted local pipeline directory")
        # The local TorchAO checkpoint stores Diffusers components as .bin
        # files but can still use safetensors for the text encoders.
        pipe = FluxPipeline.from_pretrained(
            checkpoint,
            text_encoder=CLIPTextModel.from_pretrained(
                checkpoint / "text_encoder", dtype=DTYPE
            ),
            text_encoder_2=T5EncoderModel.from_pretrained(
                checkpoint / "text_encoder_2", dtype=DTYPE
            ),
            torch_dtype=DTYPE,
            use_safetensors=False,
        )
    else:
        pipe = FluxPipeline.from_pretrained(
            args.model, torch_dtype=DTYPE, use_safetensors=True
        )
    pipe.set_progress_bar_config(disable=True)
    if args.prequantized:
        count = prepare_int8_for_export(pipe.transformer)
    else:
        count = prepare_int8_weight_only(pipe.transformer)
    print(f"Prepared {count} TorchAO INT8 weight tensors")

    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        encoder.to(DEVICE)
    prompt, pooled, _ = pipe.encode_prompt(
        prompt="An ornate library with golden light streaming through tall windows.",
        device=DEVICE,
        max_sequence_length=512,
    )
    pipe.text_encoder = pipe.text_encoder_2 = None
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    pipe.transformer.to(DEVICE)
    inputs = dict(
        prompt_embeds=prompt,
        pooled_prompt_embeds=pooled,
        height=args.size,
        width=args.size,
    )

    # Export the exact tensor shapes and keyword arguments used by Diffusers.
    examples = []

    def capture(_module, positional, kwargs, output):
        examples.append((positional, kwargs, output[0].detach()))

    with pipe.transformer.register_forward_hook(capture, with_kwargs=True):
        pipe(
            **inputs,
            num_inference_steps=1,
            output_type="latent",
            generator=torch.Generator(device=DEVICE).manual_seed(42),
        )
    ((positional, kwargs, expected),) = examples
    config = pipe.transformer.config
    with exclude_dq_from_constant_folding():
        exported = torch.export.export(
            pipe.transformer, positional, kwargs, strict=True
        )

    # %%
    # Compile and generate an image
    # -----------------------------

    with torch_tensorrt.dynamo.Debugger(
        log_level="warning", save_layer_info=True, engine_builder_monitor=False
    ):
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            inputs=positional,
            kwarg_inputs=kwargs,
            truncate_double=True,
            require_full_compilation=True,
            immutable_weights=True,
            offload_module_to_cpu=True,
        )
    pipe.transformer = CompiledTransformer(compiled, config)
    del exported, examples
    gc.collect()
    torch.cuda.empty_cache()

    count = int8_weight_count(compiled)
    if not count:
        raise RuntimeError("The FLUX engine did not retain any INT8 weight constants")
    print(f"Engine INT8 weight constants: {count}")
    actual = compiled(*positional, **kwargs)[0]
    if not torch.isfinite(actual).all():
        raise RuntimeError("The compiled FLUX transformer produced non-finite output")
    error = (actual.float() - expected.float()).abs()
    print(f"First denoiser step vs. eager: mean abs={error.mean().item():.6g}")
    del actual, expected, error, positional, kwargs

    pipe.vae.to(DEVICE)
    image = pipe(
        **inputs,
        num_inference_steps=args.steps,
        generator=torch.Generator(device=DEVICE).manual_seed(42),
    ).images[0]
    image.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
