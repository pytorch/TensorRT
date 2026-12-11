"""
.. _torch_export_qwen3_int8_woq:

Compiling Qwen3 with TorchAO INT8 weight-only quantization
=========================================================

Quantize a dense Qwen3 checkpoint with TorchAO ``Int8WeightOnlyConfig`` and
compile it with Torch-TensorRT Dynamo. The example leaves the embedding and
LM head in BF16 so it does not break weight tying. It uses a fixed context
length and greedy decoding without a KV cache as a compilation example, not
as an optimized LLM serving loop.

Run :ref:`quantize_linear_int8_woq` first to check that your TensorRT build
retains INT8 weights. The default Qwen3-0.6B checkpoint is a small smoke test.
Use ``--model Qwen/Qwen3-8B`` to try the larger dense checkpoint.

.. code-block:: bash

    pip install torchao transformers accelerate
    python torch_export_qwen3_int8_woq.py
"""

# %%
# Imports
# -------

import argparse
import gc
import sys
from pathlib import Path

_EXAMPLE_DIR = str(Path(__file__).resolve().parent)
if sys.path and Path(sys.path[0]).resolve() == Path(_EXAMPLE_DIR):
    sys.path.pop(0)

import torch
import torch_tensorrt
from transformers import AutoTokenizer, Qwen3ForCausalLM

sys.path.insert(0, _EXAMPLE_DIR)
from int8_utils import int8_weight_count, prepare_int8_weight_only
from utils import exclude_dq_from_constant_folding


class LogitsModel(torch.nn.Module):
    """Expose a tensor-only signature and disable the KV cache."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False, return_dict=True).logits


# %%
# Quantize, export and compile
# ---------------------------


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument(
        "--prompt", default="Explain weight-only quantization in one sentence."
    )
    args = parser.parse_args()
    if args.sequence_length <= 0 or args.new_tokens <= 0:
        parser.error("--sequence-length and --new-tokens must be positive")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tokens = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    prompt_length = tokens.shape[1]
    if prompt_length + args.new_tokens > args.sequence_length:
        parser.error("prompt plus requested new tokens must fit in --sequence-length")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    input_ids = torch.full(
        (1, args.sequence_length), pad_id, dtype=torch.int64, device="cuda"
    )
    input_ids[:, :prompt_length] = tokens

    model = Qwen3ForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    count = prepare_int8_weight_only(
        model,
        filter_fn=lambda module, name: isinstance(module, torch.nn.Linear)
        and name != "lm_head",
    )
    print(f"Prepared {count} TorchAO INT8 weight tensors")
    model = LogitsModel(model.cuda()).eval()
    # The causal attention mask already prevents a real token attending to its
    # right-padding. Read only the last real position during generation.
    expected = model(input_ids)[0, prompt_length - 1].clone()

    with exclude_dq_from_constant_folding():
        exported = torch.export.export(model, (input_ids,), strict=False)
    with torch_tensorrt.dynamo.Debugger(
        log_level="warning", save_layer_info=True, engine_builder_monitor=False
    ):
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            inputs=[input_ids],
            truncate_double=True,
            require_full_compilation=True,
            immutable_weights=True,
            offload_module_to_cpu=True,
        )
    del exported, model
    gc.collect()
    torch.cuda.empty_cache()

    count = int8_weight_count(compiled)
    if not count:
        raise RuntimeError("The Qwen engine did not retain any INT8 weight constants")
    print(f"Engine INT8 weight constants: {count}")

    # %%
    # Greedy decode with a fixed context
    # ----------------------------------

    end = prompt_length
    for _ in range(args.new_tokens):
        logits = compiled(input_ids)[0, end - 1]
        if end == prompt_length:
            error = (logits.float() - expected.float()).abs().max().item()
            print(f"First-step max abs logit error: {error:.6g}")
            print(
                f"First token matches eager: {bool(logits.argmax() == expected.argmax())}"
            )
        next_id = logits.argmax()
        input_ids[0, end] = next_id
        end += 1
        if int(next_id) == tokenizer.eos_token_id:
            break
    print(tokenizer.decode(input_ids[0, prompt_length:end], skip_special_tokens=True))


if __name__ == "__main__":
    main()
