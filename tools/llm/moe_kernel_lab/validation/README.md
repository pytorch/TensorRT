# MoE correctness checks

These scripts are copied from the local experiment workspace so that the
correctness checks can be run from a fresh checkout of
`abose/qwen_moe_offline_kernels`.

`check_hf_pretrained_ep.py` validates the full pretrained
`Qwen/Qwen3-30B-A3B` model with Hugging Face expert parallelism. Attention and
the router remain replicated. It compares last-token logits and greedy choices
against a full, unsharded eager reference on the same token history at every
step, with independent KV caches. Numerical summaries include every rank.
This path executes PyTorch; it does not build a cached TensorRT model.

## Environment and checkpoint

The experiments used eight B300 GPUs, PyTorch 2.13 and Transformers 5.23, with
NCCL distributed support. The scripts also need `huggingface_hub`. The full
BF16 reference remains resident on rank zero alongside its sharded candidate,
so validation requires more memory than an EP-only deployment.

Run from the TensorRT repository root, in the prepared environment:

```bash
export PYTHONPATH="$PWD/tools/llm${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p artifacts/qwen-validation
python tools/llm/moe_kernel_lab/validation/fetch_checkpoint.py \
  --cache artifacts/qwen-validation/hf-cache \
  --output artifacts/qwen-validation/checkpoint.json
```

The helper downloads public HF revision
`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` and records its local path. An existing
checkpoint can be reused by providing a JSON file with `model`, `revision`,
and `path` fields. No checkpoint weights are stored in Git.

## Standard cached-generation sweep

```bash
torchrun --standalone --nproc-per-node=8 \
  tools/llm/moe_kernel_lab/validation/check_hf_pretrained_ep.py \
  --checkpoint artifacts/qwen-validation/checkpoint.json \
  --output artifacts/qwen-validation/standard \
  --implementation hybrid_return_graph \
  --prefill-lengths 0 512 2048 8192 --decode-steps 32 \
  --benchmark-rounds 0
```

The three built-in prompts are tested at four lengths, producing 12 cases.
Length `0` preserves the natural prompt length. Each case makes 32 model
forward calls: one prefill and 31 cached single-token forwards. Despite the
argument name, `--decode-steps` counts the prefill call as well.

## Long-context sweep

```bash
torchrun --standalone --nproc-per-node=8 \
  tools/llm/moe_kernel_lab/validation/check_hf_pretrained_ep.py \
  --checkpoint artifacts/qwen-validation/checkpoint.json \
  --output artifacts/qwen-validation/long-context \
  --implementation hybrid_return_graph \
  --prefill-lengths 32768 --decode-steps 128 \
  --benchmark-rounds 0
```

This runs three cases, each with 32,768 input tokens and 128 forward calls:
one prefill and 127 cached forwards. The prompts are repeated and truncated
to the requested length; this is a controlled correctness check, not a
nonrepeated long-document evaluation. The different case counts and forward
counts are experimental choices, not model limits. The two sweeps are not a
controlled performance comparison.

`hybrid_return_graph` uses return-only EP for prefill and CUDA graph replay of
the ordered expert path for cached single-token calls. HF still owns the
expert weights and MLP computation. Use `--implementation all_to_all` to test
HF's public all-to-all backend. The scripts do not silently relax tolerances.

For timing, set a positive `--benchmark-rounds` and use `--graph-reference` to
include an equally graphed full-model reference. Capture setup is separate
from steady-state timing. Read the report's timing scope before comparing EP
on eight GPUs with an unsharded reference on one GPU.

## Other included helpers

- `hf_api_probe.py`: creates a tiny randomly initialized Qwen3 MoE checkpoint,
  checks the public EP loader, and optionally probes export/native compilation.
- `check_full_model.py`: full pretrained validation using the manual expert
  adapters, with shared metric aggregation used by the HF checker.
- `prompt_inputs.py`: prompt preparation and provenance helpers.
- `check_fixed_all_to_all.py`: distributed dispatch/capture checks, including
  skewed routing, empty owners, and uneven token counts.

The native pretrained block entry point is
[`expert_parallel_qwen_export.py`](../../expert_parallel_qwen_export.py).
It compiles one layer's MoE block; it is separate from the full-model cached
generation checks above. Local historical reports and generated engines remain
in the experiment archive rather than this source tree.
