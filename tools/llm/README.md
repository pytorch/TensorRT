# Optimizing LLMs in Torch-TensorRT

This directory provides utilities and scripts for compiling, optimizing, and benchmarking Large Language Models (LLMs) and Visual Language Models (VLMs) using Torch-TensorRT, with a focus on efficient inference on NVIDIA GPUs. The main entry points are `run_llm.py` for text-only LLMs, `run_vlm.py` for vision-language models and `run_vla.py` for vision-language-action models (Alpamayo). Note that this is an **experimental release** and APIs may change in future versions.

### Key Features

- **Model Support:** Works with popular LLMs such as Llama-3, Qwen2.5, etc.
- **VLM Support:** Supports Visual Language Models like Qwen2.5-VL and Eagle2.
- **VLA Support:** Runs the Alpamayo 1.5 vision-language-action model (Qwen3-VL backbone + action expert) end to end.
- **Precision Modes:** Supports FP16, BF16, and FP32.
- **Quantization:** Supports FP8 and NVFP4 quantization formats for reduced memory usage and improved inference speed.
- **KV Cache:** Supports static and dynamic KV cache for efficient autoregressive decoding.
- **Benchmarking:** Measures and compares throughput and latency for PyTorch and TensorRT backends.
- **Custom Attention:** Registers and converts custom scaled dot-product attention (SDPA) for compatibility with TensorRT.


### Supported Models

We have officially verified support for the following models:

| Model Series | HF Model Card | Precision | KV Cache Supported ? |
|--------------|---------------|-----------|-------------------|
| GPT-2 | gpt2<br>gpt2-medium | FP16, FP32 | Yes |
| LLaMA 2 | meta-llama/Llama-2-7b-chat-hf | FP16, FP32 | Yes |
| LLaMA 3.1 | meta-llama/Llama-3.1-8B-Instruct | FP16, FP32 | Yes |
| LLaMA 3.2 | meta-llama/Llama-3.2-1B-Instruct<br>meta-llama/Llama-3.2-3B-Instruct | FP16, FP32 | Yes |
| Qwen 2.5 | Qwen/Qwen2.5-0.5B-Instruct<br>Qwen/Qwen2.5-1.5B-Instruct<br>Qwen/Qwen2.5-4B-Instruct<br>Qwen/Qwen2.5-7B-Instruct | FP16, FP32 | Yes |
| Qwen 3 | Qwen/Qwen3-0.6B<br>Qwen/Qwen3-1.7B<br>Qwen/Qwen3-4B<br>Qwen/Qwen3-8B | FP16, FP32 | Yes |
| Gemma 3 | google/gemma-3-1b-it | FP16, FP32 | Yes |

### Supported VLM Models

| Model Series | HF Model Card | Precision | KV Cache Supported ? |
|--------------|---------------|-----------|-------------------|
| Qwen 2.5 VL | Qwen/Qwen2.5-VL-3B-Instruct | FP16, FP32 | Yes |
| Eagle2 | nvidia/Eagle2-2B | FP16, FP32 | Yes |

### Supported VLA Models

| Model Series | HF Model Card | Precision | KV Cache Supported ? |
|--------------|---------------|-----------|-------------------|
| Alpamayo 1.5 | nvidia/Alpamayo-1.5-10B | FP16, FP8 (ModelOpt checkpoint) | Yes (`static_cache_v2`) |

### Usage

#### Text-only LLMs: `run_llm.py`

```bash
python run_llm.py --model meta-llama/Llama-3.2-1B-Instruct --prompt "What is parallel programming?" --model_precision FP16 --num_tokens 128 --cache static_v2 --benchmark
```

#### Vision Language Models: `run_vlm.py`

```bash
python run_vlm.py --model nvidia/Eagle2-2B --precision FP16 --num_tokens 128 --cache static_v1 --enable_pytorch_run --benchmark
```

#### Vision-Language-Action models: `run_vla.py`

`run_vla.py` runs [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) (Qwen3-VL backbone + flow-matching
action expert) as three Torch-TensorRT engines: the vision tower, the text decoder (`static_cache_v2` on the
unmodified Hugging Face layers, used for both chunked prefill and decoding) and the action expert (the unmodified
Hugging Face model, one call per flow-matching step, cross-attending to the decoder's KV cache). The host runs
the data-dependent glue between them: tokenization, merging the image features into the prompt, the mRoPE index,
token sampling and the decode loop. It needs the `alpamayo1_5` package for the model and data.

```bash
python run_vla.py --mode build --component all --parquet <clips.parquet>     # one process per engine
python run_vla.py --mode reference --parquet <clips.parquet> --save ref.pt   # PyTorch rollout
python run_vla.py --mode run --parquet <clips.parquet> --ref ref.pt          # TensorRT rollout + comparison
```

By default `--mode run` loads one engine at a time, so peak GPU memory stays low; the engines are then
reloaded on every call. Pass `--resident` to keep them loaded (~14 GB for FP8, ~28 GB for FP16). The script then
loads them up front, runs a warmup call and a timed call, and only the timed `[trt:run]` line gives steady-state
latency. Without `--resident` the stage timings include loading that stage's engine.

`--model` can also be a ModelOpt FP8 checkpoint directory (one with a `modelopt_state.pth`; needs `nvidia-modelopt`).
The FP8 path needs two workarounds for TensorRT bugs, applied only on the affected versions: `maybe_separate_sibling_input_scales`
(TensorRT < 11.5) and `maybe_disable_attention_output_quantizers` (TensorRT < 11.6); their docstrings describe the bugs.

Key arguments of `run_vla.py`:

- `--mode`: `build` (compile and save the engines), `reference` (PyTorch rollout) or `run` (TensorRT rollout).
- `--component`: Engine(s) to build (`vision`, `llm`, `expert`, `all`); `all` builds each in its own process.
- `--model`: Alpamayo checkpoint, `nvidia/Alpamayo-1.5-10B` by default, or a ModelOpt FP8 checkpoint directory.
- `--clip_id`: Dataset clip to run on (or `--parquet` with `--clip_index`).
- `--engine_dir`: Where the engines (`vision.pt2`, `llm.pt2`, `expert.pt2`) are saved and loaded (`vla_engines` by default).
- `--num_traj_samples`, `--max_seq_len`, `--chunk_len`: Trajectory samples (6), KV-cache length (3456) and tokens per
  decoder call (64). They set the engines' shapes, so `build` and `run` must use the same values.
- `--diffusion_steps`: Euler steps of the action expert (the model's 10 by default).
- `--fp8_attention_output_quant`: On TensorRT < 11.6, quantize the decoder's attention output anyway (see above).
- `--resident`: Keep all engines loaded and time a second, steady-state call (needs more GPU memory).
- `--save` / `--ref`: Write the reference results / compare the TensorRT rollout against them.

#### Key Arguments

For `run_llm.py`, quantization utilities and their dependencies are only imported
when `--quant_format` or `--pre_quantized` is specified. Use `--pre_quantized` to
load a ModelOpt checkpoint containing `hf_quant_config.json`. FP16, BF16, and FP32
inference with an unquantized checkpoint skips these imports and the quantization
configuration download. Transformers still uses Hugging Face Hub for model and
tokenizer loading.

Install `"nvidia-modelopt[hf]>=0.44.0"` separately
before using ModelOpt quantization on a supported platform. Unquantized
inference does not require ModelOpt.

Key arguments of `run_llm.py` (`run_vlm.py` takes a similar set):

- `--model`: Name or path of the HuggingFace LLM/VLM.
- `--tokenizer`: (Optional) Tokenizer name; defaults to model.
- `--prompt`: Input prompt for generation.
- `--image_path`: (Optional) Path to input image file for VLM models. If not provided, will use a sample image.
- `--model_precision`: Precision of model weight/buffer (`FP16`, `BF16`, `FP32`).
- `--quant_format`: (Optional) Quantization format (`int8`,  `fp8`, `nvfp4`) to apply.
- `--pre_quantized`: Load a pre-quantized ModelOpt checkpoint instead of applying quantization.
- `--quant_algo`: (Optional) Quantization algorithm (`max`, `smoothquant`), by default it is `max`.
- `--weight_only`: (Optional) weight only quantization flag, by default it False.
- `--num_tokens`: Number of output tokens to generate.
- `--cache`: KV cache type (`static_v1`, `static_v2`, or empty for no KV caching).
- `--benchmark`: Enable benchmarking mode.
- `--enable_pytorch_run`: Also run and compare PyTorch baseline.

### Tensor-parallel export: FP16 and FP32

[`tensor_parallel_llm_export.py`](tensor_parallel_llm_export.py) exports
Llama/Qwen models into per-rank TensorRT engines. `--precision fp16` is the default
and uses FP16 autocast. `--precision fp32` converts floating model weights and
buffers to FP32 before tracing and disables autocast. TensorRT compilation disables
TF32, and the FP32 eager reference uses PyTorch's highest float32 matmul precision.

Run these commands from the repository root with two GPUs. Export a cached FP32
Qwen model, then reload it in a separate process:

```bash
torchtrtrun --nproc_per_node=2 tools/llm/tensor_parallel_llm_export.py \
    --mode export --model Qwen/Qwen2.5-0.5B-Instruct \
    --precision fp32 --cache static_v2 --save_dir /tmp/qwen_tp_fp32 \
    --prompt "What is tensor parallelism?" --num_tokens 128

torchtrtrun --nproc_per_node=2 tools/llm/tensor_parallel_llm_export.py \
    --mode load --model Qwen/Qwen2.5-0.5B-Instruct \
    --precision fp32 --cache static_v2 --save_dir /tmp/qwen_tp_fp32 \
    --prompt "What is tensor parallelism?" --num_tokens 128
```

Both `static_v1` and `static_v2` are supported. To run v1, replace
`--cache static_v2` with `--cache static_v1` in both commands and use a separate
save directory such as `/tmp/qwen_tp_fp32_v1`.

Use `--precision fp16` and a different save directory for FP16. Changing the flag
in load mode does not convert an existing engine: re-export when changing
precision, and keep the load flag consistent with the saved engine. The saved
sequence/cache capacity must cover the inference prompt and requested tokens.
FP32 uses more memory. Performance measurements for both precisions are reported
in [Benchmark experiment results](#benchmark-experiment-results).

#### Accuracy check

Compare the saved cached engines with a full, unsharded eager reference using the
same token history at every step. Each GPU must also fit the reference model.
Save this snippet as `/tmp/check_tp_accuracy.py`; its settings match the FP32
export command above. The same snippet works with `static_v1` engines by setting
`engine_dir` to their save directory. `start` and `end` select the cache positions
to update.

```python
import gc

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

import tensor_parallel_llm_export as example  # Initializes NCCL and the device.
import torch_tensorrt
from torch_tensorrt.distributed._nccl_utils import initialize_nccl_comm
from utils import get_zeroed_static_cache_inputs

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
engine_dir = "/tmp/qwen_tp_fp32"
precision = "fp32"
prompt = "What is tensor parallelism?"
steps = 128
atol, rtol = 0.001, 0.0001

assert precision in ("fp16", "fp32") and steps > 0
rank, world = dist.get_rank(), dist.get_world_size()
device = example.DEVICE
initialize_nccl_comm()
program = torch_tensorrt.load(example._rank_path(engine_dir, rank, world))
loaded = program.module()
reference = (
    AutoModelForCausalLM.from_pretrained(
        model_id, use_cache=False, attn_implementation="sdpa"
    )
    .to(device)
    .eval()
)
if precision == "fp32":
    reference = reference.float()
    torch.set_float32_matmul_precision("highest")

tokenizer = AutoTokenizer.from_pretrained(model_id)
sequence = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
dist.broadcast(sequence, src=0)
current = sequence
kv = get_zeroed_static_cache_inputs(loaded, device=device)
if precision == "fp32":
    assert all(t.dtype == torch.float32 for t in kv), "Re-export in FP32"
for node in program.graph.nodes:
    value = node.meta.get("val")
    if node.op == "placeholder" and isinstance(value, torch.SymInt):
        capacity = program.range_constraints[value.node.expr].upper
        assert sequence.shape[1] + steps - 1 <= capacity, "Re-export with more capacity"

max_difference, token_matches = 0.0, 0
with torch.inference_mode(), torch.autocast(
    "cuda", dtype=torch.float16, enabled=precision == "fp16"
):
    for step in range(steps):
        end = sequence.shape[1]
        start = 0 if step == 0 else end - 1
        positions = torch.arange(end, device=device).unsqueeze(0)
        outputs = loaded(current, positions[:, start:], *kv, start, end)
        actual, kv = outputs[0][:, -1, :], outputs[1:]
        expected = reference(sequence, position_ids=positions).logits[:, -1, :]
        difference = (actual.float() - expected.float()).abs().max().item()
        max_difference = max(max_difference, difference)
        token_matches += int(torch.equal(actual.argmax(-1), expected.argmax(-1)))
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=atol, rtol=rtol
        )
        # Feed the reference's token to both paths for the next comparison.
        current = expected.argmax(-1, keepdim=True)
        dist.broadcast(current, src=0)
        sequence = torch.cat([sequence, current], dim=1)

print(
    f"rank={rank}: max logit difference={max_difference:.7f}; "
    f"matching tokens={token_matches}/{steps}",
    flush=True,
)
# Release the engine before destroying its communicator.
del loaded, program, reference, outputs, actual, expected, kv
gc.collect()
dist.barrier()
dist.destroy_process_group()
```

Run it from the repository root:

```bash
PYTHONPATH=tools/llm torchtrtrun --nproc_per_node=2 /tmp/check_tp_accuracy.py
```

For FP16 engines, set `precision = "fp16"` and the matching `engine_dir`.
Use `atol=rtol=0.02` as the default FP16 check; the measured
Qwen2.5-0.5B-Instruct / `static_v2` / TP=2 / batch=1 configuration needs
`atol=0.08, rtol=0.02`. The FP32 snippet uses `atol=0.001, rtol=0.0001` to allow
small floating-point differences between TensorRT and PyTorch eager.
The numerical tolerance does not require identical next-token choices, which
are reported separately. Export and load do not take tolerance arguments.

#### Precision findings

Settings: pretrained Qwen2.5-0.5B-Instruct, B300 GPUs, TensorRT 11.3.0.99,
PyTorch 2.15.0.dev20261005+cu130, Transformers 5.14.1, TP=2, batch size 1,
with both `static_v1` and `static_v2`. Each cache/precision combination was checked
on the same 904 contexts: six prompts x 64 steps, four x 128 steps, and eight
steps from synthetic tokens `[4, 5, 6, 7]`. All runs followed the original FP16
reference's token histories; matching results across the two ranks are counted once.

**TRT versus full eager reference**

Each TRT engine was compared with eager PyTorch at the same precision. The logit
checks below use `atol=0.08, rtol=0.02` for FP16 and `atol=0.001, rtol=0.0001`
for FP32.

| Cache | Precision | Largest absolute logit difference | Matching next-token choices | Passing logit checks |
|---|---|---:|---:|---:|
| `static_v1` | FP16 autocast | 0.0957031 | 902 / 904 | 903 / 904 |
| `static_v1` | FP32 | 0.0006673 | 904 / 904 | 904 / 904 |
| `static_v2` | FP16 autocast | 0.0805664 | 902 / 904 | 904 / 904 |
| `static_v2` | FP32 | 0.0006111 | 904 / 904 | 904 / 904 |

For `static_v1` FP16, one logit at the eighth synthetic-input step exceeded the
numerical tolerance (required `atol` approximately 0.08412 at `rtol=0.02`), while
the next-token choice still matched. The tolerance remains unchanged. FP32
matched all token choices for both cache variants, with small logit differences.

**Prompt and generated text**

Both cache variants had the same two FP16 token mismatches, where the full eager
reference's top scores tied:

| Prompt and generated text before the differing token | FP16 eager | FP16 TRT | FP32 eager and TRT |
|---|---|---|---|
| Implement an LRU cache: "This implementation uses a ..." | `list` | `dictionary` | `dictionary` |
| Plan a library schedule: "a reading event for children from 3 PM to ..." | `5` | `6` | `6` |

FP16 TRT matched both FP32 implementations at those positions. These comparisons
measure numerical agreement; the library prompt did not specify the event's
ending time, so matching `6` does not establish factual correctness.

#### Benchmark experiment results

Settings: Qwen/Qwen2.5-0.5B-Instruct (revision
`7ae557604adf67be50417f59c2c2f167def9a775`), 2 x NVIDIA B300 SXM6, TP=2,
batch size 1, TensorRT 11.3.0.99, PyTorch 2.15.0.dev20261005+cu130, and
Transformers 5.14.1. These measurements used the Python source changes with
existing Torch-TensorRT `2.15.0.dev0+bc747c4ad6` runtime binaries.

All four saved engines used the same sequence profile: min=1, opt=128, max=384.
The profile accepts sequence lengths from 1 to 384; `opt=128` is the target length
for TensorRT kernel tuning. Both tested input lengths, **128 and 256 tokens**,
are within that range. The 384-token KV cache accommodates a 256-token prompt
plus 128 generated tokens. Inputs were seeded synthetic token IDs (seed 0),
broadcast to both ranks. Each run generated exactly 128 tokens without
stopping at EOS. Cases ran sequentially on the same GPU pair. Each case had two
runs, each with three warmup generations and ten measured generations per input
length. `static_v2` FP16 had a third run to investigate timing variation; all
30 samples are retained for that case.

Wall-clock timings synchronize CUDA at the phase boundaries and include token
selection. The first token comes from prefill; decode throughput counts the
remaining 127 tokens. Each sample uses the slower TP rank, and the table reports
medians across the measured samples. Timings exclude engine/model loading,
compilation, tokenization, and explicit cache creation. Eager cache growth during
forward execution is included.

The performance baseline is **cached, tensor-parallel eager PyTorch** using
Hugging Face `DynamicCache`. For the FP16 baseline, the checkpoint's BF16 model
weights are converted to FP16 once, before timing starts. Buffers that were already
FP32, such as the frequencies used for rotary position embeddings, keep that dtype.
These buffers are non-weight tensors. Autocast is disabled because the weights
have already been prepared in FP16; the model's explicit dtype conversions still apply.
The FP32 baseline uses FP32 parameters and highest float32 matmul precision.
The full, unsharded eager model remains the reference for the accuracy checks above.

First-token latency and decode throughput in this table use the 128-token input.
Both total-time columns include prefill and generation of 128 output tokens.

| Backend | Precision | First token (ms) | Decode (tokens/s) | Total: 128-token input (ms) | Total: 256-token input (ms) |
|---|---|---:|---:|---:|---:|
| Cached eager PyTorch | FP16 | 17.60 | 60.2 | 2,126 | 2,139 |
| TRT `static_v1` | FP16 | 4.55 | 239.2 | 535 | 536 |
| TRT `static_v2` | FP16 | 4.51 | 246.4 | 520 | 523 |
| Cached eager PyTorch | FP32 | 17.34 | 71.0 | 1,806 | 1,804 |
| TRT `static_v1` | FP32 | 8.20 | 156.0 | 822 | 845 |
| TRT `static_v2` | FP32 | 8.18 | 155.1 | 827 | 851 |

For the 128-token input, TRT reduced total generation time by approximately
4x in FP16 and 2.2x in FP32 relative to cached eager at the same precision.
These results describe this model, hardware, and workload.

All four new engines also passed logit checks against full eager at 16 positions
each (eight steps at each input length), with matching next-token choices. Those
short checks do not replace the extended [precision findings](#precision-findings).

**Benchmark changes**

- The export/load benchmark calls pass named arguments to `time_generate_split`.
- `--seed` makes benchmark inputs repeatable, and rank 0 broadcasts them to every shard.
- `--warmup` controls untimed generations; benchmark sizes and iteration counts are validated.
- Time to first token includes the first `argmax`; throughput counts all batch elements.
- The exported input profile uses the requested batch size.

**Commands**

Run these Bash commands from the repository root. Select the same two GPUs for
all timed cases. Pin the model snapshot and use separate engine directories for
each cache/precision combination:

```bash
export CUDA_VISIBLE_DEVICES=1,2
export PYTHONPATH="${PWD}/tools/llm${PYTHONPATH:+:${PYTHONPATH}}"
TP_BENCH_MODEL=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"))')
TP_BENCH_ENGINES=/tmp/qwen_tp_benchmark_engines
TP_BENCH_RESULTS=/tmp/qwen_tp_benchmark_results

for precision in fp16 fp32; do
    for cache in static_v1 static_v2; do
        torchtrtrun --nproc_per_node=2 tools/llm/tensor_parallel_llm_export.py \
            --mode export --model "$TP_BENCH_MODEL" \
            --precision "$precision" --cache "$cache" \
            --save_dir "$TP_BENCH_ENGINES/$cache-$precision" \
            --benchmark --batch_size 1 --isl 128 --num_tokens 256 \
            --seed 0 --warmup 0 --iterations 1
    done
done
```

Export uses `--isl 128 --num_tokens 256` to create the opt=128, max=384 profile.
Ignore the timing printed during export: the measured workloads below generate
128 tokens, and load the saved engines in separate processes.

Save the following snippet as `/tmp/benchmark_tp.py`. It measures both input
lengths, supports the cached eager baseline and either saved TRT cache variant,
and writes one JSON file per case/run. It prints pooled medians as runs finish.
Use a fresh results directory when changing the model, hardware, or settings.

```python
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, DynamicCache

import tensor_parallel_llm_export as example  # Initializes NCCL and the device.
from torch_tensorrt.distributed._nccl_utils import initialize_nccl_comm
from utils import _timed_generate_static_cache

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument(
    "--backend", choices=["eager", "static_v1", "static_v2"], required=True
)
parser.add_argument("--precision", choices=["fp16", "fp32"], required=True)
parser.add_argument("--engine-root", required=True)
parser.add_argument("--results", required=True)
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument("--iterations", type=int, default=10)
args = parser.parse_args()
assert args.warmup >= 0 and args.iterations > 0
rank, world, device = example.rank, example.world_size, example.DEVICE
assert world == 2
initialize_nccl_comm()
tokenizer = AutoTokenizer.from_pretrained(args.model)
torch.set_float32_matmul_precision("highest")

if args.backend == "eager":
    model = example.get_exportable_model(args, rank, world)
    if args.precision == "fp16":
        # Convert weights once; retain FP32 buffers such as rotary frequencies.
        for parameter in model.parameters():
            parameter.data = parameter.data.to(torch.float16)
else:
    directory = Path(args.engine_root) / f"{args.backend}-{args.precision}"
    model = torch.export.load(example._rank_path(directory, rank, world)).module()


def timed_eager(inputs):
    cache = DynamicCache(config=model.config)
    length = inputs.shape[1]
    positions = torch.arange(length, device=device).unsqueeze(0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = model(
        inputs, position_ids=positions, past_key_values=cache, use_cache=True
    )
    token = output.logits[:, -1, :].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    ttft = time.perf_counter() - start
    start = time.perf_counter()
    for index in range(length, length + 127):
        positions = torch.tensor([[index]], device=device, dtype=torch.int64)
        output = model(
            token, position_ids=positions, past_key_values=cache, use_cache=True
        )
        token = output.logits[:, -1, :].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    decode = time.perf_counter() - start
    assert cache.get_seq_length() == length + 127
    return {"ttft_s": ttft, "decode_s": decode, "total_s": ttft + decode}


rows = []
with torch.no_grad(), torch.autocast(
    "cuda",
    dtype=torch.float16,
    enabled=args.backend != "eager" and args.precision == "fp16",
):
    for length in (128, 256):
        inputs = torch.randint(
            tokenizer.vocab_size,
            (1, length),
            generator=torch.Generator().manual_seed(0),
        ).to(device)
        dist.broadcast(inputs, src=0)
        for iteration in range(-args.warmup, args.iterations):
            dist.barrier()  # Outside the timed region; every rank must participate.
            if args.backend == "eager":
                timing = timed_eager(inputs)
            else:
                timing = _timed_generate_static_cache(
                    model, inputs, length + 128, tokenizer.eos_token_id
                )
                assert timing["decode_tokens"] == 127
            if iteration >= 0:
                rows.append({"isl": length, **timing})
        dist.barrier()

# Aggregate after timing. Each sample uses the slower TP rank for each metric.
per_rank = [None] * world
dist.all_gather_object(per_rank, rows)
if rank == 0:
    merged = [
        {
            "isl": row["isl"],
            **{
                key: max(rank_rows[index][key] for rank_rows in per_rank)
                for key in ("ttft_s", "decode_s", "total_s")
            },
        }
        for index, row in enumerate(rows)
    ]
    result_dir = Path(args.results)
    result_dir.mkdir(parents=True, exist_ok=True)
    case = f"{args.backend}-{args.precision}"
    (result_dir / f"{case}-round{args.round}.json").write_text(
        json.dumps(merged, indent=2)
    )
    pooled = [
        row
        for path in sorted(result_dir.glob(f"{case}-round*.json"))
        for row in json.loads(path.read_text())
    ]
    for length in (128, 256):
        samples = [row for row in pooled if row["isl"] == length]
        print(
            {
                "case": case,
                "input_tokens": length,
                "output_tokens": 128,
                "samples": len(samples),
                "median_ttft_ms": 1000
                * statistics.median(row["ttft_s"] for row in samples),
                "median_decode_tokens_s": statistics.median(
                    127 / row["decode_s"] for row in samples
                ),
                "median_total_ms": 1000
                * statistics.median(row["total_s"] for row in samples),
            },
            flush=True,
        )

del model
dist.barrier()
dist.destroy_process_group()
os._exit(0)  # Same shutdown convention as the export example.
```

Run two rounds in opposite case order, with each process completing before the
next starts:

```bash
for round in 0 1; do
    cases=(eager:fp16 static_v1:fp16 static_v2:fp16 eager:fp32 static_v1:fp32 static_v2:fp32)
    if [ "$round" -eq 1 ]; then
        cases=(static_v2:fp32 static_v1:fp32 eager:fp32 static_v2:fp16 static_v1:fp16 eager:fp16)
    fi
    for case in "${cases[@]}"; do
        torchtrtrun --nproc_per_node=2 /tmp/benchmark_tp.py \
            --model "$TP_BENCH_MODEL" --backend "${case%:*}" --precision "${case#*:}" \
            --engine-root "$TP_BENCH_ENGINES" --results "$TP_BENCH_RESULTS" \
            --round "$round" --warmup 3 --iterations 10
    done
done

# The experiment included one additional static_v2 FP16 run.
torchtrtrun --nproc_per_node=2 /tmp/benchmark_tp.py \
    --model "$TP_BENCH_MODEL" --backend static_v2 --precision fp16 \
    --engine-root "$TP_BENCH_ENGINES" --results "$TP_BENCH_RESULTS" \
    --round 2 --warmup 3 --iterations 10
```

For a quick TRT-only check, the export script's load mode also exposes the timing
helpers directly. This prints rank 0's summary, including **mean** throughput;
the comparison snippet above instead pools the slower rank's samples and reports
**median** throughput:

```bash
torchtrtrun --nproc_per_node=2 tools/llm/tensor_parallel_llm_export.py \
    --mode load --model "$TP_BENCH_MODEL" --precision fp16 --cache static_v2 \
    --save_dir "$TP_BENCH_ENGINES/static_v2-fp16" \
    --benchmark --batch_size 1 --isl 128 --num_tokens 128 \
    --seed 0 --warmup 3 --iterations 10
```

### Quantization

Torch-TensorRT supports quantization to reduce model memory footprint and improve inference performance:

#### Using Pre-quantized Models

To use pre-quantized models from HuggingFace:
If a model contains quantization configuration (detected automatically), the model's linear layers are converted to TensorRT quantized versions using the specified quantization algorithm (e.g., FP8, NVFP4). The quantization algorithm type is displayed during conversion.

**Note:** The `--quant_format` option will raise an error if it's used with pre-quantized models, as quantization cannot be applied to models that are already quantized.

```bash
python run_llm.py --model nvidia/Llama-3.1-8B-Instruct-FP8 --prompt "What is parallel programming?" --model_precision FP16 --num_tokens 128

python run_llm.py --model google/gemma-3-1b-it  --prompt "What is parallel programming?" --model_precision FP16 --quant_format int8 --quant_algo smoothquant --num_tokens 128

python run_llm.py --model google/gemma-3-1b-it  --prompt "What is parallel programming?" --model_precision FP16 --quant_format int8 --weight-only --num_tokens 128
```

**Expected output:**
```
Model is FP8 pre-quantized hf model. Quantized linear layers are applied
```

#### Applying quantization by ModelOpt

To apply quantization to non-quantized models using ModelOpt:
The `--quant_format` option calls `mtq.quantize()` to apply ModelOpt post-training quantization to the model.

```bash
python run_llm.py --model meta-llama/Llama-3.1-8B --quant_format fp8 --prompt "What is parallel programming?" --model_precision FP16 --num_tokens 128
```

#### Quantization Requirements

- **ModelOpt Library**: Required for quantization operations
- **FP8**: Supported on Hopper and Blackwell-generation GPUs.
- **NVFP4**: Supported on Blackwell-generation GPUs.

### Caching Strategies

- **Static Cache v1/v2:** Adds static KV cache tensors as model inputs/outputs for efficient reuse.
- **No Cache:** Standard autoregressive decoding.

Please read our tutorial on how static cache is implemented.

## Extension

This codebase can be extended to
- Add new models by specifying their HuggingFace name.
- Implement new cache strategies by adding FX graph passes.
- Customize SDPA conversion for new attention mechanisms.

## Limitations
- We do not currently support sliding window attention (used in Gemma3 and Qwen 3 models) yet.
- **Flash Attention Limitation**: Some models (e.g., Eagle2-2B) internally use flash attention operations (`torch.ops.flash_attn._flash_attn_forward.default`) which require the `flash-attn` package to be installed. Without flash-attn, these models will fail to load or run properly.
- **Qwen2.5‑VL vision is not compiled (LLM-only)**: We only compile the language model for Qwen2.5‑VL. The vision encoder is skipped because its `get_window_index` relies on dynamic Python operations.

## Requirements

- Torch-TensorRT 2.8.0
- Transformers v4.52.3
- For the VLA model (run_vla.py), developed with TensorRT 11.4, Transformers 4.57.1 and PyTorch 2.15:
  - The `alpamayo1_5` package (model and dataset loading) and access to its dataset
  - `nvidia-modelopt` for FP8 checkpoints
  - A Transformers version with Qwen3-VL support
- For VLM models (run_vlm.py):
  - `pip install qwen-vl-utils` (for Qwen2.5-VL-3B-Instruct model)
  - **Flash Attention**: For models using flash attention operations (e.g., Eagle2-2B), install one of the following:
    - **Fast installation (recommended)**: `pip install flash-attn==2.8.1` (pre-built wheel, should work)
    - **Source build (slow)**: `pip install flash-attn --no-build-isolation -v` (fallback if pre-built wheels fail)

## Steps for Alpamayo 1.5 FP8 Reproduction

Alpamayo PTQ and TensorRT compilation need different PyTorch versions, so the steps below install them into
one venv in a specific order: the PTQ step runs first with the recipe's PyTorch, then PyTorch is upgraded for
Torch-TensorRT.

Measured on an RTX 5090 (one clip, 6 trajectory samples, 17 generated tokens). The TensorRT runs use `--resident` and
report the second, steady-state call; the first call also includes context setup. All four runs
generate the same reasoning text:

| | minADE (m) | Latency | vision+prefill / decode / expert (ms) | Engines (load time) |
|---|---|---|---|---|
| Eager PyTorch, FP16 | 1.451 | 4.0 s | | |
| Eager PyTorch, FP8 | 1.463 | 5.1 s | | |
| TensorRT, FP16 | 1.449 | 1.36 s | 790 / 383 / 190 | 27 GB (75 s) |
| TensorRT, FP8 | 1.441 | 1.07 s | 609 / 313 / 146 | 14 GB (27 s) |

Eager FP8 is slower than eager FP16 because ModelOpt emulates FP8 with fake-quantization (quantize and dequantize
operations around FP16 matrix multiplies); only TensorRT runs real FP8 kernels. TensorRT is about 3.0x faster than
eager FP16 and 4.8x faster than eager FP8 for the same checkpoint. FP8 is about 22% faster than FP16 in TensorRT and
halves the engine memory.

The Alpamayo 1.5 model and the PhysicalAI-AV dataset are gated on Hugging Face: request access to both and run
`hf auth login` first (see the [Alpamayo Recipes README](https://github.com/NVlabs/alpamayo-recipes)).

### Run the PTQ Script from Alpamayo Recipes

```bash
cd ~
# Setup Alpamayo venv with Python 3.12
uv venv --python 3.12 venv_am15
source venv_am15/bin/activate

# Clone Alpamayo Recipes and perform PTQ
git clone https://github.com/NVlabs/alpamayo-recipes.git
cd ~/alpamayo-recipes/recipes/alpamayo1_5_quant
uv sync --active --no-install-package flash-attn  # all dependencies except flash-attn
uv sync --active  # builds flash-attn against the installed torch; set MAX_JOBS=N if the build runs out of memory
# writes ./alpamayo1.5_fp8_calib100
python3 quantize.py --quant_format=fp8 --num_of_calib_clips=100 --save_model_dir=.
```

### Export and Run the TensorRT Engines

```bash
# From the root of this Torch-TensorRT checkout, with venv_am15 still active
# Torch-TensorRT needs a newer torch than the recipe: install 2.15 first so the editable install builds against it...
uv pip install torch==2.15 torchvision --upgrade
PYTHON_ONLY=1 uv pip install -e . --no-build-isolation
# ...and again in case the install pulled in a later torch (2.16 drops TorchScript, which breaks the import)
uv pip install torch==2.15 torchvision --upgrade
cd tools/llm

FP8=~/alpamayo-recipes/recipes/alpamayo1_5_quant/alpamayo1.5_fp8_calib100
PARQUET=~/alpamayo-recipes/data/1005_7cam_gold_eval_metadb_public.parquet

# Build the engines (one process per engine)
python3 run_vla.py --mode build --component all --model $FP8 --parquet $PARQUET
# Eager PyTorch reference: latency, trajectories and first-token logits
python3 run_vla.py --mode reference --model $FP8 --parquet $PARQUET --save ref.pt
# TensorRT rollout compared against the reference (--resident: keep the engines loaded, report steady-state latency)
python3 run_vla.py --mode run --resident --model $FP8 --parquet $PARQUET --ref ref.pt
```
