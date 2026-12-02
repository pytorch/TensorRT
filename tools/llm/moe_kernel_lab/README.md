# Qwen EP offline kernel lab

The portable [validation scripts and commands](validation/README.md) include
`check_hf_pretrained_ep.py`, which runs the standard and long-context cached
generation checks. Historical raw-result paths below refer to the separate
local experiment archive; model weights, saved engines, and raw captures are
not part of this repository.

The latest local compact expert experiments (local archive: `validation/moe-workflow/COMPACT_EXPERTS.md`)
compare grouped GEMMs, a rounding-preserving cuTile activation and FlashInfer
on actual routed rows. These are opt-in eager candidates, separate from native
TRT export. Compact FlashInfer currently fails the pretrained logit gate;
cuTile is numerically passing but is not selected as the default.

The native return experiments (local archive: `validation/moe-workflow/NATIVE_RETURNS.md`)
measure optional cuTile slot fusion and reduce-scatter in one TRT engine per
rank. They remain EP-only block checks, separate from combined EP+TP or full
pretrained cached TRT validation.

Start with [qwen_moe_sharding.py](../qwen_moe_sharding.py) for a single entry
point with independent sharding and communication choices and a shared export/reload path. From the TensorRT checkout, using the workflow's
PyTorch/Transformers environment (tested with PyTorch 2.13 and Transformers
5.23), run either command below. The sharding starter uses eager PyTorch;
TensorRT is needed for the later native-engine experiments.

```bash
torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding hf --model Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --output artifacts/sharding-hf.json

torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding manual --model Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --output artifacts/sharding-manual.json
```

Both use shared distributed setup, inputs, shard checks, and an unsharded
reference. `load_with_hf()` passes `DistributedConfig` to HF.
`load_with_manual()` loads normally, then slices the expert weights itself.
Attention remains replicated in both paths. The report
lists each rank's inclusive expert-ID range and checks last-token logits and
greedy choices for two synthetic inputs on every rank. BF16 is the default;
`--dtype float32` also supports the tiny test checkpoint.

Without export arguments, these commands run eager validation. Validation keeps
a full model on rank zero; the manual loader initially loads the full model on
every GPU. The script does not benchmark, generate text, or use a KV cache.

Both choices passed on the tiny FP32 model with two GPUs and on the pinned
pretrained BF16 model with eight GPUs. The pretrained checks used two synthetic
seven-token inputs; both choices had zero observed last-token logit difference
against the full reference on every rank. These starter checks do not establish
accuracy for longer prompts or cached generation. See the
validation results (local archive: `validation/moe-workflow/results/sharding-starter-validation.json`)
for settings and archived source snapshots.

Choose `--communication all_to_all` (default) or `--communication all_reduce`
with either loader. Add `--export-dir` to continue through graph capture, full
TensorRT compilation, validation against the same full eager reference, and
save/reload. Export keeps the selected collective; it never substitutes
all-reduce for all-to-all.

| `--sharding` | `--communication` | Expert weights | Exported MoE communication per layer |
| --- | --- | --- | --- |
| `hf` | `all_to_all` | Sharded by HF | Dispatch all-to-all, return all-to-all, all-gather |
| `manual` | `all_to_all` | Sliced by our adapter | Dispatch all-to-all, return all-to-all, all-gather |
| `hf` | `all_reduce` | Sharded by HF | One all-reduce of weighted top-k slots |
| `manual` | `all_reduce` | Sliced by our adapter | One all-reduce of weighted top-k slots |

For all-to-all export, both loaders call `fixed_all_to_all_experts()` in
[sharding_export.py](sharding_export.py). It reuses the standalone block's
indexed token packing and weighted combine, runs packed expert GEMMs between
the two exchanges, and gathers the results for the replicated next layer.
Each token has one owner. Fixed capacity holds every token even with fully
skewed routing; token padding allows counts smaller than, or not divisible by,
the GPU count. This still sends padded buffers and computes padded rows.

HF loads and shards its own weights, including DTensors. Its export mode
selects our registered `FixedAllToAllEP` or `OrderedSlotsEP` backend. This does
not repair capture of HF's built-in variable-size all-to-all backend. Without
export, all-to-all uses HF's built-in backend or our manual compact adapter;
all-reduce uses the ordered-slot adapters. All ranks receive identical inputs.

Native export uses eager attention, defaults to FP32, and currently requires
FP32; eager validation retains its BF16 default.

```text
Shared setup and reference
          |
     HF / manual sharding
          |
Shared correctness checks
          |
--export-dir: capture -> compile -> validate -> save -> reload
          |
--load-dir: fresh launch -> load -> bind WORLD -> validate
```

For the tiny checkpoint already prepared in the local workflow environment:

```bash
torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding hf --communication all_to_all --model /tmp/qwen-moe-workflow/tiny-qwen \
  --dtype float32 --tokens 7 --export-dir artifacts/qwen-hf \
  --output artifacts/qwen-hf-report.json

torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding manual --communication all_to_all --model /tmp/qwen-moe-workflow/tiny-qwen \
  --dtype float32 --tokens 7 --export-dir artifacts/qwen-manual \
  --output artifacts/qwen-manual-report.json

# The other two combinations use the same entry point and reference checks.
torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding hf --communication all_reduce --model /tmp/qwen-moe-workflow/tiny-qwen \
  --dtype float32 --tokens 7 --export-dir artifacts/qwen-hf-all-reduce

torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --sharding manual --communication all_reduce --model /tmp/qwen-moe-workflow/tiny-qwen \
  --dtype float32 --tokens 7 --export-dir artifacts/qwen-manual-all-reduce

# New process launch: no HF checkpoint loading or sharding is needed.
torchrun --standalone --nproc-per-node=8 tools/llm/qwen_moe_sharding.py \
  --load-dir artifacts/qwen-hf --output artifacts/qwen-hf-reload.json
```

Each export directory must be new. It contains `rankN.pt2` (one complete TRT
engine per GPU), reference fixtures, a manifest, and per-rank timing caches.
`rankN-exported-code.py` preserves the graph before TRT compilation, so the
actual all-to-all or all-reduce calls remain visible. `rankN-collectives.json`
records their counts; compilation fails if they do not match the selected mode.
The final saved program wraps one TRT engine, so its outer graph shows an engine
call rather than the individual collectives inside that engine.
Reload uses the manifest's sharding/dtype/input settings and requires the saved
world size. Both original and changed input IDs are checked on every rank.
Export and reload share [sharding_export.py](sharding_export.py); the earlier
validation probes remain available for their historical experiments.

This is a fixed-shape, uncached export path. The earlier tiny-model native
results do not qualify pretrained 30B export or cached generation. Large
prefills with padded dispatch or ordered-slot communication can be expensive;
the export path makes no performance claim.

All four combinations passed on eight B300 GPUs with TensorRT 11.4.0.106,
PyTorch 2.13.0+cu130 and Transformers 5.23.0. The model was the tiny random
two-layer Qwen3 MoE checkpoint: eight experts, top-k two, hidden size 128,
intermediate size 64. Each test compared two seven-token inputs against the
full unsharded FP32 reference with unchanged `atol=1e-5, rtol=1e-4`.

| Sharding | Communication | Collectives per rank's full graph | Max absolute logit error | Compile, save, fresh reload |
| --- | --- | --- | --- | --- |
| HF | All-to-all | 4 all-to-alls + 2 all-gathers | `3.43e-7` | Passed |
| Manual | All-to-all | 4 all-to-alls + 2 all-gathers | `3.43e-7` | Passed |
| HF | All-reduce | 2 all-reduces | `2.98e-7` | Passed |
| Manual | All-reduce | 2 all-reduces | `2.76e-7` | Passed |

Every rank had one complete TRT engine. Greedy choices matched for both inputs
before and after saving. Fresh reload used an intentionally nonexistent HF
checkpoint path to confirm it only needs the saved engines and fixtures.
The validation reused the existing local native C++ runtime; it did not rebuild
Torch-TensorRT. See the
four-way results and graph links (local archive: `validation/moe-workflow/results/unified-fourway-export-validation.json`).

A separate eight-GPU routing check passed six cases: one, seven, and seventeen
tokens, each with spread routing or all assignments sent to the last rank.
Both eager and captured adapter execution matched an independent per-token
MLP reference. This checks empty ranks, uneven token partitions, and fully
skewed expert ownership. These edge cases exercise PyTorch execution before and
after capture; the full-model tests above provide native TRT validation.
See [the regression script](validation/check_fixed_all_to_all.py)
and its results (local archive: `validation/moe-workflow/results/fixed-all-to-all-edge-cases-8gpu-v1/report.json`).

The previous all-reduce-only version passed FP32 export/save/reload on two and eight GPUs, including
fresh eight-process reload. Each rank had one complete engine with two MoE
collectives. The maximum observed logit error was `3.06e-7`; greedy choices
matched for both seven-token synthetic inputs. A wrong-world-size launch was
rejected before engine loading. See the
unified export validation (local archive: `validation/moe-workflow/results/unified-sharding-export-validation.json`).

The previous ordered-slot BF16 native checks failed the existing `atol=0.02, rtol=0.02`
comparison in both sharding modes, with maximum absolute errors `0.04956` and
`0.07129` on the two inputs. Eager sharded logits matched the full reference;
TRT greedy choices also matched, but logit closeness failed. The cause is not
isolated. BF16 native export is therefore rejected early, without changing the
tolerance or silently changing an explicitly requested dtype.

This implements the first kernel-optimization slice on
`abose/qwen_moe_offline_kernels`: profile a Qwen MoE block, generate CUDA
or cuTile candidates offline, verify and benchmark them, then test the candidate
in the distributed Torch-TensorRT block. There is no agent in the inference process.

The eight-GPU workflow (local archive: `validation/moe-workflow/README.md`) extends
this lab with pretrained routing traces, a scalable three-pass prefix kernel,
compact eager dispatch, chunked scheduling, and replica slots. Its persistent
workers screen block candidates before validating them in the full pretrained
model with fresh KV caches. The eager compact path and the native TensorRT
path have separate validation results; they are not interchangeable.
It also includes public HF EP backends, return-only communication when inputs
are shared, and validated single-token expert graph replay with an equally
graphed full-model reference. The workflow README records both improvements
and rejected candidates.

The original target is **SiLU(gate) × up inside rank-local experts**. The lab
also compares indexed token dispatch/combine, a CUDA dispatch-index kernel,
and FlashInfer local expert MLPs. The dispatch variants retain the native TRT
communication boundaries; replicated-input variants test different collective
layouts under an explicit replicated-input contract. The packed baseline uses
batched GEMMs. `--blas-backend cublas` (the default) or
`--blas-backend cublaslt` selects the PyTorch eager BLAS preference. TensorRT
selects its own GEMM tactics; this option does not force its implementation.
The starter candidate targets one local activation fusion. The CUDA starter has no claimed performance
advantage over TensorRT's own fusion.

```mermaid
flowchart TB
  P[Profile Qwen EP block on target GPUs] --> W[Shape, dtype, GPU metadata and traces]
  W --> A[External agent CLI writes CUDA and launch config]
  A --> V[Fresh worker: numerics, mutation checks, TRT compilation]
  V --> B[Compare with eager and TRT activation baselines]
  B -->|failure or regression feedback| A
  B -->|shortlist| K[Sealed candidate + CUDA AOT or cuTile JIT QDP op]
  subgraph MD[Existing TRT-MD execution on every rank]
    D[All-to-all token dispatch] --> G[Batched gate/up GEMM]
    G --> S[SiLU × up: baseline or candidate]
    S --> O[Batched down GEMM]
    O --> R[All-to-all return]
    R --> C[Weighted combine and all-gather]
  end
  K --> S
  MD --> E[Dense-reference check + slowest-rank block latency]
  E -->|fails acceptance| A
```

## Requirements and boundaries

- Use this branch's built Torch-TensorRT package, including
  `torch_tensorrt.kernels.cuda_kernel_op`, with standard TensorRT native
  distributed collectives, QDP support, `cuda-core`/`cuda-python`, and CUDA/NCCL.
  Install the matching Transformers version for your Qwen checkpoint.
- The driver uses one **WORLD** parent at compilation and execution. It does
  not cherry-pick PR #4772 or #4829 or claim subgroup support on this branch.
  Its explicit `distributed_context(WORLD, module)` usage is compatible with
  those PRs' parent contracts. Apply their stack separately before expanding
  to TP × EP or DP subgroup parents; revalidate rank mapping and save/load then.
- The native driver covers one fixed-shape Qwen block, FP32/FP16/BF16, with
  evenly divided expert and token counts. The separate eight-GPU eager workflow
  validates the full pretrained model and single-token cached decoding. A full
  pretrained native TRT model export, dynamic batching, quantized weights, and
  speculative decoding are not qualified here. A separate tiny FP32 public-HF
  ordered model passed full native TRT compilation on eight GPUs; the workflow
  README records its fixed-shape, uncached scope.
- Default capacity is guaranteed dropless. Dense padded dispatch can use a lot
  of memory and is not a production token dispatcher. Start at the small default
  dimensions before real Qwen sizes. Reduced-capacity acceptance is rejected.
- The baseline reference owns all experts on each rank for correctness. The
  optional `--hf-model` loader first loads the full checkpoint into host memory
  on each rank, then retains one block; provision memory accordingly.
- FP16/BF16 comparisons use tolerances, not bitwise equality. Performance
  acceptance applies only to the measured block, shape, GPU, and software stack.
  A separate relative L2 limit of 2% prevents tiny outputs passing solely on
  absolute tolerance.
- The newer Qwen router's returned scores/indices are used directly. Applying
  softmax again would change them. Fused metadata may live on the router rather
  than `experts.config`; both layouts are supported. See the
  [Transformers Qwen implementation](https://github.com/huggingface/transformers/blob/v5.4.0/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py).

## cuTile backend

Install `cuda-tile[tileiras]` in the GPU environment to use cuTile (validated
with cuTile 1.8.0). For CUDA candidates, set `CUDA_HOME` to the toolkit root
containing `include/cuda_fp16.h` and `include/cuda_bf16.h` when the toolkit is
not installed at `/usr/local/cuda`. The CUDA
source backend uses NVRTC and AOT QDP. The cuTile backend uses a **JIT QDP plugin**:
the installed TensorRT 11.4 AOT API accepts PTX, while cuTile exports CUBIN or
TileIR. cuTile is therefore called from Python on TensorRT's supplied CUDA
stream. It remains a plugin in the fully compiled TRT graph, but requires the
Python registration and cuTile at execution time. It is not a standalone AOT
engine and engine reload has not been qualified.

Run the baseline workflow below first to create `$RUN/workload.json`.

```bash
python -m moe_kernel_lab seal --backend cutile --dtype bfloat16 \
  --output "$RUN/cutile/candidate.json"
python -m moe_kernel_lab evaluate \
  --candidate "$RUN/cutile/candidate.json" --workload "$RUN/workload.json" \
  --report "$RUN/cutile/evaluation.json"
```

Pass that same manifest to `expert_parallel_qwen_export.py --kernel-candidate`.
The `--backend cuda` default preserves existing CUDA manifests. Both backends
use hashed source snapshots, fixed dtype, and the same numerical/latency gates.
For cuTile, `block_size` is the logical tile size, not CUDA threads per block;
cuTile determines the physical launch. Custom Python source must define
`@cuda.tile.kernel qwen_silu_mul(x, y, width, tile_size)` with the final two
arguments annotated as `cuda.tile.Constant[int]`. Inputs and outputs are flat
contiguous arrays; the launcher owns allocation, stream selection and grid.
Candidate source is executable code and should only be run in the intended
trusted development environment.

The supplied external-agent adapter currently generates CUDA C++ candidates.
cuTile generation can be added to that protocol after validating the backend;
no LLM service or online agent is started by these commands.

## Indexed routing and FlashInfer expert kernels

These opt-in variants compare against the packed-GEMM TRT baseline:

| Option / report name | Dispatch and combine | Local expert computation |
| --- | --- | --- |
| Default / `packed` | Dense masks and einsums | Packed TRT GEMMs and SiLU × up |
| `--indexed-routing` / `indexed` | Scatter/gather; native prefix count | Same packed TRT computation |
| `--cuda-routing` / `cuda_routing` | Scatter/gather; CUDA AOT prefix count | Same packed TRT computation |
| `--scalable-routing` / `scalable` | Scatter/gather; tiled three-pass Triton prefix through JIT QDP | Same packed TRT computation |
| `--aot-scalable-routing` / `aot_scalable` | Scatter/gather; tiled three-pass CUDA prefix through AOT QDP | Same packed TRT computation |
| `--aot-histogram-routing` / `aot_histogram` | AOT prefix with a warp-histogram first pass; each assignment is read once | Same packed TRT computation |
| `--fused-experts` / `trtllm` | Indexed; CUDA prefix if `--cuda-routing` is also set | FlashInfer BF16 routed MoE through JIT QDP |
| `--destination-routing` / `destination` | Static dropless buffers per destination GPU with expert tags | FlashInfer BF16 routed rows through JIT QDP; experimental |
| `--replicated-grouped` / `replicated_grouped` | Full inputs replicated; one FP32 partial-sum all-reduce | Grouped BF16 GEMMs; rejected by full-model accuracy checks |
| `--replicated-ordered` / `replicated_ordered` | Full inputs replicated; one BF16 all-reduce of top-k slots | Grouped BF16 GEMMs; preserves reference top-k reduction order |
| `--replicated-return` / `replicated_return` | Full inputs replicated; one return all-to-all and one all-gather | Grouped BF16 GEMMs; fixed-size top-k slots, experimental |
| `--replicated-scatter` / `replicated_scatter` | Reduce-scatter ordered slots, sum local top-k, all-gather | Same BF16 expert arithmetic; WORLD-only validation |
| `--cutile-slots` | Optional local fusion for `--replicated-return` and/or `--replicated-scatter` | Existing grouped GEMMs, cuTile activation and weighted slot restoration; defaults unchanged |
| `--eager-compact-return` / `compact_return_eager` | Shared inputs; variable-size return and final all-gather | Eager grouped BF16 GEMMs; includes the same router, never compiled as a TRT variant |

When `--scalable-routing` and `--fused-experts` are combined, the FlashInfer
variant also uses the scalable prefix. Destination packing reserves every
source assignment for every destination, so it remains dropless under extreme
skew. It reduces padding when experts-per-GPU exceeds top-k, but still sends
padding and is distinct from the variable-sized eager dispatcher.

`routing.py` replaces the large `[tokens, top_k, experts, capacity]` masks and
dispatch/combine einsums with stable destination indices, scatter, and gather.
It keeps the original router's scores and top-k choices. `route_indices.cu`
computes stable per-expert positions with warp ballots and prefix counts;
`routing_kernel.py` embeds it as an AOT QDP operation. Its eager implementation
is a PyTorch reference; the actual CUDA candidate is tested inside a compiled
TRT engine. The GPU tests assert that such an engine exists.

`fused_experts.py` calls
[`flashinfer.fused_moe.trtllm_bf16_routed_moe`](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_bf16_routed_moe.html),
the BF16 backend described in the
[TensorRT-LLM MoE developer guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md).
It replaces gate/up projection, SiLU × up, and down projection between the two
all-to-alls. It does not replace attention or NCCL transport. Each dispatched
row already belongs to one local expert, so the API receives top-1 assignments
with unit weights. Qwen's original top-k weights are applied after returning
results to the token owners.

Weights are prepared once: HF's `[gate, up]` order becomes `[up, gate]` before
FlashInfer's gated-row permutation and blocked layout. Exact-zero rows are
marked inactive (`expert_id=-1`) to skip padding in the expert GEMMs; this is
valid for the supported bias-free MLPs. Fixed dropless communication buffers
still transfer padding. The adapter requires BF16 CUDA weights, hidden and
intermediate dimensions divisible by 128, and SM100/SM103. Validation here used
B300 (SM103) and FlashInfer 0.7.4. This JIT plugin requires FlashInfer and Python
registration at execution. Save/load and a Python-free engine are not qualified.

From `tools/llm`, with FlashInfer and its dependencies in the GPU environment:

```bash
RUN=/tmp/qwen-fused-experts
mkdir -p "$RUN"
torchtrtrun --nproc_per_node=2 expert_parallel_qwen_export.py --tokens 256 --hidden 2048 --inter 768 --experts 128 --topk 8 --skip-loop --indexed-routing --fused-experts --benchmark --iters 100 --warmup 10 --verify-iters 5 --workload "$RUN/workload.json" --report "$RUN/report.json"
```

`--skip-loop` uses only the packed TRT baseline, avoiding a separate compiled
MLP per expert. Every TRT variant must compile to one TRT engine. The optional
`compact_return_eager` baseline remains eager and is verified separately.
Dispatch variants
export two all-to-alls plus one all-gather; replicated-input variants assert
their corresponding all-reduce or return-only collective counts. Each rank has
a separate timing-cache file.
`accepted_variants` records which candidates pass the measured block gate; it
does not select a default implementation or qualify full-model deployment.

`--cuda-graphs` attempts capture/replay for every TRT variant. Add
`--capture-eager` to compare captured eager with captured TRT; reports record
the selected mode. This is experimental: TensorRT 11.4.0.106 rejected capture
of the distributed baseline with "this TRT engine is not stream capturable."
A standalone routing-plugin graph did replay, but this does not establish
capture support or a speedup for the distributed block. Leave it off on that
build.

Additional tests, from the repository root:

```bash
PYTHONPATH=tools/llm python -m pytest -o addopts='' tools/llm/moe_kernel_lab/tests/test_routing.py -q
PYTHONPATH=tools/llm python -m pytest -o addopts='' tools/llm/moe_kernel_lab/tests/test_routing_gpu.py tools/llm/moe_kernel_lab/tests/test_fused_experts_gpu.py -q
```

The CPU suite checks indexed routing, stable positions, export, and skewed
assignments. GPU tests execute the actual compiled prefix and fused expert
operations, including partially empty and all-zero expert buffers.

## Run the complete path

All commands below run from `tools/llm` in your GPU container. Set `RUN` to a
fresh writable directory. Baseline and candidate comparisons use the same
weights, shape, dtype, routing, and dropless capacity.

```bash
RUN=/tmp/qwen-kernel-run
mkdir -p "$RUN"

# 1. Profile both TRT baselines and produce the actual local activation shape.
torchtrtrun --nproc_per_node=2 expert_parallel_qwen_export.py \
  --tokens 16 --benchmark --profile-dir "$RUN/profile" \
  --workload "$RUN/workload.json" --report "$RUN/baseline.json"

# 2. Test the supplied CUDA implementation before connecting an agent.
python -m moe_kernel_lab seal --dtype bfloat16 \
  --output "$RUN/starter/candidate.json"
python -m moe_kernel_lab evaluate \
  --candidate "$RUN/starter/candidate.json" --workload "$RUN/workload.json" \
  --report "$RUN/starter/evaluation.json"

# 3. Compile the same kernel into every rank's TRT engine, keeping collectives.
torchtrtrun --nproc_per_node=2 expert_parallel_qwen_export.py \
  --tokens 16 --benchmark --kernel-candidate "$RUN/starter/candidate.json" \
  --workload "$RUN/candidate-workload.json" --report "$RUN/distributed.json"
```

`evaluate` exits nonzero on verification, compilation, worker crash, or timeout.
It may exit zero with `decision.performance_pass=false`: a valid kernel is not
necessarily faster. The distributed driver exits nonzero on correctness or
compilation failure and records performance acceptance separately.

The driver compares the candidate with **both** the original per-expert TRT
loop and the packed-GEMM TRT path. It also records dense, loop, and packed eager timings for context. It requires
full compilation, checks exported
communication counts, verifies against the unsharded block on all ranks, then
times rotating variants with synchronized wall latency. Each sample is reduced
with MAX across ranks, outside the timed region. The candidate needs at least
3% lower median latency (`--min-speedup 1.03`) and no p95 regression against the
fastest baseline. Repeat on representative workloads before deciding to deploy;
this threshold is not a statistical confidence interval.

`distributed_block_accepted=true` requires a multi-rank run and passing those
checks. `deployment_accepted` stays false: this block experiment does not validate
full-model serving or engine reload.

## Connect an agent

The adapter accepts an executable and argument list as JSON. It does not assume
an LLM provider or credentials. Supply your agent CLI or a thin wrapper that
reads the task file, calls your selected agent, and waits for its edits:

```bash
python -m moe_kernel_lab tune --workload "$RUN/workload.json" \
  --output "$RUN/tuning" --attempts 3 --timeout 600 \
  --agent-command '["/absolute/path/to/agent-wrapper", "--task", "{task}"]'
```

`{task}` is replaced by an absolute `task.json` path. The subprocess runs in a
fresh attempt directory. The JSON contains the source ABI, actual shape/dtype,
profile paths, constraints, and prior reports. The agent edits `candidate.cu`
and writes `launch.json`, e.g. `{"block_size": 256}`. The runner seals a source
snapshot with a hash, launches a fresh GPU verification process, and sends results
back on the next attempt. Logs, failed attempts, measurements, and the sorted
shortlist remain in that directory. Timeouts terminate the process group.
Run generated code in your usual isolated GPU development environment; a
subprocess is crash isolation, not a security sandbox.

The numerical worker tests random seeds, zero and large finite inputs, odd
widths, block tails, the exact workload shape, and non-default CUDA streams.
It checks shape, dtype, device, input preservation, and an independent sigmoid
reference. It compiles a QDP activation with no PyTorch fallback and compares
against eager and TRT activation baselines. CPU runs cannot qualify a kernel.

Use a shortlisted `candidate.json` with the distributed command above. A
microbenchmark win never automatically replaces the model kernel. To revise
after distributed rejection, point the agent at `distributed.json` and its
profile, then run the tuning/evaluation cycle again. No automatic distributed
job scheduling is included.

## Integration points

- `moe_ep_a2a_wrapper.py`: optional `packed_experts(d)` replaces only the local
  expert loop. Dispatch/return all-to-all, combine, and gather stay here.
- `packed.py`: packs existing SiLU expert weights; GEMMs surround the activation.
- `plugin.py`: registers CUDA source as a torch custom op, fake shape function,
  CUDA eager implementation, AOT QDP plugin, and converter via `cuda_kernel_op`.
  `cutile_plugin.py` provides the cuTile JIT QDP alternative.
  The fixed scalar type is constrained in QDP's supported I/O formats.
- `candidate.py`: source hashes, launch/dtype identity, and manifest validation.
- `harness.py`, `tune.py`: verification, isolated workers, agent feedback.
- `expert_parallel_qwen_export.py`: profiling, WORLD-parent compilation, and
  distributed block acceptance. Agents run only in the offline tools.

QDP's format registration follows the NVIDIA
[AutoTuneCombination API](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/tensorrt.plugin/trt_plugin_autotune/AutoTuneCombination.html).
The FlashInfer whole-expert variant accepts `[E_local, rows, H]` plus prepared
weights and retains the same TRT-MD communication boundaries and gates.

## Tests

From the repository root:

```bash
# CPU numerics, export, failure handling, and real two-process Gloo collectives.
PYTHONPATH=tools/llm python -m pytest -o addopts='' tools/llm/moe_kernel_lab/tests/test_lab.py -q

# GPU: CUDA AOT and cuTile JIT QDP compilation/execution in all three scalar types.
PYTHONPATH=tools/llm python -m pytest -o addopts='' tools/llm/moe_kernel_lab/tests/test_gpu.py -q
```

On macOS, `GLOO_SOCKET_IFNAME=lo0` may be needed for the CPU distributed test.
Gloo tests validate routing/export, not TensorRT/NCCL. Use the two-rank commands
above for the latter. `run_qwen3_sweep.sh` produces separate reports for each
rank/token count and fails immediately on correctness or build errors.

## Initial hardware validation

Validated on two B300 GPUs with PyTorch 2.13.0+cu130, TensorRT 11.4.0.106,
Transformers 5.16.1 and cuTile 1.8.0. The Torch-TensorRT C++ runtime was built
from this checkout with `-O2`; this was a runtime-only source build, not a full
wheel or packaging test. The CPU suite passed 34 tests, and the GPU suite passed
nine tests, including both backends in FP32/FP16/BF16, BF16 zero-copy interop,
and propagation of a failed TensorRT enqueue.

The two-rank runs used the actual Transformers Qwen MoE block with small random
weights: 16 tokens, hidden size 64, intermediate size 128, eight experts and
top-2 routing. This is not a pretrained-checkpoint accuracy result. Both
candidates matched the full unsharded block across five inputs on every rank
(maximum absolute error approximately `3.05e-5`, relative L2 approximately
`0.00303`). Export retained two all-to-alls and one all-gather per variant.

Each candidate was measured alongside both TRT baselines in its own run,
with ten warmups and 50 rotating, synchronized wall-time samples:

| Candidate run | Fastest TRT baseline median / p95 (ms) | Candidate median / p95 (ms) | Performance gate |
| --- | --- | --- | --- |
| CUDA AOT | Packed: 0.468 / 0.521 | 9.333 / 11.294 | Rejected |
| cuTile JIT | Packed: 0.465 / 0.523 | 1.104 / 1.272 | Rejected |

These timings cover the complete distributed block, including host and plugin
overhead; they are not isolated kernel timings. The cause of the candidate
overhead has not been established. Neither starter qualifies as an optimization
on this workload. Keep the packed baseline while profiling the candidate paths
and testing representative shapes. No full-model serving, reload qualification,
or external LLM-agent run is included in this validation.

The validation required two supporting fixes: BF16 QDP tensors now expose a
zero-copy PyTorch view of their 16-bit storage, and the C++ runtime checks
`enqueueV3` failures instead of returning unwritten output buffers. The GPU
suite includes regressions for both.

## Routing and fused-expert measurements

Two B300 GPUs, BF16, PyTorch 2.13.0+cu130, TensorRT 11.4.0.106, FlashInfer
0.7.4. This is a randomly initialized Qwen MoE block with 256 tokens, hidden
size 2048, intermediate size 768, 128 experts, and top-8 routing; it is not a
pretrained-checkpoint or full-generation result. Both runs check five inputs
against the unsharded block on every rank. Each variant is one TRT engine
with two all-to-alls and one all-gather. CUDA graph mode is off.

Each sample measures synchronized wall latency and uses the slowest rank.
Variants rotate within a run, after ten warmups. Run 1 has 50 samples and
run 2 has 100. Compare variants within each run; separate runs have different
absolute latency.

| Variant | Run 1 median / p95 (ms) | Run 2 median / p95 (ms) |
| --- | --- | --- |
| Packed TRT baseline | 6.144 / 6.353 | 5.502 / 5.540 |
| Indexed routing + packed TRT | 5.881 / 5.925 | 5.305 / 5.406 |
| Indexed routing + FlashInfer experts | 5.913 / 5.940 | 5.325 / 5.480 |
| Packed eager reference | 4.511 / 4.543 | 4.493 / 4.535 |

Indexed routing and indexed routing plus FlashInfer each passed the 1.03×
speedup/no-p95-regression gate against the packed TRT baseline in both runs.
FlashInfer did not improve on indexed routing alone. Packed eager was also
faster than these TRT variants, so there is no overall TRT speed advantage
over that reference on this shape. No variant is enabled by default.

All three TRT variants had maximum absolute error 0.0078125. Worst relative
L2 was 0.006216 (FlashInfer); verification used atol=rtol=0.01 plus the
independent 0.02 relative-L2 limit.

Smaller-workload experiments did not establish a gain: with 128 tokens,
hidden size 512, intermediate size 1024, eight experts and top-2 routing,
indexed routing was below the 3% gate. The CUDA prefix variant passed
numerically but took 8.867 ms versus 0.490 ms packed in its paired run.
Its standalone profile showed roughly 1.7 microseconds of CUDA kernel work
but about 9 ms in the host execution call. The exact host-overhead cause is
unconfirmed. Standalone CUDA graph replay reduced that overhead; the full
distributed engine rejected capture, so this is not a usable block speedup.

The final CPU/export suite passed 40 tests with one CPU-only failure-path
test skipped because GPUs were visible. That test passed separately with
CUDA hidden and the CPU-only import path. The actual compiled CUDA prefix
tests passed twice; the compiled FlashInfer test passed for random, partially
empty, and all-zero expert buffers. Early prefix runs that fell back to
PyTorch were superseded by tests requiring a real TRT engine. Engine reload,
pretrained accuracy, TP × EP, and end-to-end serving remain unqualified.

## Profiling follow-up: two GPUs

The eager gap comes primarily from prefix-count routing. The current cumsum
converter builds a TensorRT loop. With 128 local tokens and top-8 assignments,
the indexed route scans 1024 rows; CUPTI recorded 1024 repeated Move/Add
kernels. On rank 0, routing/dispatch took about 1.81 ms of traced GPU work
versus 0.36 ms in indexed eager. TRT expert computation plus layouts was
already faster: about 0.27 ms versus 0.46 ms.

Two equivalent index calculations were tested as diagnostic variants, retaining
the same packed expert GEMMs, buffers, collectives, and numerical checks:

| Variant | First paired run median / p95 (ms) | Repeat median / p95 (ms) |
| --- | --- | --- |
| Original indexed TRT | 5.317 / 5.364 | 6.023 / 6.183 |
| TRT: count per token, then scan | 3.952 / 3.985 | 4.003 / 4.032 |
| TRT: matrix prefix | 3.736 / 3.769 | 3.707 / 3.737 |
| Fastest measured eager (indexed + FlashInfer) | 4.122 / 4.148 | 4.117 / 4.145 |

Both runs used 100 rotating samples after ten warmups, reporting MAX wall
latency across ranks. Tracing was separate. The matrix-prefix variant reduced
latency by 9.4–10.0% against the fastest measured eager variant and passed the
1.03×/p95 gate in both runs. The shorter scan beat eager but missed that margin
in the repeat. Absolute original-TRT timings varied between runs; comparisons
are paired within each run.

Top-k selects each expert at most once per token, so counting per token reduces
the scan length from 1024 to 128 without changing stable positions. The matrix
form replaces the scan with a lower-triangular matrix multiply. It uses O(T²)
storage and is a bounded fixed-shape experiment, not a general scan algorithm.
Both variants matched the original indices exactly in 32 CPU cases and passed
five full-block inputs on each GPU. The matrix result retains max absolute
error 0.0078125 and relative L2 0.004004 against the unsharded reference.

Communication remains the larger shared cost after fixing routing. The local
NCCL probe reports PHB topology and SHM/direct/direct channels for GPU 0↔1,
although the physical NVLink ports report active. The exact 64 MiB all-to-all
buffer takes about 1.6 ms per call in isolation. A 16× smaller payload takes
about 0.14 ms; implementing compact dropless routing is separate work. No
driver, fabric, or NCCL settings were changed.

These experiments use physical GPUs 0 and 1 on the eight-GPU host. They do not
validate eight-rank scaling. Diagnostic scripts and raw evidence are in the
lab's `validation/trtllm-optimization` directory; the main summary is
`breakdown/REPORT.txt`. Production routing defaults remain unchanged.
