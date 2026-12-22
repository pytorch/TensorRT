# Direct Torch-TensorRT optimization reference

## Candidate evaluator

`scripts/evaluate_candidate.py` only orchestrates existing APIs:
`torch.export.export` → `torch_tensorrt.dynamo.compile_with_report` (which runs
`analyze`) → `torch_tensorrt.verification.validate` against the original model
→ `torch_tensorrt.verification.benchmark` on the main sample.

| Option | Purpose |
| --- | --- |
| `--model`, `--inputs` | `file.py:function` factories; `--model-kwargs`/`--inputs-kwargs` take JSON or `@file` |
| `--settings` | `compile_with_report` keyword settings (JSON or `@file`); unknown keys fail the compile stage |
| `--candidate` | candidate module, repeatable, imported in order before export and compile |
| `--cudagraphs` | validate and benchmark under `torch_tensorrt.runtime.enable_cudagraphs` |
| `--atol`, `--rtol`, `--seed` | validation contract (default `1e-3`, `1e-3`, `0`) |
| `--benchmark-sample`, `--warmup`, `--iterations`, `--repeats` | benchmark protocol (default `0`, `20`, `100`, `3`) |
| `--incumbent`, `--min-improvement` | compare with the current best result JSON (default threshold `0.02`) |
| `--skip-benchmark`, `--diagnostics-dir` | correctness-only run; write exported/lowered/partitioned graphs |
| `--profile`, `--profile-iterations`, `--profile-top` | CUDA kernel-time breakdown of the compiled module on the benchmark sample (default `20` iterations, top `30` kernels) |
| `--save-artifact` | stage an ExportedProgram, validate and benchmark the reloaded program, then publish it atomically; with an incumbent, publishing requires `comparison.exceeds_noise` |

Keep the protocol options identical across every candidate in one search.

A candidate module can:

- register decompositions, lowering passes, or `triton_op` kernels at import;
- define `transform_model(model) -> nn.Module` to rewrite a deep copy of the
  model before export, for Python-level code (for example an unrolled loop)
  that is impractical to pattern-match after export. Requires an `nn.Module`
  model factory;
- define `transform_exported_program(ep) -> ExportedProgram` to rewrite the
  exported graph. The reference model is never transformed.

Debug builds of the C++ runtime enable per-engine profiling by default, which
can dominate latency; the evaluator disables it on every engine before
validation and benchmarking (`profiling_disabled_engines` in the result).

Each evaluation builds with a fresh TensorRT timing cache in a temporary
directory, so tactic selection and build time never depend on earlier
evaluations. Passing `timing_cache_path` in `--settings` uses that file
instead (faster rebuilds, but results then depend on its history; never share
one file between concurrent evaluations).

The exit code is `0` only when every stage succeeds.

### Settings the evaluator cannot pass

`--settings` is plain JSON, so only bool, number, string, list, and null
values reach `compile_with_report`. Known gaps in this version:

- `engine_capability` and `device` expect objects, `custom_engine_cache` and
  `autocast_calibration_dataloader` are Python objects: not supported;
- `enable_autocast` is rejected by the report APIs;
- `target_compute_capabilities` is TensorRT-RTX only;
- `torch_executed_ops` needs fully qualified names such as
  `"torch.ops.aten.relu.default"`; a short name like `"aten.relu.default"` is
  accepted but has no effect, so confirm the operator in
  `graph.pytorch_operators`;
- compile inputs are the first sample's tensors; `Input(min, opt, max)`
  ranges cannot be passed, so dynamic shapes must come from an
  `ExportedProgram` with dynamic dimensions.

When a setting has no visible effect in `effective_settings` or `graph`,
treat the candidate as not evaluated rather than as "no improvement".

### Result JSON

- `status`: `succeeded` or `failed`; `failed_stage`: one of `load`,
  `capture`, `candidate`, `compile`, `validation`, `benchmark`, `artifact`; `error`:
  type, message, and traceback tail.
- `settings` (requested) and `effective_settings` (from the compilation
  report), `candidates`, `cudagraphs`, `samples`, `timing_cache` (`fresh` or
  the explicit path), `profiling_disabled_engines`.
- `environment`: interpreter path, `sys_prefix`, `virtual_env`, Python,
  torch, Torch-TensorRT, CUDA, TensorRT, transformers and Triton versions,
  GPU name and compute capability. Compare two results only when their
  environments match. A source build shows a local version suffix (for
  example `2.16.0.dev0+<commit>`); whether it is a debug build is only visible
  in the log prefix `[Torch-TensorRT - Debug Build]`.
- `profile` (with `--profile`): `kernel_ms_per_call`, `kernels_per_call`, and
  `top_kernels` (`name`, `ms_per_call`, `launches_per_call`, `share`), or
  `error` when profiling failed; a profiling failure does not fail the
  evaluation.
- `graph.coverage`, `graph.partitions`, `graph.tensorrt_partitions`,
  `graph.tensorrt_operators`, `graph.pytorch_operators`,
  `graph.unsupported_operators`: evidence that a rewrite or kernel changed
  what TensorRT executes. Also written for compile failures when analysis
  completed.
- `engines`: per-engine build status and build seconds.
- `model_fingerprint` (benchmark runs): digest of the original factory and its
  arguments, model structure, and tensor state, recorded before candidate hooks.
  When an eager model needs `transform_model` before `torch.export` can trace
  it, benchmark-only runs record `model_fingerprint_error` instead and cannot be
  used with `--incumbent` or `--save-artifact`.
- `validation`: `passed`, tolerances, sample counts, worst absolute/relative
  error, and `failed_outputs` (sample id, output path, reason).
- `latency_ms`: `metric` (`device`, or `wall` when device timing is
  unavailable), `timing_target` (`compiled_module` or `exported_program`),
  benchmark sample and its `input_fingerprint`, seed, warmup,
  iterations, repeats, `median` of the repeat medians, `repeat_medians`, and relative
  `spread = (max - min) / median`.
  For TensorRT engines, the evaluator uses the engine's CUDA device for timing
  even when the sample has no CUDA tensors, including zero-input engines.
- `reference_latency_ms`, `speedup_vs_reference`: eager reference timing
  (measured once on the first benchmark repeat) for context only; never use it
  to select candidates.
- `artifact` (with `--save-artifact`): absolute path, format, byte size,
  whether validation preceded publication, and whether the winning latency used
  CUDA Graphs. The corresponding result JSON remains the rebuild/deployment record
  for settings, candidate modules, environment and runtime options.
  Evaluation uses the staged, reloaded artifact, not the raw compiler result.
  It retains the input contract and reuses the compiled engines without a
  second build. Example tensors contain metadata only. Artifact preparation
  fails if a candidate changes the input contract or if an input check cannot
  be carried into the deployment graph. The result JSON is written atomically
  before replacing the artifact, so a report write failure leaves the previous
  artifact intact. If the artifact replacement fails, the report records that
  failure. The two paths are not a single atomic filesystem transaction.
- `comparison`: `speedup = incumbent_median / candidate_median`,
  `noise_threshold = max(min_improvement, 2 × max(candidate spread, incumbent spread))`,
  and `exceeds_noise = speedup > 1 + noise_threshold`. The evaluator rejects
  an incumbent whose original model fingerprint, environment, samples, tolerances, timing metric or
  target, benchmark sample, input fingerprint, seed, warmup, iterations, or
  repeats differ. The input fingerprint covers the measured input's structure,
  tensor metadata (including shape), and exact values. Rerun incumbents that
  did not record both fingerprints.
  Older evaluator results without a timing target are raw compiled-module
  timings. Confirm the baseline and winner both with `--save-artifact` so
  their timing targets match. Settings, candidate modules, and CUDA Graphs
  may differ because they are optimization variables.

### Runtime candidates

`--cudagraphs` removes per-call launch overhead and often helps graphs with
many small engines or PyTorch fallback segments. Retain it only when the
deployment runs the module under `enable_cudagraphs` with static input
addresses and shapes.

## Capture and compile

Prepare representative inputs on the target device and in the intended dtype.
Prefer an `ExportedProgram` when deployment uses `torch.export`; retain its
dynamic-shape constraints.

Compile with explicit settings so candidates differ only in the intended
variable. Start with settings that can directly change TensorRT's selected
kernels:

- `optimization_level`: higher values search longer for faster tactics;
- `num_avg_timing_iters`: increase when tactic measurements are noisy;
- `workspace_size`: raise a real workspace cap when it excludes useful tactics;
- `tiling_optimization_level` and `l2_limit_for_tiling`: measure on workloads
  where TensorRT tiling optimization is available;
- `max_aux_streams`: measure independent branches against the extra memory use;
- `disable_tf32`: for FP32 models, compare TF32 speed against required accuracy;
- `sparse_weights`: enable only when weights have supported structured sparsity.

Tune graph structure or partitioning only when analysis identifies the matching
condition:

- `min_block_size` and `use_fast_partitioner` for fragmented hybrid graphs;
- `enable_experimental_decompositions` for unsupported operators;
- `decompose_attention` for attention shapes the fused converter handles poorly;
- `fold_shared_kv_attention` for static multi-query attention;
- `deduplicate_weights` for shared weights or unrolled repeated modules;
- `collapse_high_rank_permutes`, `convert_antialiased_resize`, and
  `replace_interleave_stack_with_cat` only for those exact graph patterns;
- `enable_resource_partitioning`, `cpu_memory_budget`, and `max_partition_size`
  when build memory forces engine splitting.

On TensorRT builds with Global Performance Tuning, `tune_build_routes` plus a
bounded `tuning_search` and `tuning_timeout_s` can search build routes after the
ordinary settings above have a stable baseline.

Do not treat compatibility, memory-management, and semantic controls as generic
latency knobs: `require_full_compilation`, `truncate_double`,
`assume_dynamic_shape_support`, `version_compatible`, `hardware_compatible`,
fallback controls, engine caches, `offload_module_to_cpu`, and
`release_weights_after_build` should be set by deployment or memory
requirements.
`use_fp32_acc` is primarily an FP16 accuracy control and can reduce performance;
it has no effect on FP32 or BF16 inputs.

Use only settings present in the installed Torch-TensorRT version. Do not
silently ignore unknown settings.

Inspect compiler diagnostics or dry-run reports for:

- unsupported operators;
- partition count and boundaries;
- graph breaks and fallback regions;
- unexpectedly small TensorRT partitions;
- dtype conversions and host/device transfers.

## Validation

Validate eager/exported and compiled outputs with identical samples. Check:

- output pytree structure;
- shapes and dtypes;
- finite values;
- absolute and relative errors;
- every dynamic profile sample when shapes are dynamic.

Choose tolerances from the model's numerical contract and dtype. A candidate
that needs a looser tolerance must justify that change independently.

For reduced precision, TensorRT's own baseline error sets the floor: run the
baseline with `--skip-benchmark`, read `validation.max_abs_error` and
`failed_outputs`, and agree the tolerance with the user before searching.
Near-zero outputs make `max_relative_error` very large; the pass test is
`|a - b| <= atol + rtol * |b|`, so `atol` governs those elements. Keep the
baseline's worst error in the report and compare every candidate with it.

## Benchmarking

Use the same protocol for baseline and candidates:

- one target GPU and software environment;
- identical inputs, seed, and batch size;
- the same warmup and measured iteration counts;
- synchronization around each measured invocation;
- the same timing scope;
- median as the primary latency statistic.

Report min, median, mean, upper percentiles, and measurement count when useful.
Calculate candidate-relative speedup as:

```text
baseline compiled median / candidate compiled median
```

Do not substitute eager-versus-compiled speedup for this comparison.

### Kernel-time breakdown

When graph and partition evidence do not explain where time goes, re-run the
incumbent's exact command with `--profile`. The evaluator profiles the same
compiled module it validated (engine profiling disabled, under
`--cudagraphs` when requested) on the benchmark sample, after the benchmark
(or after validation with `--skip-benchmark`), so profiling never affects
`latency_ms`. `evaluate` is the shell function defined in
[examples.md](examples.md):

```bash
evaluate --settings @runs/s3.json --candidate candidates/a_v1.py \
  --profile --skip-benchmark --output runs/03_profile.json
```

Do not write a separate profiling script: it would rebuild the engine outside
the shared protocol.

Read `profile.top_kernels` and group related kernels (for example many small
FP32 GEMMs, or `__myl_*` fused pointwise kernels with matching op names).
A candidate is justified when it targets a measurable share; the largest share
is often bandwidth-bound GEMMs that a kernel cannot beat.

### Custom decomposition

Register one targeted decomposition with the public API:

```python
import torch
from torch_tensorrt.dynamo.lowering import (
    TORCH_TRT_DECOMPOSITIONS,
    register_torch_trt_decomposition,
)


@register_torch_trt_decomposition(
    torch.ops.aten.example.default, registry=TORCH_TRT_DECOMPOSITIONS
)
def example_decomposition(x):
    # Return semantically equivalent supported ATen operations.
    ...
```

Always pass `registry=TORCH_TRT_DECOMPOSITIONS`: without it the function is
registered in PyTorch's global table, which Torch-TensorRT does not read, so it
is silently never used. A registration overrides a PyTorch decomposition that
Torch-TensorRT enables, but raises `duplicate registrations` when the operator
is already in `TORCH_TRT_DECOMPOSITIONS` (check `op in TORCH_TRT_DECOMPOSITIONS`
first). Confirm the target operator is gone from `graph.pytorch_operators` and
`graph.tensorrt_operators` after the rewrite.

Match the target operator schema exactly. Preserve dtype, shape, broadcasting,
aliasing, and dynamic-shape behavior. Prefer ATen operations already shown as
supported by baseline analysis.

### ATen lowering pass

Register one post-lowering pass without an index:

```python
import torch
from torch_tensorrt.dynamo.lowering.passes import (
    clean_up_graph_after_modifications,
)
from torch_tensorrt.dynamo.lowering.passes._aten_lowering_pass import (
    _aten_lowering_pass,
)


@_aten_lowering_pass
def rewrite_pattern(gm, settings):
    del settings
    changed = False
    # Match conservatively and edit gm.graph.
    if changed:
        return clean_up_graph_after_modifications(gm)
    return gm
```

Use the `(gm, settings)` signature. Match exact `node.op`, `node.target`,
argument structure, dtype, and shape preconditions. Copy relevant metadata to
new nodes. Preserve graph I/O and call cleanup after edits.

Both registration APIs are process-global. Put each candidate in its own file
and evaluate it with `--candidate`; confirm in `graph` that the intended
operators disappeared or moved into a TensorRT partition.

### Triton kernel candidate

Generate a kernel only for a concrete hotspot shown by the graph or the
kernel-time breakdown: an operator left in PyTorch (each one splits engines),
or a chain of pointwise, reduction, normalization, or small matmul kernels
that TensorRT does not fuse. Start from
[templates/triton_fusion_candidate.py](templates/triton_fusion_candidate.py).
A candidate has:

1. a `@triton.jit` kernel whose runtime parameters are ordered
   `(input_ptrs..., extra_scalars..., output_ptrs...)`, masking every load and
   store;
2. `meta_fn` (shape/dtype inference; its type hints define the op schema) and
   `eager_fn` (the same kernel launched from PyTorch);
3. one `torch_tensorrt.kernels.triton_op(...)` call with a unique versioned
   name such as `agent_candidate::<pattern>_v<n>`, which registers the custom
   op, the TensorRT AOT QDP plugin, and its converter;
4. a way to put the op in the graph: a targeted `_aten_lowering_pass` that
   replaces exactly the matched pattern and checks dtype and constant
   arguments, or a `transform_model` that calls the op from rewritten model
   code when the pattern is easier to replace at the source level.

Prerequisites and limits:

- Triton `>=3.5.0` and a TensorRT build with `tensorrt.plugin` (QDP) support;
- one fixed `signature`/`constexprs` per op, so one dtype per registration;
  register another op for another dtype;
- the op is not lowered into `hardware_compatible=True` engines;
- `meta_fn` must describe contiguous outputs with the compiled dtypes, and
  launch grids and scalars must be valid for every shape in the profile;
- the kernel must fit the target GPU's resources (shared memory, registers)
  for every `constexprs` configuration you register. Launch the eager path
  for each configuration on the target GPU; an `OutOfResources` error there
  means that configuration must not be registered. Dispatch only the shapes
  that were validated to the kernel and fall back to the previous
  implementation for the rest.

Tune block size and warps offline over a bounded set (for example
`BLOCK ∈ {128, 256, 512}`, `num_warps ∈ {4, 8}`) with
`tools/benchmark_triton_op.py` or by evaluating a few versioned candidates,
then keep one fixed configuration. Do not use runtime `triton.autotune`.

In `eager_fn`, Triton's JIT inspects runtime pointer addresses to add
16-byte alignment hints automatically, whereas `triton_op` AOT compilation
defaults to `pointer_alignment=None` (element-size alignment only; constant
`i32` extras divisible by 16 at build time are already specialized
automatically). Leave `pointer_alignment` unset by default: although standalone
TensorRT buffers are aligned, an engine can pass a plugin a view at an odd byte
offset of a shared buffer (for example from an eliminated `cat`/`slice` or an
unaligned caller I/O view), where 16-byte-specialized PTX loads/stores
(`ld.global.v4`) would fault with `CUDA_ERROR_MISALIGNED_ADDRESS`. Only pass
`pointer_alignment=16` when the surrounding graph and every shape in the
deployment profile rule out unaligned views.

Accept the kernel only when the result shows the new op in
`graph.tensorrt_operators`, the replaced ops gone, validation passing against
the original model, and `comparison.exceeds_noise`.

## Failure classification

The evaluator's `failed_stage` maps to:

- `load`: factory path or import error.
- `capture`: model or inputs cannot be built, or `torch.export` fails.
- `candidate`: candidate module raises on import, `transform_model` or the
  export of the rewritten model fails, or the exported-program rewrite fails
  (invalid source, wrong API, incomplete rewrite).
- `compile`: unknown setting, partition, conversion, or engine build failure.
- `validation`: output structure, dtype, shape, or values differ from the
  original model.
- `benchmark`: timeout, OOM, unusable measurements, or a bad `--incumbent`.
- `artifact`: an incompatible deployment input contract, a staging, reload or
  publication error, or comparison results that do not exceed the incumbent's
  noise threshold.

An OOM in any stage first warrants checking `nvidia-smi` for other processes
on the GPU, including duplicate evaluations, before changing the candidate.

A selection failure (retaining a change whose `comparison.exceeds_noise` is
false, or comparing against eager instead of the incumbent) is an agent error,
not a script stage.

Use the smallest corrective change supported by report evidence. Do not broaden
a rewrite merely to make compilation pass.
