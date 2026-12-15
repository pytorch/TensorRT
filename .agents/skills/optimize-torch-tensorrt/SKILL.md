---
name: optimize-torch-tensorrt
description: Searches for the lowest runtime-latency Torch-TensorRT engine for a user's model and inputs by tuning compilation settings, rewriting the graph with decompositions or lowering passes, and generating Triton kernels, validating every candidate against the original model and benchmarking it in a fresh process. Use when a user asks to compile, optimize, speed up, validate, benchmark, decompose operators, write lowering passes, or generate kernels for Torch-TensorRT.
---

# Optimize Torch-TensorRT

Goal: given a model, inputs, and requirements, return the numerically valid
Torch-TensorRT artifact with the lowest measured runtime latency. Use the
repository's existing APIs (`torch.export`, `torch_tensorrt.dynamo.analyze`,
`compile_with_report`, `torch_tensorrt.verification.validate`/`benchmark`,
lowering passes, `torch_tensorrt.kernels.triton_op`). Treat reports,
validation results, and measurements as evidence; never infer success from
graph coverage alone.

## Scope and limits

- The model must be capturable with `torch.export`. Models that only run
  through `torch.compile(backend="tensorrt")` are not supported by the
  evaluator; say so instead of hand-rolling another pipeline.
- Dynamic shapes: provide an `ExportedProgram` with dynamic dimensions from
  the model factory and one validation sample per deployment shape point.
  Any rewrite that branches on a shape (chunk sizes, tile sizes, kernel
  dispatch) must be validated on every sample, and benchmarked at each shape
  point the user cares about, not only the main sample.
- Value specialization: the same applies to input values. A rewrite that
  treats an input as fixed or precomputes results for a set of its values
  (diffusion timesteps, position tables, a fixed cache length, scalar flags)
  must be validated with one sample per value it handles, and must fall back
  to the original implementation for other values.
- Large models: the evaluator keeps idle reference weights and mutation
  snapshots on CPU so validation and benchmarking hold at most one active GPU
  copy at a time, while compilation still copies the exported program (and,
  for `transform_model` candidates, the model). Check GPU and host memory
  before starting; use memory settings (`offload_module_to_cpu`,
  `release_weights_after_build`, resource partitioning) when memory is
  constrained, or ask the user when they do not fit. Engine builds can take
  tens of minutes, so express the budget in wall time as well as candidates.
- Out of scope: quantization (INT8/FP8 calibration), multi-GPU and
  distributed engines, and stateful multi-step objectives such as decode
  loops with KV caches unless the user defines one callable step to measure.

## 1. Fix the task contract

Before any candidate, record (ask the user only for what cannot be inferred):

- model and how to build it; representative inputs and dtype;
- dynamic-shape samples, if shapes vary at deployment;
- validation tolerance (`atol`/`rtol`); see below for reduced precision;
- whether PyTorch fallback is allowed or `require_full_compilation` is needed,
  and other deployment requirements (runtime, hardware/version compatibility,
  acceptable engine build time);
- search budget: maximum candidates and wall time. Default: 8 candidates.

Tolerance: `1e-3`/`1e-3` is a reasonable FP32 default. For FP16, BF16, or
other reduced precision, first run the baseline with `--skip-benchmark`,
read its `validation.max_abs_error`, and agree on a tolerance with the user
that the deployment can accept. If the user's quality metric is task-level
(for example top-1 agreement), say that logit tolerances are only a proxy.
A candidate whose worst error clearly exceeds the baseline's is suspect even
when it passes.

Undefined outputs: some outputs have no defined value, such as padded
sequence rows or unwritten parts of an empty buffer, and differ arbitrarily
between eager and TensorRT. Do not loosen the tolerance to cover them; that
disables validation for every other element. Instead, wrap the model in the
factory so those elements are set to a constant before comparison, only when
all of these hold:

- the mask comes from the model's own inputs (for example its attention
  mask) or from positions the downstream consumer provably ignores, never
  from where the errors are large;
- the unmasked elements pass the original tolerance, and the elements over
  it all lie inside the mask (check this once on the baseline);
- the final report states what was masked and why, in the tolerance item.

Runtime latency is the only default objective; correctness and deployment
requirements are hard constraints. With several input samples, benchmark one
main sample (`--benchmark-sample`, default the first) and use all samples for
validation. Optimize weighted or worst-case latency only when the user asks.

## 2. Set up a working directory

The `torch-tensorrt` wheel does not install this skill. Use the skill directory
from a Torch-TensorRT checkout (`.agents/skills/optimize-torch-tensorrt/`), or
copy that entire directory to `~/.cursor/skills/optimize-torch-tensorrt/` to
use it from other model repositories. `SKILL_DIR` below is the absolute path
to the directory containing this `SKILL.md`.

Treat the skill directory as read-only. Put all generated files in a working directory
outside the repository, or in a directory the repository ignores, never in
tracked source (for example `<workdir>/factories.py`, `<workdir>/candidates/`,
`<workdir>/runs/`). Ask the user when no location is given. Copy templates
there before editing them, and call the evaluator by its absolute path.

Run every evaluation with the interpreter's absolute path (for example
`/path/to/env/bin/python`), not a bare `python`. Do not activate virtual
environments in a shell that later commands reuse: an activation left behind
silently switches the interpreter and packages of later evaluations. When a
model needs packages that conflict with the main environment, give it its own
environment and its own interpreter path. Check `environment` in each result
JSON before comparing two results; results from different environments are not
comparable.

Write two factory functions the evaluator can import:

```python
# <workdir>/factories.py
def make_model(**kwargs):       # -> nn.Module (eval, on device) or ExportedProgram
    ...
def make_inputs(**kwargs):      # -> tuple | InputSample | list[InputSample]
    ...
```

`InputSample.sample_id` values must be unique. Return an `ExportedProgram`
from `make_model` when deployment already uses one with dynamic shapes;
otherwise the evaluator exports the module with the first sample.

## 3. Evaluate every candidate with the script

[scripts/evaluate_candidate.py](scripts/evaluate_candidate.py) is the single
entry point. Each invocation is a fresh process that loads the factories,
imports candidate modules, exports, runs `compile_with_report` with a fresh
TensorRT timing cache, disables debug-build engine profiling, validates
against the **original** model on every sample, benchmarks the main sample
`--repeats` times, and writes one JSON result (also on failure):

```bash
cd /absolute/path/to/workdir
SKILL_DIR="$HOME/.cursor/skills/optimize-torch-tensorrt"  # or the checkout's skill directory
/absolute/path/to/env/bin/python \
  "$SKILL_DIR/scripts/evaluate_candidate.py" \
  --model factories.py:make_model --inputs factories.py:make_inputs \
  --settings '{"min_block_size": 1}' --output runs/00_baseline.json
```

Read `status`, `failed_stage`, `error`, `graph`, `engines`, `validation`,
`latency_ms`, and `comparison`. Field meanings are in
[reference.md](reference.md#result-json). Do not hand-roll
compile/validate/timing code for candidates; the shared script keeps the
protocol identical across attempts.

- Numerical validation always uses the original eager or exported model as
  the reference. Never validate against the incumbent, which would let
  retained changes accumulate error.
- Run one evaluation at a time per GPU, with no other work on that GPU, and
  run long evaluations in the background instead of starting duplicates.
  Concurrent jobs distort timings and can run out of memory.
- Do not set `timing_cache_path` or engine-cache reuse settings during a
  search: a shared cache makes tactic selection and build time depend on
  earlier evaluations.
- Source builds of Torch-TensorRT may be debug builds (log prefix
  `[Torch-TensorRT - Debug Build]`). The evaluator removes their profiling
  overhead, but host code stays unoptimized; prefer a release build for
  final numbers and state which build was used.

## 4. Search loop

1. **Baseline**: run the script with the deployment settings. This result is
   the first incumbent. If it fails, fix the contract (inputs, settings,
   fallback, tolerance) before optimizing.
2. **Pick one candidate from evidence**, in this default order. Skip a class
   when the evidence points elsewhere:
   1. compilation settings most relevant to the model (for example
      `optimization_level`, TF32, workspace, aux streams), or runtime options
      such as `--cudagraphs` when per-call overhead dominates small engines;
   2. graph changes when `graph` shows unsupported operators, PyTorch
      fallback, fragmented partitions, or an inefficient pattern: an existing
      decomposition or partition setting first, then one targeted
      decomposition, lowering pass, or exported-program rewrite. When the
      inefficiency comes from Python-level model code that export expands
      into a large, hard-to-match subgraph (unrolled loops, materialized
      branches, redundant copies), rewrite that code with `transform_model`
      instead of pattern-matching the exported graph;
   3. a Triton kernel for a concrete hotspot: an operator left in PyTorch, or
      a chain of small kernels that TensorRT does not fuse.
3. **Locate time when the graph is not enough.** Before writing a kernel, or
   when graph and partition evidence do not explain the latency, re-run the
   incumbent with `--profile` (add `--skip-benchmark` when its latency is
   already known) and read `profile.top_kernels`. Pick the candidate from the
   largest attributable share, not from guesses. Compare
   `profile.kernel_ms_per_call` with `latency_ms.median`: profiler overhead
   inflates the kernel total by up to about 10%, so only a latency clearly
   above the kernel total indicates host or launch overhead, which
   `--cudagraphs` targets. Use shares to rank kernels, not absolute times.
4. **Change one major variable** relative to the incumbent. No Cartesian
   sweeps over settings. Exception: a setting the change needs to be
   numerically correct (not merely faster) belongs to the same candidate; for
   example a rewrite that turns elementwise work into FP32 matmuls may need
   `disable_tf32`. State the coupling in the report.
5. **Pre-check rewrites and kernels in eager mode.** Compare the replaced
   function or op against the original on random and representative inputs,
   including shapes that take fallback paths. Fix mismatches before spending
   a full compile; this check does not replace the evaluator's validation.
   Use real activations where possible (capture the inputs of the replaced
   function from one forward pass of the model): random inputs can hide
   ill-conditioned cases. An eager check with TF32 enabled does not predict
   TensorRT's TF32 tactics; only the evaluator settles precision questions.
6. **Evaluate** with the incumbent's settings and accepted candidate modules
   plus the one change, passing `--incumbent <incumbent.json>`.
7. **Accept** only when `status == "succeeded"`, the intended `graph` change
   is visible (for rewrites/kernels), and `comparison.exceeds_noise` is true:
   speedup over the incumbent above
   `max(--min-improvement, 2 × max repeat spread)`. Otherwise reject and keep
   the incumbent. If a candidate misses only because one repeat inflated the
   spread, you may re-run it once with the identical protocol; decide on the
   re-run and report both results. Re-run a candidate at most once, and apply
   this rule to every candidate, not only to those you want to accept.
8. **Stop** when the budget is exhausted, or after 3 consecutive rejected
   candidates, or when no evidence-backed candidate remains (for example the
   remaining time is in bandwidth-bound GEMMs TensorRT already runs well).
9. **Confirm**: re-run the baseline and the winner back to back with the same
   protocol, passing `--save-artifact` with separate destinations on both runs
   and `--incumbent <baseline rerun>` on the winner run. This compares the same
   timing target: each staged ExportedProgram is reloaded before validation and
   timing. The winner is only published if it exceeds the noise threshold.
   Otherwise return the baseline and do not retain a candidate artifact.

## 5. Generated code

- Candidate modules are imported in `--candidate` order. Decompositions,
  lowering passes, and `triton_op` kernels register globally, which is why
  each candidate runs in its own process; never import candidates into a
  long-lived session.
- `transform_model(model)` receives a deep copy of the reference and requires
  an `nn.Module` model factory. Later candidates see earlier rewrites, so
  check for the expected previous state and raise when it is missing.
- Give every generated custom op and pass a unique, versioned name
  (`agent_candidate::<pattern>_v<n>`), so a failed attempt never collides with
  the next one.
- An accepted candidate stays in the `--candidate` list for later attempts;
  rejected ones are dropped.
- Rewrites must match exact targets, schemas, dtypes, shapes, and dynamic
  constraints, preserve graph I/O, aliasing, and metadata, and never broaden
  to make compilation pass. Restrict them to the cases they were validated
  for and fall back to the previous implementation otherwise.
- Start Triton candidates from
  [templates/triton_fusion_candidate.py](templates/triton_fusion_candidate.py);
  see [reference.md](reference.md#triton-kernel-candidate) for prerequisites,
  hardware resource limits, and fixed block/warp tuning.

## Hard constraints

- Validation against the original model is mandatory for every candidate.
- Do not modify Torch-TensorRT source or files under `.agents/` unless the
  user explicitly asks.
- Never invent reports, timings, or outcomes; quote the result JSON.
- A coverage increase with a latency regression is not an optimization.
- Do not retain changes that violate the user's deployment requirements
  (for example `--cudagraphs` when the deployment cannot use CUDA graphs, or
  a build time the user cannot afford).

## Final response

Report:

- environment, GPU, Torch-TensorRT build type, model, main benchmark input,
  and validation samples;
- baseline and final settings, runtime options, and retained candidate files;
- each attempt: the change, its evidence, result status or failed stage, and
  speedup vs. the incumbent with the noise threshold;
- validation tolerance, how it was chosen, any masked outputs and the reason,
  and the worst errors of the baseline and final artifact;
- confirmed baseline and final median latency and
  `baseline_median / final_median`;
- baseline and final engine build time;
- limits of the result (shapes or cases that fall back, untested paths);
- generated files to keep (only the winning transformations and kernels).
- the saved winner artifact and its corresponding result JSON; CUDA Graphs remains
  a runtime option recorded in the JSON rather than being baked into the
  ExportedProgram.

For APIs, settings guidance, and result fields, read [reference.md](reference.md).
For representative requests, read [examples.md](examples.md).
