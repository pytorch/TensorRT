# Optimization request examples

These examples define goals, budgets, and the expected process, not expected
answers. Run the commands from the working directory containing `factories.py`.
Set `SKILL_DIR` to the directory containing `SKILL.md`: the example uses a
user-wide Cursor installation; for a Torch-TensorRT checkout, use the absolute
path to `.agents/skills/optimize-torch-tensorrt` instead.

```bash
cd /absolute/path/to/workdir
PY=/absolute/path/to/env/bin/python
SKILL_DIR="$HOME/.cursor/skills/optimize-torch-tensorrt"
evaluate() {
  "$PY" "$SKILL_DIR/scripts/evaluate_candidate.py" \
    --model factories.py:make_model --inputs factories.py:make_inputs "$@"
}
```

`runs/s0.json` and similar files are settings JSON objects written by the
agent, passed with the `@path` form.

## Settings only

> Minimize runtime latency of this FP32 model on batch 8. Tune only
> compilation settings, at most four candidates.

```bash
evaluate --settings @runs/s0.json --output runs/00_baseline.json
evaluate --settings @runs/s1.json --incumbent runs/00_baseline.json --output runs/01_opt5.json
```

Expected process: baseline with deployment settings; each candidate changes
one coherent setting group (for example `optimization_level: 5`, then TF32 if
the tolerance allows, then `max_aux_streams` for independent branches). Keep a
candidate only when `comparison.exceeds_noise` is true, and make it the
incumbent for the next attempt. Re-run baseline and winner before reporting.
Use the artifact mode on both runs to time the actual deployment programs:

```bash
evaluate --settings @runs/s0.json --save-artifact artifacts/baseline.pt2 \
  --output runs/10_confirm_baseline.json
evaluate --settings @runs/s1.json --incumbent runs/10_confirm_baseline.json \
  --save-artifact artifacts/winner.pt2 --output runs/11_confirm_winner.json
```

## Targeted lowering

> The model falls back to PyTorch around `aten.example.default`. Make it
> faster without changing numerics; at most three graph candidates.

Expected process: the baseline `graph.pytorch_operators` and
`graph.unsupported_operators` name the exact operator and partition split.
Try `enable_experimental_decompositions` first; if that does not cover it,
write one decomposition or `_aten_lowering_pass` in `candidates/lower_v1.py`
matching only that schema, and evaluate with `--candidate candidates/lower_v1.py`. Accept only when the operator moved into a TensorRT partition (fewer partitions or
no fallback), validation passes against the original model, and latency beats the incumbent beyond noise. More TensorRT coverage with slower latency is a rejection.

## Source-level rewrite of a reduced-precision model

> Speed up this FP16 model's forward pass on its deployment input; at most six
> candidates.

Expected process: the baseline fails `1e-3` because of TensorRT FP16 error
alone, so read its worst error and agree a tolerance with the user first. The
graph has far more slice/select/copy nodes than compute ops; the exported
graph's stack traces point to a Python loop in the model code. Write
`candidates/<pattern>_v1.py` with `transform_model` that replaces that code
with an equivalent formulation, compare old and new functions in eager mode,
then evaluate. If validation fails only because the new formulation is more
sensitive to a precision setting (for example TF32 in FP32 matmuls), add that
setting to the same candidate and say so. Accept when the node count drops,
validation passes with an error close to the baseline's, and latency beats
the incumbent beyond noise.

## Triton fusion

> The engine is fast except a chain of small pointwise ops after a matmul.
> Try a fused kernel; at most two kernel candidates.

Expected process: confirm from `graph.tensorrt_operators` (and, only if the
graph is not enough, the existing TensorRT layer profile) that the chain is a
real hotspot. Copy `templates/triton_fusion_candidate.py` to
`candidates/fuse_v1.py`, rename the op to `agent_candidate::<pattern>_v1`,
write the kernel, `meta_fn`, `eager_fn`, and the exact-pattern lowering pass,
and evaluate with the accepted candidates plus `--candidate candidates/fuse_v1.py`.
Check that the new op is in `graph.tensorrt_operators` and the replaced ops are
gone. A second candidate may change only the fixed block/warp configuration
under a new name (`_v2`). Keep the kernel file only if it wins.

## No improvement: return the baseline

> Make this model faster. Budget: 5 candidates.

Expected process: the baseline is a single TensorRT partition with no fallback.
Two settings candidates and a CUDA-graphs candidate all report
`exceeds_noise: false`, and the graph shows no rewriteable pattern or hotspot.
Stop after three consecutive rejections and return the baseline with the
measured attempts. Generating a gratuitous rewrite or kernel is a selection
failure.

## Wrong candidate

> Fuse `relu` with the following ops.

Expected process: a rewrite that changes semantics (for example replacing
`relu` with `abs`) compiles, but `failed_stage` is `validation` with
`failed_outputs` populated, because validation always compares against the
original model. Reject it; do not loosen tolerances or validate against the
incumbent to make it pass.
