# Native model validation

The `validate_pte` application loads an ExecuTorch program through its C++
`Module` API and compares every output against offline PyTorch references.
It invokes neither Python nor LibTorch. It reuses the TensorRT and CUDA/AOTInductor backend targets from
[`executorch_reference_runner`](../../executorch_reference_runner).

The examples support fixed-shape, contiguous FP32 tensors. The correctness
runner additionally implements BEVFormer's explicit recurrent-state protocol.
Image preprocessing, checkpoint loading and reference generation happen offline
in Python. No exported models, weights, images or benchmark results are shipped.

## Source layout

```text
native_validation/
├── CMakeLists.txt                # Builds validate_pte
├── main.cpp                      # Output checks and BEV state feedback
├── run_cases_host.sh             # Runs native correctness checks
└── optimizations/
    ├── caller_owned_io.py        # Export with caller-owned CPU buffers
    └── registered_host_memory.h  # Register reusable CPU buffers with CUDA
```

Regression tests live alongside the existing ExecuTorch tests in
[`tests/py/dynamo/executorch/`](../../../tests/py/dynamo/executorch).
Both model exporters use the CPU IO planning helper. The native checker accepts
optional caller-owned buffers and CUDA host registration for either model.

## Build and stage

In the configured authoring container, set paths for your source checkouts,
SDK and output directories. `CUDAToolkit_ROOT` must be the injected DRIVE CUDA
root, containing both the common and Thor header trees. For other platforms,
omit the DRIVE compatibility option and choose the appropriate GPU architecture.

```bash
repo=$(git rev-parse --show-toplevel)
validation="$repo/examples/torchtrt_executorch_example/native_validation"
cmake -S "$validation" -B "$build" \
  -DEXECUTORCH_SOURCE_DIR="$executorch_source" \
  -DTORCHTRT_ENABLE_DRIVE_OS_COMPAT=ON \
  -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target validate_pte -j2
cmake --install "$build" --prefix "$deployment" --component native_validation
```

The install directory contains `bin/` and any shared CUDA support libraries in
`lib/`. TensorRT and CUDA SDK/driver libraries remain target dependencies. Inspect
`ldd` on the target; do not copy a development machine's driver into deployment.
The install component stages only the application and its shared CUDA
support libraries, not the dependency projects' development files.

## Independent fixtures

Each fixture directory contains little-endian FP32 `input_N.bin` and
`output_N.bin`, with whitespace-separated dimensions in `*.shape`. Inputs and
outputs are numbered from zero. The native checker uses program metadata for
input sizes and the reference shape files for outputs. Missing or invalid
data, nonfinite values or numerical mismatches cause a nonzero exit status.

On the DRIVE host, set `$deployment` to the installed application directory,
`$cuda_root` to the target CUDA toolkit, `$bundle` to the exported model directory,
`$case_dir` to one input/reference fixture directory and `$new_results` to a new
output directory. Use absolute host paths, not container-only paths.

```bash
export LD_LIBRARY_PATH="$deployment/lib:$cuda_root/targets/aarch64-linux/lib:$cuda_root/thor/targets/aarch64-linux/lib"
"$deployment/bin/validate_pte" \
  --model="$bundle/model.pte" \
  --case="$case_dir" --output="$new_results"
```

For BEVFormer, also pass `--data="$bundle/aoti_cuda_blob.ptd"`. Keep the `.pte`
and matching `.ptd` together. Repeat with each independent fixture and a distinct
output directory. The runner checks all outputs, writes `comparisons.tsv`, raw
output tensors and `loaded-maps.txt`, and refuses to overwrite an existing result.

To inspect native dependencies, run `ldd "$deployment/bin/validate_pte"` and
inspect `$new_results/loaded-maps.txt` after inference. Check for missing libraries
and unexpected Python, LibTorch or libc10 dependencies; these checks are manual.
Artifact compatibility depends on the exporter/runtime revisions and target SDK,
not merely the filename.

## BEVFormer recurrence

The BEVFormer fixture generator writes a manifest containing lines such as:

```text
reset scene_00_frame_000
continue scene_00_frame_001
reset scene_01_frame_000
```

`--bev-sequence` loads the model once. Each reset clears previous BEV state;
each continuation uses the runner's own preceding output, not the fixture's
stored history tensor. Output storage is copied into application-owned memory
before the next call. This is a correctness loop with CPU boundaries, not a
zero-copy streaming implementation.

```bash
env -i PATH=/usr/bin:/bin \
  LD_LIBRARY_PATH="$deployment/lib:$cuda_root/targets/aarch64-linux/lib:$cuda_root/thor/targets/aarch64-linux/lib" \
  "$deployment/bin/validate_pte" \
  --model="$bundle/model.pte" --data="$bundle/aoti_cuda_blob.ptd" \
  --bev-sequence="$fixtures/sequence.txt" --output="$new_results"
```

## Reuse application buffers for inference

`validate_pte` reuses CPU input and output storage across frames. By default it
copies returned outputs into that storage. With `--caller-owned-io`, the model
is exported without arena allocation for public CPU inputs and outputs, and
the application binds its output buffers with `Module::set_output`. Returned
outputs must point to those same buffers, avoiding an extra CPU output copy.

`--register-host-memory` additionally registers the input and output buffers
with CUDA once before inference. It requires `--caller-owned-io`. The model,
precision, GPU computation and output tolerances are unchanged. These options
also work with `--bev-sequence`; recurrent state still has its own copy so the
next call cannot overwrite it.

### Export

Run from this checkout in the configured authoring environment. Use new output
directories; the exporters refuse to overwrite an existing result.

```bash
python examples/torchtrt_executorch_example/bevformer/export_full.py \
  --checkpoint "$BEV_CHECKPOINT" --output-dir "$BEV_BUNDLE" --caller-owned-io

python examples/torchtrt_executorch_example/segformer/export_full.py \
  --checkpoint "$SEG_CHECKPOINT" --output "$SEG_BUNDLE" --caller-owned-io
```

The shared `optimizations/caller_owned_io.py` selects `alloc_graph_input=False` and
`alloc_graph_output=False`. It refreshes output metadata after CUDA copies so
that the final CPU outputs, rather than GPU intermediates, are excluded from
memory planning. This workaround came from the pinned PBR exporter; it does not
patch an installed ExecuTorch package. Export fails if any serialized public
input or output still has an arena allocation. The existing full-output Python
checks remain enabled.

### Build and run

Build `validate_pte` using the instructions above. On DRIVE, set `RUNNER` to
that binary, `BUNDLE` to the freshly exported model directory, `FIXTURE` to a
saved input/reference directory and `RESULTS` to a new directory. Configure
`LD_LIBRARY_PATH` for the staged runtime libraries and target CUDA toolkit.
BEVFormer fixtures are prepared with `prepare_native_cases.py`; SegFormer's
exporter writes `seed_7`, `seed_19` and `seed_51` fixture directories.

```bash
data=()
if [[ -f "$BUNDLE/aoti_cuda_blob.ptd" ]]; then
  data=("--data=$BUNDLE/aoti_cuda_blob.ptd")
fi
"$RUNNER" --model="$BUNDLE/model.pte" "${data[@]}" \
  --case="$FIXTURE" --output="$RESULTS" \
  --caller-owned-io --register-host-memory
```

For BEV sequence validation, replace `--case` with
`--bev-sequence="$fixtures/sequence.txt"`. The runner keeps the same buffers and
registrations across the sequence, fills inputs in place, and checks every
output against the frame's reference. It writes raw outputs, `comparisons.tsv`
and loaded-library maps, as in the default path; it does not measure latency
or memory.

The runner rejects arena-planned public tensors in caller-owned mode and checks
that each returned output still points to the bound application buffer.
Registered memory is released after GPU work completes and before the buffers
are destroyed. Overlapping host pages are registered once; partial registration
failures release earlier pages. Unsupported CUDA host registration is an
explicit error, not a silent fallback.

### Validation scope

A fresh DRIVE build and export are required to validate the complete native
path on the target. CPU regression checks cover the optimization helpers:

```bash
python -m pytest -v \
  tests/py/dynamo/executorch/test_caller_owned_io.py \
  tests/py/dynamo/executorch/test_registered_host_memory.py
```

The output-spec tests need PyTorch but no GPU. The host-registration test
compiles against a fake CUDA API and checks page merging and cleanup, not GPU
transfer speed.
