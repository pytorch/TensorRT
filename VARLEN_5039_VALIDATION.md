# Packed variable-length attention: implementation and validation

Status: **29 tests passed on RTX 5070 Ti, including both CUDA/TensorRT tests.
FP16/BF16 correctness and performance measurements completed with TensorRT-RTX.**

Issue: <https://github.com/pytorch/TensorRT/issues/5039>

Base: `pytorch/TensorRT` commit `6cc1c6ef788e25dde02f68354c970171add83671`.

## Implementation

The default post-lowering pipeline now replaces supported
`torch_attn::_varlen_attn` calls with existing SDPA operations. A constant boolean
block-diagonal mask isolates each packed sequence. The mask is materialized on
the graph's device once, during lowering, so no host-to-device copy node is left
for the partitioner. The ordinary SDPA capability checks and
`decompose_attention=True` remain applicable.

Supported in this version:

- Static, positive three-dimensional FP16/BF16 Q/K/V shapes.
- Constant int32 cumulative sequence lengths stored in module buffers.
- Non-causal, full attention with optional scale and GQA.
- Different query/key lengths for each sequence; empty sequences that have no
  live queries are allowed.
- Immutable weights.

The original fallback is preserved for runtime boundaries, causal/sliding-window
attention, KV cache options, explicit split-KV configuration, live auxiliary
outputs, refit, and explicit PyTorch execution exclusions. Invalid boundaries
and a live query with no keys are declined. This dense lowering has a
`total_q * total_k` mask and is intended for short packed windows; a speedup over
the dedicated varlen kernel was not observed in the local measurements below.

## Earlier CPU checks

Environment: Python 3.12.14, PyTorch `2.16.0.dev20261129+cpu`, TensorRT-RTX Python
bindings `1.7.1.116`, no NVIDIA GPU, no CUDA toolkit. Python modules were loaded
from this checkout using `PYTHONPATH=py`; the installed stable wheel supplied the
generated, ignored `_version.py` build-metadata file. No native Torch-TensorRT
runtime or TensorRT engine was built.

- Regression suite: **27 passed, 2 skipped**. The two skipped tests require CUDA.
- Tests cover independent per-sequence numerical references, sequence isolation,
  FP16/BF16, cross attention, GQA, scale, empty sequences, unsupported options,
  invalid boundaries, operation/module exclusions, refit, live auxiliary outputs,
  and both default SDPA lowering modes.
- Both default-pipeline tests also verify that every remaining call-function
  node has a validated converter in the registry. This is a frontend check, not
  an engine-build result. The CPU TensorRT-RTX pipeline tests explicitly select
  target compute capability `(12, 0)` to avoid querying a nonexistent local GPU.
- Black 26.3.1, isort 6.0.0, Ruff 0.11.7, and mypy 1.15.0 passed on the changed
  Python files, with the repository's configurations. Mypy checked both changed
  lowering source files.

The issue's three-window projection example was also exported and run through
the default lowering pipeline on CPU:

| Check | Result |
| --- | --- |
| Input | FP16, `(256, 512)` |
| Window lengths | `64, 32, 160` |
| Varlen nodes before lowering | 1 |
| Varlen nodes after lowering | 0 |
| SDPA nodes after lowering | 1 |
| Remaining call-function nodes without a validated converter | 0 |
| Maximum absolute error against independent per-window FP32 SDPA | 0.000244140625 |
| TensorRT engine built or executed | No |

The CPU wheel omits `torch._C._CudaDeviceProperties`, which an unrelated upstream
runtime module evaluates as a type annotation during import. The CPU test entry
point supplied `object` for this annotation only; no CUDA calls or results were
emulated:

```python
import torch
import pytest

if not hasattr(torch._C, "_CudaDeviceProperties"):
    torch._C._CudaDeviceProperties = object

raise SystemExit(pytest.main([
    "-o", "addopts=",
    "tests/py/dynamo/lowering/test_decompose_varlen_attention.py", "-q",
]))
```

## RTX 5070 Ti validation — 2026-11-30

### Environment

| Component | Observed value |
| --- | --- |
| OS | Ubuntu 24.04.4 LTS, x86-64 |
| GPU | NVIDIA GeForce RTX 5070 Ti, compute capability 12.0 |
| Driver | 595.99.02; `nvidia-smi` reports CUDA 13.2 and 16303 MiB framebuffer memory |
| Python | 3.12.3, isolated venv at `/tmp/varlen-5039-venv` |
| PyTorch | `2.16.0.dev20261129+cu132` |
| CUDA runtime / toolkit wheels | 13.2.86 / 13.2.2 |
| TensorRT backend | **TensorRT-RTX 1.7.1.116** |
| Torch-TensorRT | Editable Python-only build from this checkout, `CU_VERSION=cu132`, `USE_TRT_RTX=1` |
| Dependency consistency | `python -m pip check`: no broken requirements |

The initial sandbox hid `/dev/nvidia*`, causing `nvidia-smi` to fail there.
GPU validation ran outside that sandbox with actual device access; the host
driver was healthy and was not changed. No standalone `nvcc` was in PATH;
the Python-only build used CUDA libraries supplied by wheels. The merged runtime
automatically selected its Python implementation because no native Torch-TensorRT
runtime was built.

The existing `nlp5070` Conda environment was inspected as requested: Python
3.10.22, PyTorch `2.7.1+cu128`, no `torch.nn.attention.varlen`, and no TensorRT.
It cannot run this checkout, which requires Python >=3.11 and PyTorch 2.16
nightly. Its packages were left unchanged.

The PyTorch wheel was resumed through the official `download.pytorch.org`
endpoint after the `download-r2.pytorch.org` transfer slowed down. Its SHA256
matched the official response metadata:
`0e82f85c15ae494d8673d73b71075cabd4e0febf253c14cbf60999e753b4b6f6`.

### Failures, fixes, and regression result

| Run | Actual result | Diagnosis / correction |
| --- | --- | --- |
| Initial GPU run | 27 passed, 2 failed | Both GPU cases rejected removed `enabled_precisions` and `use_python_runtime` compiler options. Removed these options from the tests and example; precision comes from model tensors and runtime selection is automatic. |
| After compiler-option fix | 27 passed, 2 failed | Both numerical comparisons passed, but the old child-name assertion failed: full compilation now returns a root `TorchTensorRTModule` directly. Check actual runtime module types, including the root, and continue rejecting `_run_on_gpu` modules. |
| After runtime assertion fix | **29 passed in 5.36 s; 0 skipped** | Both FP16/BF16 cases built and executed real TensorRT engines, matched native varlen and independent per-window references, and had no PyTorch fallback partitions. |

No lowering implementation change was required by these failures. The example
now retains the independent attention reference in FP32 instead of rounding it
back to the input dtype before comparison, and records both native-varlen and
TensorRT errors. The QKV projection feeding this reference still uses the model's
FP16/BF16 precision. All comparisons use `atol=0.02`, `rtol=0.02`.

Final checks on the updated example and regression test passed with Black
26.10.1, isort 9.0.2, and Ruff 0.17.6. Mypy 2.4.1 also passed on both lowering
source files. Black was run one file at a time because its multi-file worker
pool stalled in the sandbox. `git diff --check` passed.

### Three-window projection example

Input `(256, 512)`, window lengths `64, 32, 160`, 8 heads of dimension 64,
seed 0. Both dtypes compiled into one root `TorchTensorRTModule`, engine name
`_run_on_acc_0`, with **no PyTorch fallback**.

| Measurement | FP16 | BF16 |
| --- | ---: | ---: |
| TensorRT max absolute error vs FP32 attention reference | 0.000554875 | 0.002341092 |
| Native varlen max absolute error vs FP32 attention reference | 0.000179261 | 0.001307517 |
| TensorRT max absolute error vs native varlen | 0.000610352 | 0.002197266 |
| Compilation, seconds | 0.329154 | 0.312919 |
| Native varlen median / p95, ms | 0.087008 / 0.097888 | 0.085888 / 0.096352 |
| TensorRT median / p95, ms | 0.097408 / 0.106304 | 0.098016 / 0.108320 |
| Native / TensorRT median latency ratio | **0.8932x** | **0.8763x** |

**This run showed no speedup:** TensorRT median latency was approximately 12.0%
higher for FP16 and 14.1% higher for BF16. These results establish conversion and
correctness for this workload, not a performance improvement over native varlen.

Each implementation received 200 warmup calls followed by 1000 samples. Timing
uses CUDA events around each ordinary Python call and includes GPU stream gaps
caused by host dispatch; it is not an isolated kernel benchmark or a CUDA Graph
replay measurement. Compilation is measured separately around
`torch_tensorrt.dynamo.compile`, excluding export and the first compiled model
execution. Engine caching/reuse was disabled by the repository defaults. The GPU
also drove the desktop; clocks were not locked and the two dtypes ran sequentially.
One process run per dtype was measured. No serving, throughput, peak-memory,
or standard TensorRT 11.4 measurements were performed.

Raw artifacts:

- [FP16 JSON](validation/varlen_5039/rtx5070ti-fp16.json)
- [BF16 JSON](validation/varlen_5039/rtx5070ti-bf16.json)
- [Final pytest output](validation/varlen_5039/pytest.txt)
- [Installed package snapshot](validation/varlen_5039/environment-freeze.txt)

The package snapshot is a raw `pip freeze` record, including the local wheel
path and editable checkout. The JSON build version `2.16.0.dev0+e851ad49f5`
was generated when installing the branch before the validation fixes; all runs
loaded the edited sources from the checkout path recorded in each JSON.

### Reproduction

From the repository root, use a CUDA-enabled environment with compatible pins.
For the backend validated here:

```bash
/usr/bin/python3 -m venv /tmp/varlen-5039-venv
source /tmp/varlen-5039-venv/bin/activate
python -m pip install --pre 'torch==2.16.0.dev20261129+cu132' \
  --index-url https://download.pytorch.org/whl/nightly/cu132
python -m pip install 'tensorrt-rtx==1.7.1.116' 'pytest==9.2.0' \
  'parameterized==0.9.0' numpy packaging pyyaml dllist psutil \
  'filelock>=4.2.1' 'setuptools>=77' wheel ninja 'pybind11==2.6.2'
PYTHON_ONLY=1 USE_TRT_RTX=1 CU_VERSION=cu132 \
  python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m pytest -o addopts='' \
  tests/py/dynamo/lowering/test_decompose_varlen_attention.py -q --tb=short
python examples/dynamo/packed_varlen_attention.py --dtype fp16 \
  --warmup 200 --iterations 1000 --output /tmp/varlen-fp16.json
python examples/dynamo/packed_varlen_attention.py --dtype bf16 \
  --warmup 200 --iterations 1000 --output /tmp/varlen-bf16.json
```

The example downloads no model weights and requires full compilation. Run GPU
commands with device access; a CUDA skip is not an engine-validation result.

Implementation and review were assisted by OpenAI Codex.
