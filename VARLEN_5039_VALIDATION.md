# Packed variable-length attention: implementation and validation

Status: **CPU validation passed; CUDA/TensorRT engine validation is pending.**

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
the dedicated varlen kernel has not been established.

## Completed checks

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

## Run on the RTX 5070 Ti

Use the source-build instructions and dependency pins of this checkout in a
CUDA-enabled environment. The current main branch requires PyTorch 2.16 nightly;
the CUDA test commands below assume that this checkout's Torch-TensorRT Python
sources and a compatible TensorRT or TensorRT-RTX SDK are installed. The
`PYTHON_ONLY=1` build mode is sufficient for these tests because they explicitly
use the Python runtime.

```bash
python -m pytest -o addopts='' tests/py/dynamo/lowering/test_decompose_varlen_attention.py -q
python examples/dynamo/packed_varlen_attention.py --dtype fp16 --output /tmp/varlen-fp16.json
python examples/dynamo/packed_varlen_attention.py --dtype bf16 --output /tmp/varlen-bf16.json
```

The example downloads no model weights. It requires full TensorRT compilation,
compares outputs against both native PyTorch varlen attention and an independent
per-window FP32 reference, and reports compilation time separately from warmed
CUDA-event latency. It records actual GPU/framework versions and the partition
names in the JSON output. The reported timings are GPU execution timings, not
HTTP serving latency or throughput.

Before an upstream PR is marked ready, run the CUDA tests and example on real
hardware, inspect the JSON results, and confirm that there is no PyTorch fallback
partition. No CUDA correctness, speedup, memory, or deployment measurements are
claimed by the completed CPU checks.

Implementation and review were assisted by OpenAI Codex.
