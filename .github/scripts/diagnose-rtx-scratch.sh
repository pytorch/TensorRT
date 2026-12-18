#!/bin/bash
set -euo pipefail
if ! command -v gdb >/dev/null 2>&1; then
  yum install -y gdb
fi
export TORCHTRT_EXECUTORCH_REQUIRE_CUDA=1
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
python .github/scripts/diagnose-rtx-scratch.py
