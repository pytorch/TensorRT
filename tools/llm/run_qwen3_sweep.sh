#!/usr/bin/env bash
# Dropless block-level baseline/candidate sweep. Launch inside the GPU container.
# Optional env: E K H INTER BENCH_TOKENS NPROC RESULTS KERNEL_CANDIDATE.
set -euo pipefail
cd "$(dirname "$0")"

E=${E:-8}; K=${K:-2}; H=${H:-64}; INTER=${INTER:-128}
BENCH_TOKENS=${BENCH_TOKENS:-"16 64 128"}
NPROC=${NPROC:-"1 2"}
RESULTS=${RESULTS:-qwen_ep_results}
mkdir -p "$RESULTS"
dimensions=(--experts "$E" --topk "$K" --hidden "$H" --inter "$INTER")
candidate=()
if [ -n "${KERNEL_CANDIDATE:-}" ]; then
  candidate=(--kernel-candidate "$KERNEL_CANDIDATE")
fi
for tokens in $BENCH_TOKENS; do
  for ranks in $NPROC; do
    if [ $(( tokens % ranks )) -ne 0 ]; then
      echo "Skipping T=$tokens N=$ranks: token count must divide evenly"
      continue
    fi
    torchtrtrun --nproc_per_node="$ranks" expert_parallel_qwen_export.py \
      "${dimensions[@]}" "${candidate[@]}" --tokens "$tokens" --benchmark \
      --workload "$RESULTS/workload-n$ranks-t$tokens.json" \
      --report "$RESULTS/report-n$ranks-t$tokens.json"
  done
done
