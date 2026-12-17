#!/usr/bin/env bash
# 4-bit prefix weights with 8-bit activations (pi05_vllm/ops/w4a8.py, 2026-12-16): GPU tests, then a tile sweep against
# the FP8 kernels. Latency only, no training.
#   scripts/modal_jobs.sh submit w4a8 bash bench/w4a8_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 20m tests_w4a8 python -m pytest tests/test_ops_gpu.py -q -k lin4
run 40m bench_w4a8 python bench/w4a8_bench.py --out results/w4a8_bench.json
finish "w4a8"
