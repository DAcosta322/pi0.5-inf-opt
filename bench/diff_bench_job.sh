#!/usr/bin/env bash
# The difference policy in the engine: checks and latency (bench/diff_bench.py), 2026-12-17. Latency does not depend on the weights.
#   scripts/modal_jobs.sh submit b_diff_bench bash bench/diff_bench_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
run 30m diff_bench_s1 python bench/diff_bench.py --small checkpoints/s1 --levers weights=q1v_s1,kernels=best,tokens=pool2 \
  --out results/diff_bench_s1.json
run 30m diff_bench_pool python bench/diff_bench.py --small checkpoints/a1_pool \
  --levers weights=q1v_a1_pool,kernels=best,tokens=pool2,depth=skip:1 --out results/diff_bench_pool.json
finish "b_diff_bench"
