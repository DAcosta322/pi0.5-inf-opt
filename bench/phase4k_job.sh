#!/usr/bin/env bash
# Phase 4 kernel check: real low-bit GEMMs against the fake quantisation R1 screened (bench/quant_kernels_check.py:
# synthetic shapes, then real-kernel vs fake-quant lanes for the artifacts of the Phase 4 job).
#   scripts/gpu_run.sh --time 01:00:00 bash bench/phase4k_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase4k job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 50m quant_kernels python bench/quant_kernels_check.py --out results/phase4_kernels.json
finish phase4k
