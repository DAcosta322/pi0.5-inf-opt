#!/usr/bin/env bash
# R1 samples for the depth lever (layer skip, plan Phase 6): depth=skip:N alone against the lossless reference, plus
# skip:6 as a probe of what R1 does with a lever the papers report as collapsing (compare on the CPU afterwards with
# scripts/dist_gate.py, as for the other arms).
#   scripts/gpu_run.sh --time 01:15:00 bash bench/phase6r1_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase6r1 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: depth screening not run"; exit 3; }
TAIL_LINES=30
. bench/job_common.sh   # run, finish
run 65m r1_depth python scripts/r1_sample.py --configs "depth=skip:1;depth=skip:2;depth=skip:3;depth=skip:6"
finish phase6r1
