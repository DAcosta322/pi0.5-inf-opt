#!/usr/bin/env bash
# Latency ladder (bench/ladder.py): the vLLM path, the lossless lane and the candidate configurations measured the same
# way in one job (rungs whose artifact or fitted schedule is missing are skipped and say why).
#   scripts/gpu_run.sh --time 01:00:00 bash bench/ladder_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "ladder job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: ladder not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 30m ladder python bench/ladder.py --out results/ladder.json
# R1 for the 5-step rungs (added during job 1347: the plan's chain had no 5-step arm with 8-bit MLPs)
run 25m r1_euler5_q1a python scripts/r1_sample.py --configs "schedule=euler5,weights=q1a;schedule=euler5,weights=q1a,depth=skip:1"
finish ladder
