#!/usr/bin/env bash
# Phase 3 selector screening: R1 samples of the token selectors (after SigLIP) and patch selectors (before SigLIP) on
# the letterbox base, 10 steps, bf16 weights; then two C3-style pairs. Verdicts (scripts/dist_gate.py compare against
# the ref/null arms of the Phase 3 job) run afterwards on the CPU.
#   scripts/gpu_run.sh --time 02:30:00 bash bench/phase3b_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase3b job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: selector screening not run"; exit 3; }
TAIL_LINES=30
. bench/job_common.sh   # run, finish
LB="patches=letterbox"
TOKENS="$LB,tokens=coverage:128;$LB,tokens=stride:128;$LB,tokens=pool2;$LB,tokens=random:128;$LB,tokens=coverage:64"
SPLITS="$LB,tokens=coverage:128:75;$LB,tokens=coverage:128:25"
PATCHES="patches=stride:128;patches=contrast:128"
PAIRS="patches=stride:128,tokens=coverage:128;patches=contrast:128,tokens=coverage:128"
run 140m r1_selectors python scripts/r1_sample.py --configs "$TOKENS;$PATCHES;$PAIRS;$SPLITS"
finish phase3b
