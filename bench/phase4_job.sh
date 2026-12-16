#!/usr/bin/env bash
# Phase 4 GPU work in one allocation: quantisation artifacts (scripts/calibrate_quant.py), then their R1 samples.
#   scripts/gpu_run.sh --time 03:30:00 bash bench/phase4_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
# Runs only if the fast lane passed job 1213's checks (bench/lane_guard.py). R1 arms: every precision map on top of
# the letterbox lever (the base of every rung), plus the must-fail anchor "RTN 4-bit expert" on its own; arms whose
# artifact is missing are left out. Verdicts (scripts/dist_gate.py compare) run afterwards on the CPU.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase4 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: Phase 4 steps not run"; exit 3; }
TAIL_LINES=30
. bench/job_common.sh   # run, finish
run 80m calibrate_quant python scripts/calibrate_quant.py --recipes q1,q1a,q2,q2r,q2ra,q3r,q3ra,rtn4e
CONFIGS=""
for q in q1 q1a q2 q2r q2ra q3r q3ra; do
  [ -f "results/quant/$q.json" ] && CONFIGS="$CONFIGS;patches=letterbox,weights=$q"
done
[ -f results/quant/rtn4e.json ] && CONFIGS="$CONFIGS;weights=rtn4e"
CONFIGS="${CONFIGS#;}"
if [ -n "$CONFIGS" ]; then
  run 110m r1_quant python scripts/r1_sample.py --configs "$CONFIGS"
else
  echo "no artifacts: R1 quantisation arms not run"
fi
finish phase4
