#!/usr/bin/env bash
# Phase 2 GPU checks of the fused-epilogue expert step (PI05_FUSED_EPILOGUES=1; 5 kernels per layer instead of 8):
#   1. each fused kernel against the unfused kernels it replaces, and the step's time and graph nodes
#      (bench/microbench_step.py --check-epilogues, random weights);
#   2. the model against the JAX golden set without and with it (scripts/parity.py; actions compared bit by bit);
#   3. the fast lane's latency, stage times and graph nodes with it (bench/latency_fast.py --quick).
#   scripts/gpu_run.sh --time 01:00:00 bash bench/phase2_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase2 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh   # run, finish
run 15m phase2_step_epi python bench/microbench_step.py --check-epilogues --out results/phase2_step_epi.json \
  --variants "gelu,epi,gelu+pdl+prefetch,epi+pdl+prefetch,gelu+pdl+prefetch+side64,epi+pdl+prefetch+side64,epi+pdl+prefetch+side64+w8,epi+pdl+prefetch+side64+w4"
run 12m parity_base python scripts/parity.py --save-actions results/parity_base_actions.npz \
  --out results/parity_base.json
run 12m parity_epi env PI05_FUSED_EPILOGUES=1 python scripts/parity.py \
  --compare-actions results/parity_base_actions.npz --out results/parity_epi.json
run 15m fast_epi env PI05_FUSED_EPILOGUES=1 python bench/latency_fast.py --quick --out results/phase2_fast_epi.json
finish phase2
