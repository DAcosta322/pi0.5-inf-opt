#!/usr/bin/env bash
# Dev frames 2 steps before R1's, then the derivative policy with its derivative 1 and 2 frames before the newest, 2026-12-17.
#   scripts/modal_jobs.sh submit deriv_lag2 bash bench/derivative_lag2_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=6
. bench/job_common.sh   # run, run_shards, finish
[[ -f data/droid101_dev_prev2.npz ]] || RUN_GPU=cpu run 60m fetch_lag2 python scripts/fetch_droid_prev.py --sets data/droid101_dev.npz --workers 8 --lag 2
run_shards 2 60m deriv_lag2 python scripts/r1_sample_derivative.py --out results/deriv_lag2 --lags 2 --clean 192 --per-kind 0
finish "deriv_lag2"
