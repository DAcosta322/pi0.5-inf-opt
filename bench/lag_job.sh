#!/usr/bin/env bash
# Dev frames 4 and 7 steps before R1's (scripts/fetch_droid_prev.py --lag), on a CPU machine, 2026-12-17: for a derivative taken on an
# older frame than the actions it corrects.   scripts/modal_jobs.sh submit lags bash bench/lag_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=6
. bench/job_common.sh   # run, finish
for L in ${1:-4 7}; do
  RUN_GPU=cpu run 60m fetch_lag$L python scripts/fetch_droid_prev.py --sets data/droid101_dev.npz --workers 8 --lag $L
done
finish "lags"
