#!/usr/bin/env bash
# The frame 1/15 s before every training, dev and test frame (scripts/fetch_droid_prev.py), on a CPU machine.
#   scripts/modal_jobs.sh submit prev bash bench/prev_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=12
. bench/job_common.sh   # run, finish
RUN_GPU=cpu run 60m fetch_prev_eval python scripts/fetch_droid_prev.py --sets data/droid101_dev.npz,data/droid101_test.npz --workers 8
RUN_GPU=cpu run 300m fetch_prev_train python scripts/fetch_droid_prev.py --sets data/droid_train,data/droid_train2 --workers 12
finish "prev"
