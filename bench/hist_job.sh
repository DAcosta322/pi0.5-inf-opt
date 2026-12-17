#!/usr/bin/env bash
# Robot states of the three frames before every training and eval frame (scripts/fetch_droid_hist.py), and the previous
# frames of test2 and test3 (scripts/fetch_droid_prev.py), on a CPU machine. 2026-12-16.
#   scripts/modal_jobs.sh submit p_hist bash bench/hist_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=12
. bench/job_common.sh   # run, finish
E=data/droid101_dev.npz,data/droid101_test.npz,data/droid101_test2.npz,data/droid101_test3.npz
RUN_GPU=cpu run 60m hist_eval python scripts/fetch_droid_hist.py --sets $E --workers 8
RUN_GPU=cpu run 120m hist_train python scripts/fetch_droid_hist.py --sets data/droid_train,data/droid_train2 --workers 12
RUN_GPU=cpu run 60m prev_test23 python scripts/fetch_droid_prev.py --sets data/droid101_test2.npz,data/droid101_test3.npz --workers 8
finish "p_hist"
