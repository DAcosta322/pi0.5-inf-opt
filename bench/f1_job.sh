#!/usr/bin/env bash
# f1 (2026-12-17): s1 trained as a difference estimator (pi05_train/train_diff.py). Between calls the original model finishes its actions
# on the earlier frame; on a call s1 runs on the whole newest frame (2.5 ms with one pass) and its change since the earlier frame moves them.
#   scripts/modal_jobs.sh submit f1_start bash bench/f1_job.sh start        4 minutes of training on the RTX, a check
#   scripts/modal_jobs.sh submit f1 bash bench/f1_job.sh train [minutes]    on a B200, then R1 on dev
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
N=f1
OPT=(--student checkpoints/s1 --tokens pool2 --time 0.7)
case "${1:?start or train}" in
  start)
    RUN_GPU=rtx run 25m f1_start python -m pi05_train.train_diff "${OPT[@]}" --max-minutes 4 --workers 8 --out results/train/f1_start
    finish "f1_start" ;;
  train)
    run 200m train_$N python -m pi05_train.train_diff "${OPT[@]}" --max-minutes "${2:-120}" --auto-resume --out results/train/$N \
      --export checkpoints/$N
    run 60m diff_r1_dev_$N python scripts/r1_sample_diff.py --student checkpoints/$N --tokens pool2 --time 0.7 \
      --data data/droid101_dev.npz --out-dir results/r1_dev_diff_$N
    run 30m score_diff_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_diff_$N
    finish "$N" ;;
esac
