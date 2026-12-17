#!/usr/bin/env bash
# f2 (2026-12-17): a1_pool (the original model's size with 128 pooled image tokens, about 5.7 ms with one pass) trained as a difference
# estimator (pi05_train/train_diff.py), as f1 was with s1. Untrained it misses R1 on clean dev frames by its shift alone (0.054).
#   scripts/modal_jobs.sh submit f2 bash bench/f2_job.sh [minutes]          on a B200, then R1 on dev
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
N=f2
train() {
  run 150m train_$N python -m pi05_train.train_diff --student checkpoints/a1_pool --tokens pool2 --time 0.7 --lr 2.5e-5 --eval-every 1000 \
    --max-minutes "$1" --load-limit 12 --auto-resume --out results/train/$N --export checkpoints/$N
}
train "${1:-90}"
if grep -q "^\[load\] over --load-limit" $LOG/train_$N.log; then  # a slow machine: once more on another one
  FAILED_STEPS=()
  train "${1:-90}"
fi
[[ ${#FAILED_STEPS[@]} -eq 0 ]] || { finish "$N"; exit 1; }
run 60m diff_r1_dev_$N python scripts/r1_sample_diff.py --student checkpoints/$N --tokens pool2 --time 0.7 \
  --data data/droid101_dev.npz --out-dir results/r1_dev_diff_$N
run 30m score_diff_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_diff_$N
finish "$N"
