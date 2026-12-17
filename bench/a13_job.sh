#!/usr/bin/env bash
# Stage 2 of the strict 5 ms plan (2026-12-17): H2's sampler head retrained under the numerics it is deployed with.
# t1c_k2 (H2's head) learned on the original model's prefix at full depth in bf16, on 41k frames; H2 runs it behind
# q1v's FP8 MLPs and depth=skip:1, and its largest R1 mean shift sits at the limit (bounds 0.037-0.051 on four sets).
# a13_h: the same head design (2 passes on a learned grid, 2 blocks at width 1024, MSE to the cached euler10 samples)
# with --weights q1v --skip 1 (pi05_train/fakequant.py) on droid_train + droid_train2 (126,624 frames).
# Go (decided before scoring): on the dev frames, a13_h's largest shift bound at least 0.01 below H2's (a12's dev arm,
# same reference) with energy no worse; otherwise stage 3 does not start. Dev frames only: no test set is touched.
#   scripts/modal_jobs.sh submit a13 bash bench/a13_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a13 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
N=a13_h
DEV=data/droid101_dev.npz
RECIPE=(--passes 2 --learn-grid --hidden 1024 --blocks 2 --samples 8 --lr 3e-4 --weights q1v --skip 1
  --train data/droid_train,data/droid_train2 --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)
RUN_GPU=cpu run 30m cpu_tests_a13 python -m pytest -q tests/test_cpu.py
if [[ ! -f results/train/$N/head.pt ]]; then
  RUN_GPU=rtx run 30m smoke_$N python -m pi05_train.train_sampler "${RECIPE[@]}" --steps 3 --batch 2 \
    --eval-every 3 --eval-frames 4 --workers 2 --out results/train/${N}_smoke
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_$N "* ]]; then
    echo "smoke run failed: no training"; finish a13; exit 1
  fi
  run 120m train_$N python -m pi05_train.train_sampler "${RECIPE[@]}" --batch 32 --steps 30000 --max-minutes 90 \
    --eval-every 2000 --out results/train/$N
fi
[[ -f results/train/$N/head.pt ]] || { echo "no head"; finish a13; exit 1; }
run 60m r1_dev_$N python scripts/r1_sample.py --data $DEV \
  --configs "weights=q1v,kernels=best,depth=skip:1,head=$N" --out-dir results/r1_dev_$N
run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
run 30m ladder_$N python bench/ladder.py --baseline-iters 0 --rungs \
  "H2:weights=q1v,kernels=best,depth=skip:1,head=t1c_k2;A13:weights=q1v,kernels=best,depth=skip:1,head=$N" \
  --out results/ladder_$N.json
finish a13
