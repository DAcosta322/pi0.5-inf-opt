#!/usr/bin/env bash
# a17 (2026-12-17, strict 5 ms plan, stages 2 + 3 combined): H2's head design retrained for the a14_s2 stack.
# a14_s2 (rank-256 LoRA on the k / v of the K/V-only layers at depth=skip:2, merged) passed dev R1 with H2's head but its
# perturbed shift bound was 0.0405, just over stage 3's 0.04; a13_h, trained for skip:1's numerics, failed there (clean
# ooc 3.64). Here a13's recipe runs on checkpoints/a14_s2 under its own numerics (--weights q1v_a14_s2 --skip 2), with
# the original model's teacher caches as targets (--cache-model). The training log's dev metrics use a14_s2 at full
# depth as their reference, not the original model: only the R1 arm below counts.
# Go (decided before scoring): the deployable dev arm passes R1 with every shift bound <= 0.04; then the arm goes to the
# fifth test set once (bench/a15_job.sh pick checkpoints/a14_s2 "<the arm>").
#   scripts/modal_jobs.sh submit a17 bash bench/a17_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a17 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
N=a17_h M=checkpoints/a14_s2
DEV=data/droid101_dev.npz
RECIPE=(--model $M --cache-model checkpoints/pi05_droid_vllm --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 3e-4 --weights q1v_a14_s2 --skip 2 --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)
if [[ ! -f results/train/$N/head.pt ]]; then
  RUN_GPU=rtx run 30m smoke_$N python -m pi05_train.train_sampler "${RECIPE[@]}" --steps 3 --batch 2 \
    --eval-every 3 --eval-frames 4 --workers 2 --out results/train/${N}_smoke
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_$N "* ]]; then
    echo "smoke run failed: no training"; finish a17; exit 1
  fi
  run 120m train_$N python -m pi05_train.train_sampler "${RECIPE[@]}" --batch 32 --steps 30000 --max-minutes 90 \
    --eval-every 2000 --out results/train/$N
fi
[[ -f results/train/$N/head.pt ]] || { echo "no head"; finish a17; exit 1; }
run 60m r1_dev_$N python scripts/r1_sample.py --model $M --data $DEV \
  --configs "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=$N" --out-dir results/r1_dev_$N
run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
run 45m ladder_$N bash -c "python bench/ladder.py --baseline-iters 0 \
  --rungs 'H2:weights=q1v,kernels=best,depth=skip:1,head=t1c_k2' --out results/ladder_${N}_h2.json && \
  python bench/ladder.py --model $M --baseline-iters 0 \
  --rungs 'A17:weights=q1v_a14_s2,kernels=best,depth=skip:2,head=$N' --out results/ladder_$N.json"
finish a17
