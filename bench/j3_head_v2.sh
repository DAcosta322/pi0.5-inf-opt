#!/usr/bin/env bash
# Train fresh 2-pass SamplerHeads on checkpoints/j3_w4a8h (q4a8_h) and checkpoints/j3_nvfp4h (q4nv_h)
# using the exact proven a17_h recipe (--lr 3e-4 --tail-weight 0.25 --batch 32 --steps 30000 --max-minutes 75)
# from scratch (no warm-start from noisier j2b_h_w4a8f), then evaluate standalone EdgeEngine dev R1
# (both head_dtype=bf16 and head_dtype=fp32, H=8 formal + H=15 diagnostic).
#
#   scripts/modal_jobs.sh submit j3_head_v2 bash bench/j3_head_v2.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

ORIG=checkpoints/pi05_droid_vllm
DEV=data/droid101_dev.npz

COMMON=(--cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 3e-4 --skip 2 --tail-weight 0.25
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

[[ -f results/train/j3_h2_w4a8h/head.pt ]] || RUN_GPU=b200 run_bg 105m train_j3_h2_w4a8h \
  python -m pi05_train.train_sampler "${COMMON[@]}" \
  --model checkpoints/j3_w4a8h --weights q4a8_h_j3_w4a8h \
  --batch 32 --steps 30000 --max-minutes 75 --eval-every 2000 --out results/train/j3_h2_w4a8h

[[ -f results/train/j3_h2_nvfp4h/head.pt ]] || RUN_GPU=b200 run_bg 105m train_j3_h2_nvfp4h \
  python -m pi05_train.train_sampler "${COMMON[@]}" \
  --model checkpoints/j3_nvfp4h --weights q4nv_h_j3_nvfp4h \
  --batch 32 --steps 30000 --max-minutes 75 --eval-every 2000 --out results/train/j3_h2_nvfp4h

wait_bg

if [[ -f results/train/j3_h2_w4a8h/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j3h2_w4a8h python scripts/r1_sample.py --engine edge \
    --model checkpoints/j3_w4a8h --data "$DEV" \
    --configs "weights=q4a8_h_j3_w4a8h,kernels=triton,depth=skip:2,head=j3_h2_w4a8h,head_dtype=bf16;weights=q4a8_h_j3_w4a8h,kernels=triton,depth=skip:2,head=j3_h2_w4a8h,head_dtype=fp32" \
    --out-dir results/r1_dev_j3_h2
fi
if [[ -f results/train/j3_h2_nvfp4h/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j3h2_nvfp4h python scripts/r1_sample.py --engine edge \
    --model checkpoints/j3_nvfp4h --data "$DEV" \
    --configs "weights=q4nv_h_j3_nvfp4h,kernels=vllm,depth=skip:2,head=j3_h2_nvfp4h,head_dtype=bf16;weights=q4nv_h_j3_nvfp4h,kernels=vllm,depth=skip:2,head=j3_h2_nvfp4h,head_dtype=fp32" \
    --out-dir results/r1_dev_j3_h2
fi
wait_bg

RUN_GPU=cpu run 30m score_dev_j3_h2 env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j3_h2
finish j3_head_v2
