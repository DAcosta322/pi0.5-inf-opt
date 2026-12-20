#!/usr/bin/env bash
# Phase 2 (Jetson/RTX 4-bit plan): numerics-aware 2-pass SamplerHead retraining on checkpoints/a14_s2 under the
# deployed 4-bit numerics (q4a8_f W4A8 + FP8 SigLIP for universal Thor/L4/L40S/RTX, and q4nv NVFP4 + FP8 SigLIP
# for Blackwell RTX/Thor), followed by standalone EdgeEngine dev R1 scoring (formal H=8 + full-chunk H=15).
#
#   scripts/modal_jobs.sh submit j1_train bash bench/j1_train_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

M=checkpoints/a14_s2
ORIG=checkpoints/pi05_droid_vllm
DEV=data/droid101_dev.npz
COMMON=(--model "$M" --cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 3e-4 --skip 2 --tail-weight 0.5
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

N1=j1_h_w4a8f
N2=j1_h_nvfp4

# Step 1: fast RTX smoke check of both deployed-numerics training configs before committing B200 compute.
if [[ ! -f results/train/$N1/head.pt || ! -f results/train/$N2/head.pt ]]; then
  RUN_GPU=rtx run 25m smoke_j1_heads bash -c "
    python -m pi05_train.train_sampler ${COMMON[*]} --weights q4a8_f_a14_s2 --steps 3 --batch 2 --eval-every 3 --eval-frames 4 --workers 2 --out results/train/${N1}_smoke &&
    python -m pi05_train.train_sampler ${COMMON[*]} --weights q4nv_a14_s2   --steps 3 --batch 2 --eval-every 3 --eval-frames 4 --workers 2 --out results/train/${N2}_smoke
  "
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_j1_heads "* ]]; then
    echo "smoke run failed: aborting B200 training"; finish j1_train; exit 1
  fi
fi

# Step 2: parallel 90-minute B200 training runs (~$11.25 each).
[[ -f results/train/$N1/head.pt ]] || RUN_GPU=b200 run_bg 120m train_$N1 \
  python -m pi05_train.train_sampler "${COMMON[@]}" --weights q4a8_f_a14_s2 \
  --batch 32 --steps 30000 --max-minutes 90 --eval-every 2000 --out results/train/$N1

[[ -f results/train/$N2/head.pt ]] || RUN_GPU=b200 run_bg 120m train_$N2 \
  python -m pi05_train.train_sampler "${COMMON[@]}" --weights q4nv_a14_s2 \
  --batch 32 --steps 30000 --max-minutes 90 --eval-every 2000 --out results/train/$N2

wait_bg

# Step 3: standalone EdgeEngine dev R1 evaluation with head_dtype=bf16.
CFGS=()
if [[ -f results/train/$N1/head.pt ]]; then
  CFGS+=("weights=q4a8_f_a14_s2,kernels=triton,depth=skip:2,head=$N1,head_dtype=bf16")
  CFGS+=("weights=q4a8_a14_s2,kernels=triton,depth=skip:2,head=$N1,head_dtype=bf16")
  CFGS+=("weights=q4w16_a14_s2,kernels=triton,depth=skip:2,head=$N1,head_dtype=bf16")
fi
if [[ -f results/train/$N2/head.pt ]]; then
  CFGS+=("weights=q4nv_a14_s2,kernels=vllm,depth=skip:2,head=$N2,head_dtype=bf16")
fi
[[ ${#CFGS[@]} -gt 0 ]] || { echo "no trained heads"; finish j1_train; exit 1; }

SPEC="$(IFS=';'; echo "${CFGS[*]}")"
RUN_GPU=rtx run 75m r1_dev_j1_h python scripts/r1_sample.py --engine edge --model "$M" --data "$DEV" \
  --configs "$SPEC" --out-dir results/r1_dev_j1_h
RUN_GPU=cpu run 30m score_dev_j1_h env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j1_h
finish j1_train
