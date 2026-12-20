#!/usr/bin/env bash
# Phase 2b (Conditional QAD): full-model Quantization-Aware Distillation (STE weight + activation fake-quant)
# on Gemma prefix + Action Expert (SigLIP frozen in deployed FP8) starting from checkpoints/a14_s2 against the
# lossless original teacher checkpoints/pi05_droid_vllm (velocity cache + full-depth K/V distillation), followed by
# artifact quantization, warm-started 2-pass SamplerHead refit, and standalone EdgeEngine dev R1 evaluation.
#
#   scripts/modal_jobs.sh submit j2_qad bash bench/j2_qad_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/j2
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

ORIG=checkpoints/pi05_droid_vllm
INIT=checkpoints/a14_s2
DEV=data/droid101_dev.npz

QAD_COMMON=(--mode student --model "$ORIG" --init-weights "$INIT" --keep-text all --keep-vit all
  --skip 2 --freeze-vision --kv-weight 0.5 --tok-weight 0.0 --lr 3e-5 --ema 0.999
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

# Step 1: fast RTX smoke check of QAD + export for both q4a8_f and q4nv before launching B200s.
if [[ ! -f checkpoints/j2_w4a8f/config.json || ! -f checkpoints/j2_nvfp4/config.json ]]; then
  RUN_GPU=rtx run 25m smoke_j2_qad bash -c "
    python -m pi05_train.train_distill ${QAD_COMMON[*]} --qat-recipe q4a8_f --steps 2 --batch 2 --samples 2 --points 2 --eval-frames 2 --eval-samples 2 --workers 2 --out results/train/j2_w4a8f_smoke --export checkpoints/j2_w4a8f_smoke &&
    python -m pi05_train.train_distill ${QAD_COMMON[*]} --qat-recipe q4nv   --steps 2 --batch 2 --samples 2 --points 2 --eval-frames 2 --eval-samples 2 --workers 2 --out results/train/j2_nvfp4_smoke &&
    rm -rf checkpoints/j2_w4a8f_smoke
  "
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_j2_qad "* ]]; then
    echo "QAD smoke failed: aborting B200"; finish j2_qad; exit 1
  fi
fi

# Step 2: parallel 60-minute B200 QAD runs (~$7.50 each).
[[ -f checkpoints/j2_w4a8f/config.json ]] || RUN_GPU=b200 run_bg 90m qad_j2_w4a8f \
  python -m pi05_train.train_distill "${QAD_COMMON[@]}" --qat-recipe q4a8_f \
  --batch 16 --samples 4 --points 3 --max-minutes 60 --eval-every 2000 \
  --out results/train/j2_w4a8f --export checkpoints/j2_w4a8f

[[ -f checkpoints/j2_nvfp4/config.json ]] || RUN_GPU=b200 run_bg 90m qad_j2_nvfp4 \
  python -m pi05_train.train_distill "${QAD_COMMON[@]}" --qat-recipe q4nv \
  --batch 16 --samples 4 --points 3 --max-minutes 60 --eval-every 2000 \
  --out results/train/j2_nvfp4 --export checkpoints/j2_nvfp4

wait_bg

# Step 3: calibrate/quantize exported QAD checkpoints in parallel on RTX.
if [[ -f checkpoints/j2_w4a8f/config.json && ! -f results/quant/q4a8_f_j2_w4a8f.json ]]; then
  RUN_GPU=rtx run_bg 60m calib_j2_w4a8f python scripts/calibrate_quant.py \
    --model checkpoints/j2_w4a8f --recipes q4a8_f,q4w16 --suffix _j2_w4a8f \
    --calib-lossy schedule=euler1 --out results/j2/calib_j2_w4a8f.json
fi
if [[ -f checkpoints/j2_nvfp4/config.json && ! -f results/quant/q4nv_j2_nvfp4.json ]]; then
  RUN_GPU=rtx run_bg 60m calib_j2_nvfp4 python scripts/calibrate_quant.py \
    --model checkpoints/j2_nvfp4 --recipes q4nv --suffix _j2_nvfp4 \
    --calib-lossy schedule=euler1 --out results/j2/calib_j2_nvfp4.json
fi
wait_bg

# Step 4: parallel 45-minute B200 warm-started 2-pass SamplerHead refit (~$5.60 each).
HEAD_COMMON=(--cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 1.5e-4 --skip 2 --tail-weight 0.5
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

if [[ -f results/quant/q4a8_f_j2_w4a8f.json && ! -f results/train/j2_h_w4a8f/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j2_h_w4a8f python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j2_w4a8f --weights q4a8_f_j2_w4a8f \
    --init-head results/train/j1_h_w4a8f/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j2_h_w4a8f
fi
if [[ -f results/quant/q4nv_j2_nvfp4.json && ! -f results/train/j2_h_nvfp4/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j2_h_nvfp4 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j2_nvfp4 --weights q4nv_j2_nvfp4 \
    --init-head results/train/j1_h_nvfp4/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j2_h_nvfp4
fi
wait_bg

# Step 5: standalone EdgeEngine dev R1 evaluation (H=8 formal + H=15 diagnostic).
if [[ -f results/train/j2_h_w4a8f/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j2_w4a8f python scripts/r1_sample.py --engine edge \
    --model checkpoints/j2_w4a8f --data "$DEV" \
    --configs "weights=q4a8_f_j2_w4a8f,kernels=triton,depth=skip:2,head=j2_h_w4a8f,head_dtype=bf16;weights=q4w16_j2_w4a8f,kernels=triton,depth=skip:2,head=j2_h_w4a8f,head_dtype=bf16" \
    --out-dir results/r1_dev_j2
fi
if [[ -f results/train/j2_h_nvfp4/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j2_nvfp4 python scripts/r1_sample.py --engine edge \
    --model checkpoints/j2_nvfp4 --data "$DEV" \
    --configs "weights=q4nv_j2_nvfp4,kernels=vllm,depth=skip:2,head=j2_h_nvfp4,head_dtype=bf16" \
    --out-dir results/r1_dev_j2
fi
wait_bg

RUN_GPU=cpu run 30m score_dev_j2 env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j2
finish j2_qad
