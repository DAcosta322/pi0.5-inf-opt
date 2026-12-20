#!/usr/bin/env bash
# Phase 4a (LIBERO prep): replicate a14_s2's depth=skip:2 rank-256 KV-LoRA on checkpoints/pi05_libero_vllm
# using existing data/libero_train + data/teacher_cache/libero_s8, then calibrate q4a8_f_libero_s2 and
# q4nv_libero_s2 on data/libero_frames.npz.
#
#   scripts/modal_jobs.sh submit j1_libero_prep bash bench/j1_libero_prep.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/j1_libero
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

LCK=checkpoints/pi05_libero_vllm
TR=data/libero_train
TC=data/teacher_cache/libero_s8
DEV=data/libero_frames.npz
N=libero_s2

COMMON=(--mode lora --model "$LCK" --towers kv --rank 256 --skip 2 --lr 1e-4
  --train "$TR" --teacher-cache "$TC" --dev "$DEV")

if [[ ! -f checkpoints/$N/config.json ]]; then
  RUN_GPU=rtx run 25m smoke_$N python -m pi05_train.train_distill "${COMMON[@]}" \
    --steps 2 --batch 2 --eval-frames 2 --eval-samples 2 --workers 2 --out results/train/${N}_smoke
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_$N "* ]]; then
    echo "smoke failed: aborting $N"; finish j1_libero_prep; exit 1
  fi
  RUN_GPU=b200 run 75m train_$N python -m pi05_train.train_distill "${COMMON[@]}" \
    --max-minutes 45 --eval-every 2000 --out results/train/$N --export checkpoints/$N
fi

[[ -f checkpoints/$N/config.json ]] || { echo "missing checkpoints/$N"; finish j1_libero_prep; exit 1; }

if [[ ! -f results/quant/q4a8_f_$N.json || ! -f results/quant/q4nv_$N.json ]]; then
  RUN_GPU=rtx run 60m calib_$N python scripts/calibrate_quant.py \
    --model checkpoints/$N --source libero --data "$DEV" --calib-trials 0,2 \
    --calib-lossy schedule=euler1 --recipes q4a8_f,q4nv --suffix "_$N" \
    --out results/j1_libero/calib_$N.json
fi
finish j1_libero_prep
