#!/usr/bin/env bash
# Phase 4b (LIBERO head + smoke): train numerics-aware 2-pass SamplerHead on checkpoints/libero_s2 under
# q4a8_f_libero_s2 --skip 2 (45 min B200, ~$5.60), then run a 4-episode standalone EdgeEngine LIBERO smoke check
# (ENGINE=edge, Mesa renderer) before committing to the full 500-pair clean + perturbed closed-loop evaluation.
#
#   scripts/modal_jobs.sh submit j1_libero_head bash bench/j1_libero_head.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/j1_libero
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

M=checkpoints/libero_s2
ORIG=checkpoints/pi05_libero_vllm
TR=data/libero_train
TC=data/teacher_cache/libero_s8
DEV=data/libero_frames.npz
N=j1_libero_h_w4a8f

COMMON=(--model "$M" --cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 3e-4 --weights q4a8_f_libero_s2 --skip 2 --tail-weight 0.5
  --train "$TR" --teacher-cache "$TC" --dev "$DEV")

if [[ ! -f results/train/$N/head.pt ]]; then
  RUN_GPU=rtx run 25m smoke_$N python -m pi05_train.train_sampler "${COMMON[@]}" \
    --steps 3 --batch 2 --eval-every 3 --eval-frames 4 --workers 2 --out results/train/${N}_smoke
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_$N "* ]]; then
    echo "smoke failed: aborting $N"; finish j1_libero_head; exit 1
  fi
  RUN_GPU=b200 run 75m train_$N python -m pi05_train.train_sampler "${COMMON[@]}" \
    --batch 32 --steps 20000 --max-minutes 45 --eval-every 2000 --out results/train/$N
fi

[[ -f results/train/$N/head.pt ]] || { echo "missing head $N"; finish j1_libero_head; exit 1; }

# 4-episode smoke test on standalone zero-vLLM EdgeEngine (Mesa renderer) across libero_10 tasks 0,5 x 2 trials
SPEC="weights=q4a8_f_libero_s2,kernels=triton,depth=skip:2,head=$N,head_dtype=bf16"
RUN_GPU=rtxw run 45m smoke_libero_edge env ENGINE=edge MODEL="$ROOT/$M" \
  OUT_ROOT="$ROOT/results/r2_libero_j1_smoke" LIBERO_EGL_VENDOR=Mesa \
  bash bench/libero_job.sh "$SPEC" --workers 2 --suites libero_10 --tasks 0,5 --trials 2 --block 1
finish j1_libero_head
