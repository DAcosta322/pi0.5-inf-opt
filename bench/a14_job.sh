#!/usr/bin/env bash
# Stage 3 of the strict 5 ms plan (2026-12-17): SwiftKV-style K/V-only Gemma layers (arXiv 2410.03960). Under
# depth=skip:S the S layers before the last one (and the last) project K/V from the residual stream the last full layer
# leaves; a rank-256 LoRA on exactly those layers' k and v (pi05_train/distill.py, tower "kv": full rank for their
# 256 outputs) learns to read the deeper layers' K/V out of that stale stream. Every full layer keeps its weights, so
# q1v's codes are unchanged; the exported checkpoint merges the adapters into the k / v weights (bf16 in q1v).
# Untrained, skip:2 fails R1 (shift 0.14); the closed-form read-out cut:15 reaches energy 0.016 but needs per-position
# intercepts the deployed projections do not have, so training starts from the original weights (LoRA B = 0).
# a12 measured 0.27 ms per K/V-only layer: a14_s2 (skip:2, 8.38 ms with H2's head) and a14_s4 (skip:4, about 7.8 ms).
# Velocity targets from the teacher caches (126,624 frames), 75 minutes each on a B200, side by side.
# Go (decided before scoring): a run passes stage 3 if its deployable dev arm passes R1 with every shift bound <= 0.04.
# Dev frames only.
#   scripts/modal_jobs.sh submit a14 bash bench/a14_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a14 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
T=results/train
DEV=data/droid101_dev.npz
COMMON=(--mode lora --towers kv --rank 256 --lr 1e-4 --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2 --eval-every 3000)
RUN_GPU=cpu run 30m cpu_tests_a14 python -m pytest -q tests/test_cpu.py
RUN_GPU=rtx run 30m smoke_a14 python -m pi05_train.train_distill "${COMMON[@]}" --skip 4 --steps 2 --batch 2 \
  --eval-frames 2 --eval-samples 2 --workers 2 --out $T/a14_smoke
if [[ " ${FAILED_STEPS[*]} " == *" smoke_a14 "* ]]; then
  echo "smoke run failed: no training"; finish a14; exit 1
fi
for S in 2 4; do
  N=a14_s$S
  [[ -f checkpoints/$N/config.json ]] && continue
  run_bg 100m train_$N python -m pi05_train.train_distill "${COMMON[@]}" --skip $S --max-minutes 75 --out $T/$N \
    --export checkpoints/$N
done
wait_bg
HEADS=t1c_k2
[[ -f $T/a13_h/head.pt ]] && HEADS="t1c_k2 a13_h"
for S in 2 4; do
  N=a14_s$S
  [[ -f checkpoints/$N/config.json ]] || { echo "no checkpoint $N"; continue; }
  if [[ ! -f results/quant/q1v_$N.json ]]; then  # calibrated at full depth: depth=skip leaves MLPs unrun
    run 40m calib_$N python scripts/calibrate_quant.py --model checkpoints/$N --recipes q1a --suffix "_$N" \
      --calib-lossy schedule=euler1 --out results/calib_$N.json
    run 20m derive_$N env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base "q1a_$N" \
      --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name "q1v_$N"
    [[ -f results/quant/q1v_$N.json ]] && rm -f "results/quant/q1a_$N.json" "results/quant/q1a_$N.safetensors"
  fi
  C="depth=skip:$S,head=t1c_k2"
  for H in $HEADS; do
    [[ -f results/quant/q1v_$N.json ]] && C="$C;weights=q1v_$N,kernels=best,depth=skip:$S,head=$H"
  done
  run 60m r1_dev_$N python scripts/r1_sample.py --model checkpoints/$N --data $DEV --configs "$C" \
    --out-dir results/r1_dev_$N
  run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
done
finish a14
