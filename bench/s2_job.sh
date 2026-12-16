#!/usr/bin/env bash
# Student round 2, toward 2.5 ms: compress the trained student s1 further, then train it for one expert pass.
# This script is read when the job starts, so it can still change after s1 (job 1503) and d2 (job 1508) report.
#   s2v   checkpoints/s1 with its Gemma MLPs pruned to 8,192 of 16,384 channels (s1's most important, by mean |input of
#         down_proj| x column norm; SPAR, #218 of vla_inference_papers.md, prunes pi0.5's Gemma MLPs to 10-50% and
#         recovers by fine-tuning) and SigLIP's 2x2 averaging before its 5th layer (merge=vit:4: s1's SigLIP layers
#         4-9, teacher layers 10-26, run on 64 tokens per camera; s1 has no teacher layers 3-6, so layers 0-2 and 7
#         stay at full resolution). Every weight trained on the original's cached velocities (--cache-model), with the
#         K/V and token terms against s1. Estimated 0.6 ms less than s1.
#   s2_k1 s2v fine-tuned for one pass (as d2's s1_k1): estimated 1.9-2.1 ms with everything.
# s2v and s2_k1 run only if s1 came near R1 (bf16 arm, worst-subset e_mean bound at most 0.15, as d2 gates s1_k1):
# compressing a student that misses R1 by 10x only adds error. Otherwise (and without checkpoints/s1) the full-depth
# student w1 runs: all 18 Gemma/expert and 27 SigLIP layers, Gemma MLPs pruned to 8,192 channels,
# tokens=pool2,merge=vit:6,depth=skip:1 (about 5.8 ms with C4's schedule, about 4.2 ms with one pass). It asks
# whether cutting width keeps the policy better than cutting depth: on 2026-12-14, s1 (8 of 18 layers) sat at
# energy coefficient 0.28 on its own training frames as on dev frames (CPU probes, results/REPORT.md), a fit limit.
# Then R1 (bench/distill_common.sh) and latency.
#   scripts/gpu_submit.sh --time 12:00:00 --name s2 --after <d1 job> bash bench/s2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "s2 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train
TC=data/teacher_cache/s8
ORIG=checkpoints/pi05_droid_vllm
complete() { python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' \
  "$1/meta.json" 2> /dev/null; }
if grep -q "^exit 0" results/logs/fetch_droid_train2.log 2> /dev/null; then
  complete data/teacher_cache/s8_t2 || run 75m tcache_t2 python -m pi05_train.teacher_cache --train data/droid_train2 \
    --out data/teacher_cache/s8_t2
  if complete data/teacher_cache/s8_t2; then
    TR+=",data/droid_train2"
    TC+=",data/teacher_cache/s8_t2"
  fi
fi
echo "training frames: $TR; teacher caches: $TC"
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval

S1_E=$(python3 -I - results/r1_s1/scored/table.json <<'PY'
import json, sys
try:
    arms = json.load(open(sys.argv[1]))["arms"]
except (OSError, ValueError, KeyError):
    print(9)
    raise SystemExit
vals = [s["rows"].get("e_mean", {}).get("bound") for name, a in arms.items() if "weights=" not in name and "error" not in a
        for s in a["subsets"].values()]
vals = [v for v in vals if v is not None]
print(max(vals) if vals else 9)
PY
)
echo "s1 in R1 (bf16, worst subset e_mean bound; 9 = no result): $S1_E"
if [[ -f checkpoints/s1/config.json ]] && python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 0.15 else 1)' "$S1_E"; then
  LEV="tokens=pool2,merge=vit:4"
  run 270m train_s2v python -m pi05_train.train_distill --mode student --model checkpoints/s1 --cache-model $ORIG \
    --keep-text all --keep-vit all --ffn-keep 8192 --tokens pool2 --merge-vit 4 --kv-weight 0.1 --tok-weight 0.1 \
    --lr 5e-5 --train "$TR" --teacher-cache "$TC" --max-minutes 250 --eval-every 2000 --out $T/s2v \
    --export checkpoints/s2v
  distill_eval s2v "$LEV"
  if [[ -f checkpoints/s2v/config.json ]]; then
    run 180m train_s2_k1 python -m pi05_train.train_distill --mode student --model checkpoints/s2v \
      --cache-model $ORIG --keep-text all --keep-vit all --tokens pool2 --merge-vit 4 --objective endpoint \
      --passes 1 --energy-weight 0.1 --samples 4 --kv-weight 0.1 --tok-weight 0.1 --lr 3e-5 --train "$TR" \
      --teacher-cache "$TC" --max-minutes 160 --eval-every 1000 --out $T/s2_k1 --export checkpoints/s2_k1
    distill_eval s2_k1 "$LEV,schedule=euler1"
  fi
  for name in s2_k1 s2v; do  # latency: both share one shape
    if [[ -f results/quant/q1v_$name.json ]]; then
      W="weights=q1v_$name,kernels=best,$LEV"
      run 30m ladder_s2 python bench/ladder.py --model "checkpoints/$name" --baseline-iters 0 \
        --rungs "S2K1:$W,schedule=euler1;S2K2:$W,schedule=euler2;S2W4:schedule=warp4s070,$W,noise=1.03" \
        --out results/ladder_s2.json
      break
    fi
  done
else
  echo "no checkpoints/s1, or s1 far outside R1 (e_mean bound $S1_E > 0.15): training the full-depth student w1"
  run 380m train_w1 python -m pi05_train.train_distill --mode student --keep-text all --keep-vit all --ffn-keep 8192 \
    --tokens pool2 --merge-vit 6 --skip 1 --kv-weight 0.1 --tok-weight 0.1 --lr 5e-5 --train "$TR" \
    --teacher-cache "$TC" --max-minutes 360 --eval-every 3000 --out $T/w1 --export checkpoints/w1
  distill_eval w1 "tokens=pool2,merge=vit:6,depth=skip:1"
  if [[ -f checkpoints/w1/config.json ]]; then
    RUNGS="W1e10:tokens=pool2,merge=vit:6,depth=skip:1"
    [[ -f results/quant/q1v_w1.json ]] && RUNGS+=";W1:schedule=warp4s070,tokens=pool2,merge=vit:6,weights=q1v_w1,kernels=best,depth=skip:1,noise=1.03"
    run 30m ladder_w1 python bench/ladder.py --model checkpoints/w1 --baseline-iters 0 --rungs "$RUNGS" \
      --out results/ladder_w1.json
  fi
fi
finish s2
