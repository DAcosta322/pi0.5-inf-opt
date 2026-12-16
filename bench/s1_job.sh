#!/usr/bin/env bash
# Distillation round 1, student (pi05_train/train_distill.py --mode student): a layer-pruned pi05_droid with every
# weight trained against the original (velocity at the teacher's trajectory points, plus K/V and image-token feature
# terms at 0.1), aimed at about 3.4 ms with C4's schedule:
#   Gemma and the action expert: teacher layers 0,1,5,6,10,14,16,17 (8 of 18); SigLIP: 0,1,2,7,10,13,22,24,25,26
#   (10 of 27); tokens=pool2 (128 image tokens). The layers follow a CPU probe that removed one Gemma+expert layer
#   pair, or three SigLIP layers, at a time (results/REPORT.md): the student keeps the layers whose removal moved
#   the actions most (the first and last layers of both towers, Gemma layers 5, 6, 14) and one layer from each of
#   the middle stretches whose removal mattered least.
# Training frames: data/droid_train, plus data/droid_train2 if its fetch finished (its teacher cache is built here).
# Then R1 on checkpoints/s1 (bench/distill_common.sh) and its latency. A rerun with results/train/s1/student.pt on disk
# exports those weights instead of training (--resume --export-only): the first run's node failed at step 21,000.
#   scripts/gpu_submit.sh --time 11:30:00 --name s1 bash bench/s1_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "s1 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train
TC=data/teacher_cache/s8
complete() { python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' \
  "$1/meta.json" 2> /dev/null; }
if grep -q "^exit 0" results/logs/fetch_droid_train2.log 2> /dev/null; then
  complete data/teacher_cache/s8_t2 || run 75m tcache_t2 python -m pi05_train.teacher_cache --train data/droid_train2 \
    --out data/teacher_cache/s8_t2
  if complete data/teacher_cache/s8_t2; then
    TR+=",data/droid_train2"
    TC+=",data/teacher_cache/s8_t2"
  fi
else
  echo "data/droid_train2 not fetched (results/logs/fetch_droid_train2.log): training on data/droid_train only"
fi
echo "training frames: $TR; teacher caches: $TC"
S1_ARGS=(--mode student --keep-text 0,1,5,6,10,14,16,17 --keep-vit 0,1,2,7,10,13,22,24,25,26 --tokens pool2
  --kv-weight 0.1 --tok-weight 0.1 --lr 1e-4 --train "$TR" --teacher-cache "$TC" --eval-every 3000 --out $T/s1)
if [[ -f checkpoints/s1/config.json ]]; then
  echo "checkpoints/s1 exists: evaluating it"
elif [[ -f $T/s1/student.pt ]]; then
  # The first run (2026-12-14, 17:37) stopped at step 21,000 of about 70,000 when its node failed (requeued as
  # this job). Its dev energy coefficient had been flat since step 3,000 (0.34 -> 0.31), and CPU probes on its
  # weights found a fit limit (results/REPORT.md), so the saved weights are exported and evaluated instead of
  # retraining for 9 hours.
  run 40m export_s1 python -m pi05_train.train_distill "${S1_ARGS[@]}" --resume $T/s1/student.pt --export-only \
    --export checkpoints/s1
else
  run 560m train_s1 python -m pi05_train.train_distill "${S1_ARGS[@]}" --max-minutes 540 --export checkpoints/s1
fi

. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
distill_eval s1 "tokens=pool2"
if [[ -f checkpoints/s1/config.json ]]; then
  RUNGS="S1e10:tokens=pool2"
  if [[ -f results/quant/q1v_s1.json ]]; then  # latency does not depend on weight values: 1 and 2 passes too (d2 trains them)
    W="weights=q1v_s1,kernels=best,tokens=pool2"
    RUNGS+=";S1:schedule=warp4s070,$W,noise=1.03;S1K1:$W,schedule=euler1;S1K2:$W,schedule=euler2"
  fi
  run 30m ladder_s1 python bench/ladder.py --model checkpoints/s1 --baseline-iters 0 --rungs "$RUNGS" \
    --out results/ladder_s1.json
fi
finish s1
