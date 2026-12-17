#!/usr/bin/env bash
# a10_kp (2026-12-16): the one-pass adapter on all 512 image tokens with LoRA on Gemma's prefix as well as the expert.
# With the corrected energy loss, a8_k1 (LoRA r32 on the expert only) fixed the spread (0.98-1.0) and passes R1's energy
# and shift rows, but fails clean out-of-cloud narrowly (+3.86 against +3; 8.16 ms). Its excess is mostly the shape of
# the joints' per-frame distributions, not spread or the gripper (REPORT.md, round 3): a fit limit of one pass. Adapters
# on the prefix let the keys and values the expert reads adapt to one-step sampling; the merged weights cost nothing at
# inference. Otherwise a8_k1's recipe (rank 32, one pass, energy weight 0.1, 4 samples), 180 minutes on a B200.
# Then R1 (bf16 and deployable) and a latency rung. R1's test frames have scored many one-pass variants, so a pass here
# also needs the second test set (bench/r1t2_job.sh) before it counts.
#   scripts/modal_jobs.sh submit a10 bash bench/a10_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a10 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
N=a10_kp
LEV="schedule=euler1,depth=skip:1"
run 200m train_$N python -m pi05_train.train_distill --mode lora --towers prefix,expert --rank 32 --skip 1 \
  --objective endpoint --passes 1 --energy-weight 0.1 --samples 4 --train "$TR" --teacher-cache "$TC" \
  --max-minutes 180 --eval-every 3000 --out $T/$N --export checkpoints/$N
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 \
    --rungs "K1:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "a10"
