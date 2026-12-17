#!/usr/bin/env bash
# a1_k1's over-dispersion addressed in training (2026-12-16), in two parts that run at the same time on B200s, each
# one change from a1_k1 (LoRA r32 on the expert, --objective endpoint --passes 1 --energy-weight 0.1 --samples 4,
# 120 minutes):
#   e3   a6_e3: --energy-weight 0.3. The energy distance between the model's and the teacher's samples of a frame is
#        the loss term that sees spread; at 0.1, a1_k1's dev spread stayed at 1.05-1.08 from step 4,000 on.
#   r64  a6_r64: rank 64 at lr 1e-4. One pass computes x - v(x): residual noise stays in the sample unless the
#        expert's velocity cancels it, which more adapter capacity may do better (a3's rank 64 at 2e-4 was unstable
#        on the pooled adapter, so the rate is halved).
# Each then gets R1 (bf16 and deployable: schedule=euler1, q1v_<name>, kernels=best) and a latency rung.
#   scripts/modal_jobs.sh submit a6e bash bench/a6_job.sh e3
#   scripts/modal_jobs.sh submit a6r bash bench/a6_job.sh r64
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?e3 or r64}"
echo "a6 $PART job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
LEV="schedule=euler1,depth=skip:1"
COMMON=(--mode lora --towers expert --skip 1 --objective endpoint --passes 1 --samples 4 --train "$TR"
  --teacher-cache "$TC" --max-minutes 120 --eval-every 2000)
case $PART in
  e3) N=a6_e3; run 140m train_$N python -m pi05_train.train_distill "${COMMON[@]}" --rank 32 --energy-weight 0.3 \
        --out $T/$N --export checkpoints/$N ;;
  r64) N=a6_r64; run 140m train_$N python -m pi05_train.train_distill "${COMMON[@]}" --rank 64 --lr 1e-4 \
        --energy-weight 0.1 --out $T/$N --export checkpoints/$N ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 \
    --rungs "K1:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "a6 $PART"
