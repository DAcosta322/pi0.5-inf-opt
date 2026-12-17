#!/usr/bin/env bash
# a1_k1 retrained with the corrected energy loss (2026-12-16). train_distill.energy_distance used to count each model
# sample's matched teacher sample (same cached noise) in the cross term. That biased the term low, and at the teacher's
# samples the loss pushed samples apart. One-pass adapters came out 7-11% too wide, more so at a higher weight:
# a1_k1 (0.1) spread 1.085, a6_e3 (0.3) 1.110. Two parts at once on B200s, otherwise a1_k1's recipe
# (LoRA r32 on the expert, one pass, 4 samples, 120 minutes):
#   k1  a8_k1: energy weight 0.1 (a1_k1's)
#   e3  a8_e3: energy weight 0.3 (with an unbiased term, more weight should now narrow the spread)
# Each then gets R1 (bf16 and deployable: schedule=euler1, q1v_<name>, kernels=best) and a latency rung.
#   scripts/modal_jobs.sh submit a8k bash bench/a8_job.sh k1
#   scripts/modal_jobs.sh submit a8e bash bench/a8_job.sh e3
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?k1 or e3}"
echo "a8 $PART job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
LEV="schedule=euler1,depth=skip:1"
case $PART in
  k1) N=a8_k1 EW=0.1 ;;
  e3) N=a8_e3 EW=0.3 ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
run 140m train_$N python -m pi05_train.train_distill --mode lora --towers expert --rank 32 --skip 1 \
  --objective endpoint --passes 1 --energy-weight $EW --samples 4 --train "$TR" --teacher-cache "$TC" \
  --max-minutes 120 --eval-every 2000 --out $T/$N --export checkpoints/$N
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 \
    --rungs "K1:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "a8 $PART"
