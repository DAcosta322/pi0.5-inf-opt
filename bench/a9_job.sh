#!/usr/bin/env bash
# Pooled image tokens with one or two trained expert passes, started from a5_r32's adapters and trained with the
# corrected energy loss (2026-12-16). a5_r32 (128 pooled tokens, skip:1, LoRA r32 on SigLIP, Gemma and the expert,
# velocity targets, 240 minutes) came closest of the pooled adapters: R1 energy bound 0.030 at 10 steps, but out-of-cloud
# +4.8 and 0.042 under C4's 4-step schedule (7.40 ms). a5_pk1 trained one pass on the same layout from scratch with the
# old, biased energy term: spread 1.16, energy 0.050. Here the pooled model a5_r32 already fits starts each run, so the
# budget goes into the few-pass conversion, and the energy term now pulls the spread toward the teacher's.
# Two parts at once on B200s (same towers and rank as a5_r32, lr 1e-4, energy weight 0.3, 4 samples, 240 minutes):
#   k1  a9_pk1: one pass (schedule=euler1), about 5.8 ms (PK1)
#   k2  a9_pk2: two passes (schedule=euler2), about 6.3 ms
# Each then gets R1 (bf16 and deployable, bench/distill_common.sh) and a latency rung.
#   scripts/modal_jobs.sh submit a9k1 bash bench/a9_job.sh k1
#   scripts/modal_jobs.sh submit a9k2 bash bench/a9_job.sh k2
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?k1 or k2}"
echo "a9 $PART job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
case $PART in
  k1) N=a9_pk1 K=1 RUNG=PK1 ;;
  k2) N=a9_pk2 K=2 RUNG=PK2 ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
LEV="tokens=pool2,depth=skip:1,schedule=euler$K"
INIT=$T/a5_r32/adapter.pt
[[ -f $INIT ]] || { echo "missing $INIT"; exit 2; }
run 260m train_$N python -m pi05_train.train_distill --mode lora --tokens pool2 --skip 1 --towers prefix,expert,siglip \
  --rank 32 --lr 1e-4 --init-adapter $INIT --objective endpoint --passes $K --energy-weight 0.3 --samples 4 \
  --train "$TR" --teacher-cache "$TC" --max-minutes 240 --eval-every 3000 --out $T/$N --export checkpoints/$N
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 \
    --rungs "$RUNG:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "a9 $PART"
