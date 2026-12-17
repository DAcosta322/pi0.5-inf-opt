#!/usr/bin/env bash
# p1 (2026-12-16): a5_pk1 (LoRA r32 on SigLIP, Gemma and the expert; 128 pooled image tokens; one Euler pass) trained on
# with the corrected energy loss and an average of the weights.
#   Why: a5_pk1 trained with the energy loss that counted matched-noise teacher samples as independent draws, which
#   widens the samples: dev spread 1.14-1.16 and energy coefficient 0.056 (R1 caps its bound at 0.03). On the expert alone
#   the corrected loss took one pass to spread 0.96-0.98 and energy 0.019-0.020 (a8_k1).
#   What changes against a5_pk1: the corrected loss (in the trainer since a8), --ema 0.999, and the start: a5_pk1's
#   adapter near the end of its schedule instead of zero, with a fresh optimizer and a 150-minute cosine from 1e-4.
# Then R1 (bf16 and deployable) and a latency rung, back to back and at 15 Hz.
#   scripts/modal_jobs.sh submit p1 bash bench/p1_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "p1 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
N=p1
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
INIT=$T/$N/init_adapter.pt   # a copy: a5_pk1's file is rewritten until its run ends
mkdir -p $T/$N
[[ -f $INIT ]] || cp $T/a5_pk1/adapter.pt $INIT || exit 1
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
LEV="tokens=pool2,depth=skip:1,schedule=euler1"
run 180m train_$N python -m pi05_train.train_distill --mode lora --tokens pool2 --skip 1 --towers prefix,expert,siglip \
  --rank 32 --lr 1e-4 --objective endpoint --passes 1 --energy-weight 0.1 --samples 4 --ema 0.999 --init-adapter $INIT \
  --train "$TR" --teacher-cache "$TC" --max-minutes 150 --eval-every 3000 --out $T/$N --export checkpoints/$N
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 --pace-hz 15 \
    --rungs "PK1:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "p1"
