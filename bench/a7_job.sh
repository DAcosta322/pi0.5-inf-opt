#!/usr/bin/env bash
# a5_pk1 with six SigLIP layers removed (2026-12-16): LoRA r32 on SigLIP, Gemma and the expert, 128 pooled tokens,
# one Euler pass onto the teacher's 10-step samples, and vitdrop=15:21 (SigLIP layers 15-20 do not run; the least
# harmful stretch untrained, REPORT.md "Layer removal"), 240 minutes on a B200 at lr 1e-4. Once the prefix is pooled,
# SigLIP (27 layers, about 90 us each) is the largest stage. Then R1 (bf16 and deployable) and a latency rung.
# Two parts at once: v6 drops layers 15-20 (pooled one pass: 5.33 ms p50 on the original weights, against 6.01 with
# all layers; job vd_probe), v12 drops layers 12-23 (4.81 ms).
#   scripts/modal_jobs.sh submit a7 bash bench/a7_job.sh v6
#   scripts/modal_jobs.sh submit a7b bash bench/a7_job.sh v12
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?v6 or v12}"
echo "a7 $PART job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
case $PART in
  v6) VD=15:21 ;;
  v12) VD=12:24 ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
N=a7_pk1$PART LEV="tokens=pool2,vitdrop=$VD,depth=skip:1,schedule=euler1"
run 260m train_$N python -m pi05_train.train_distill --mode lora --tokens pool2 --vit-drop $VD --skip 1 \
  --towers prefix,expert,siglip --rank 32 --lr 1e-4 --objective endpoint --passes 1 --energy-weight 0.1 --samples 4 \
  --train "$TR" --teacher-cache "$TC" --max-minutes 240 --eval-every 3000 --out $T/$N --export checkpoints/$N
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 \
    --rungs "A7:weights=q1v_$N,kernels=best,$LEV" --out results/ladder_$N.json
fi
finish "a7 $PART"
