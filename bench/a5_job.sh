#!/usr/bin/env bash
# Two adapters with 128 pooled image tokens (tokens=pool2, depth=skip:1), trained on a B200 (2026-12-16), in two parts
# that run at the same time:
#   pool  a5_r32: a1_pool's recipe (LoRA r32 on SigLIP, Gemma and the expert, velocity targets) for 240 minutes
#         instead of 180 on the slower Slurm RTX (about 3 times the steps), at lr 1e-4 instead of 2e-4. a1_pool missed
#         R1 narrowly (energy bound 0.033 against 0.03, shift 0.051-0.070 against 0.05) with its dev score still
#         falling until the learning rate decayed; a3_r64 (rank 64, 2e-4, 240 minutes) was worse (dev 0.047 against
#         0.033) after its dev error jumped at step 9,000, so the longer run halves the rate instead of raising rank.
#   k1    a5_pk1: the same towers and pooling trained for one Euler pass onto the teacher's 10-step samples (a1_k1's
#         endpoint objective; a1_k1 reached R1 energy 0.014 on the expert alone). Pooling plus one pass removes about
#         2.4 ms of prefix and 1.5 ms of denoising from C4: about 5.9 ms estimated.
# Each then gets R1 (bf16 and deployable, bench/distill_common.sh) and a latency rung.
#   scripts/modal_jobs.sh submit a5p bash bench/a5_job.sh pool
#   scripts/modal_jobs.sh submit a5k bash bench/a5_job.sh k1
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?pool or k1}"
echo "a5 $PART job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
COMMON=(--mode lora --tokens pool2 --skip 1 --towers prefix,expert,siglip --rank 32 --lr 1e-4 --train "$TR"
  --teacher-cache "$TC" --max-minutes 240 --eval-every 3000)
if [[ $PART == pool ]]; then
  N=a5_r32 LEV="tokens=pool2,depth=skip:1"
  run 260m train_$N python -m pi05_train.train_distill "${COMMON[@]}" --out $T/$N --export checkpoints/$N
  RUNG="A5R:schedule=warp4s070,weights=q1v_$N,kernels=best,$LEV,noise=1.03"
elif [[ $PART == k1 ]]; then
  N=a5_pk1 LEV="tokens=pool2,depth=skip:1,schedule=euler1"
  run 260m train_$N python -m pi05_train.train_distill "${COMMON[@]}" --objective endpoint --passes 1 \
    --energy-weight 0.1 --samples 4 --out $T/$N --export checkpoints/$N
  RUNG="A5K:weights=q1v_$N,kernels=best,$LEV"
else
  echo "unknown part $PART"; exit 2
fi
distill_eval $N "$LEV"
if [[ -f results/quant/q1v_$N.json ]]; then
  run 30m ladder_$N python bench/ladder.py --model checkpoints/$N --baseline-iters 0 --rungs "$RUNG" \
    --out results/ladder_$N.json
fi
finish "a5 $PART"
