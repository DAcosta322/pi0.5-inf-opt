#!/usr/bin/env bash
# a1_pool again, with more capacity and a longer schedule (2026-12-15; DISTILL_PLAN "a1_pool fails narrowly").
# a1_pool (LoRA rank 32 on SigLIP, Gemma and the expert, tokens=pool2, depth=skip:1; 180 min on the Slurm RTX, 21,830
# steps) missed R1 narrowly. Its dev energy coefficient fell from 0.054 at step 2,000 to 0.033 at 16,000 and then
# stayed there as the learning rate reached zero; its spread fell from 1.21 at step 0 (pooling alone widens the
# samples) to 1.08. a3_r64: rank 64 and 240 minutes on a B200 (about twice the frames per second, so about 2.5 times
# the steps), on the same frames and cached targets. Then R1 (bf16 and deployable, bench/distill_common.sh) and
# latency against H2. Job a2 fits a noise scale for a1_pool on the dev split meanwhile; if a3_r64 is still too
# dispersed, the same fit applies to it.
#   scripts/modal_jobs.sh submit a3 bash bench/a3_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a3 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train,data/droid_train2
TC=data/teacher_cache/s8,data/teacher_cache/s8_t2
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval
LEV="tokens=pool2,depth=skip:1"
run 260m train_a3_r64 python -m pi05_train.train_distill --mode lora --tokens pool2 --skip 1 \
  --towers prefix,expert,siglip --rank 64 --train "$TR" --teacher-cache "$TC" --max-minutes 240 \
  --eval-every 3000 --out $T/a3_r64 --export checkpoints/a3_r64
distill_eval a3_r64 "$LEV"
if [[ -f results/quant/q1v_a3_r64.json ]]; then
  B="weights=q1v_a3_r64,kernels=best,$LEV"
  run 30m ladder_a3 python bench/ladder.py --model checkpoints/a3_r64 --baseline-iters 0 \
    --rungs "A3C4:schedule=warp4s070,$B,noise=1.03" --out results/ladder_a3.json
fi
finish a3
