#!/usr/bin/env bash
# Distillation round 1, adapters (pi05_train/train_distill.py --mode lora): LoRA (rank 32) on the frozen pi05_droid
# weights, trained with a lever switched on, merged into checkpoints/<name>; then R1 on that checkpoint
# (bench/distill_common.sh) and latency.
#   a1_pool    tokens=pool2 (128 image tokens instead of 512), depth=skip:1; adapters on SigLIP, Gemma and the expert
#   a1_merge6  the same with merge=vit:6: SigLIP averages 2x2 patches before its layer 6, so layers 6-26 run on 64
#              tokens per camera (about 1.2 ms less vision; untrained, it moves actions about as much as pool2 alone)
#   a1_pp      a1_pool with prop=both: +log 4 on the pooled tokens' attention logits in Gemma and the expert, so each
#              gets the attention mass of its 4 patches (ToMe's proportional attention; untrained, it halves pool2's
#              change to the actions in a CPU probe). Runs only if bench/merge_check.py passes the prop lanes.
#   (a1_skip4, depth=skip:4 with adapters, was dropped for a1_merge6: the student covers depth)
# First bench/merge_check.py: the fast lane's merge and prop levers against the reference model on the golden inputs.
# The ladder runs on the original checkpoint: merged adapters change no shape, so latency does not depend on them.
# Training frames: data/droid_train plus data/droid_train2 (85k frames fetched 2026-12-14), whose teacher cache
# (data/teacher_cache/s8_t2) the first job to run builds.
#   scripts/gpu_submit.sh --time 12:00:00 --name d1 bash bench/d1_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "d1 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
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
fi
echo "training frames: $TR; teacher caches: $TC"
. bench/kernel_flags.sh   # the engine lanes' flags (training runs the reference model, which ignores them)
run 30m merge_check python bench/merge_check.py --merge 6 --merge 3 --prop both --prop prefix \
  --base "weights=q1v,kernels=best" --out results/merge_check.json
PROP_OK=0 MERGE_OK=0   # per lever: the lane must match the reference model before its R1 arms mean anything
grep -q '^prop=both: .* -> ok' $LOG/merge_check.log && PROP_OK=1
grep -q '^merge=vit:6: .* -> ok' $LOG/merge_check.log && MERGE_OK=1

run 260m train_a1_pool python -m pi05_train.train_distill --mode lora --tokens pool2 --skip 1 \
  --towers prefix,expert,siglip --rank 32 --train "$TR" --teacher-cache "$TC" --max-minutes 180 \
  --eval-every 2000 --out $T/a1_pool --export checkpoints/a1_pool
if [[ $PROP_OK == 1 ]]; then
  run 200m train_a1_pp python -m pi05_train.train_distill --mode lora --tokens pool2 --prop both --skip 1 \
    --towers prefix,expert,siglip --rank 32 --train "$TR" --teacher-cache "$TC" --max-minutes 180 \
    --eval-every 2000 --out $T/a1_pp --export checkpoints/a1_pp
else
  echo "merge_check failed: skipping a1_pp (prop=both)"
fi
run 220m train_a1_merge6 python -m pi05_train.train_distill --mode lora --tokens pool2 --merge-vit 6 --skip 1 \
  --towers prefix,expert,siglip --rank 32 --train "$TR" --teacher-cache "$TC" --max-minutes 170 \
  --eval-every 2000 --out $T/a1_merge6 --export checkpoints/a1_merge6

. bench/distill_common.sh   # distill_eval
distill_eval a1_pool "tokens=pool2,depth=skip:1"
if [[ $MERGE_OK == 1 ]]; then
  distill_eval a1_merge6 "tokens=pool2,merge=vit:6,depth=skip:1"
else
  echo "merge_check failed for merge=vit:6: a1_merge6 trained but not scored (fix the lane, then distill_eval)"
fi
[[ $PROP_OK == 1 ]] && distill_eval a1_pp "tokens=pool2,prop=both,depth=skip:1"

B="weights=q1v,kernels=best"
RUNGS="C4:schedule=warp4s070,$B,depth=skip:1,noise=1.03;H2:$B,depth=skip:1,head=t1c_k2"
RUNGS+=";P2:schedule=warp4s070,tokens=pool2,$B,depth=skip:1,noise=1.03;P2h:tokens=pool2,$B,depth=skip:1,head=t1c_k2"
RUNGS+=";M6:schedule=warp4s070,tokens=pool2,merge=vit:6,$B,depth=skip:1,noise=1.03"
RUNGS+=";M6h:tokens=pool2,merge=vit:6,$B,depth=skip:1,head=t1c_k2"
RUNGS+=";M3h:tokens=pool2,merge=vit:3,$B,depth=skip:1,head=t1c_k2"
[[ $PROP_OK == 1 ]] && RUNGS+=";PPh:tokens=pool2,prop=both,$B,depth=skip:1,head=t1c_k2"
run 40m ladder_d1 python bench/ladder.py --baseline-iters 0 --rungs "$RUNGS" --out results/ladder_d1.json
finish d1
