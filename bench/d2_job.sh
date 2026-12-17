#!/usr/bin/env bash
# Distillation round 2: fewer expert passes (ideas from papers 182-306 of vla_inference_papers.md; README "Papers
# 182-306"). pi05_train/train_distill.py --objective endpoint: K Euler passes from a cached noise must land on the
# teacher's 10-step sample for that same noise, plus 0.1 x the energy distance between the frame's samples and its 8
# cached teacher samples, which keeps their spread (a single frozen pass at t=1 only gives the mean: spread 0.60).
# SnapFlow (2604.05656) and ESP (2610.07696) train pi0.5's expert for one step; 1Step-WAM (2610.15625) and APM
# (2611.22592) use same-noise teacher endpoints.
#   s1_k1  the student checkpoints/s1 (job s1), every weight fine-tuned for one pass (schedule=euler1); estimated
#          0.7 ms less than s1 with C4's 4-step schedule
#   s1_k2  the same for two passes (schedule=euler2): the fallback if one pass fails R1
#   a1_k1  pi05_droid with LoRA (rank 32) on the action expert only, for one pass with depth=skip:1 (estimated 0.6 ms
#          less than H2's two passes and head)
# Each is scored by R1 against the original's reference (bench/distill_common.sh), then latency.
# Parts (the first argument; default all, in this order): adapters (d1's three adapters, below) and k1 (the passes
# and the ladders). On Modal they run as two jobs at once:
#   scripts/modal_jobs.sh submit d2a bash bench/d2_job.sh adapters
#   scripts/modal_jobs.sh submit d2k bash bench/d2_job.sh k1
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:-all}"
[[ $PART == all || $PART == adapters || $PART == k1 ]] || { echo "unknown part $PART (all, adapters, k1)" >&2; exit 2; }
echo "d2 job ($PART) ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TR=data/droid_train
TC=data/teacher_cache/s8
ORIG=checkpoints/pi05_droid_vllm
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
. bench/kernel_flags.sh
. bench/distill_common.sh   # distill_eval

# d1's adapters first: their FP8 calibration failed in job d1 (2026-12-15: calibrated under depth=skip:1, so layer
# 16's MLP had no statistics; distill_eval now calibrates without the depth lever). This calibrates, derives
# q1v_<name> and samples the missing deployable R1 arms; the bf16 arms on disk are reused (r1_sample.py skips them).
if [[ $PART != k1 ]]; then
  distill_eval a1_pool "tokens=pool2,depth=skip:1"
  distill_eval a1_merge6 "tokens=pool2,merge=vit:6,depth=skip:1"
  distill_eval a1_pp "tokens=pool2,prop=both,depth=skip:1"
fi
[[ $PART == adapters ]] && { finish "d2 $PART"; exit; }

# The student's passes: fine-tune every weight of checkpoints/s1 on the original's cached samples (--cache-model);
# the K/V and token terms keep its prefix near s1's, and the trainer's eval compares with the original, as R1 does.
student_k() {  # student_k <passes> <minutes>
  run "$(($2 + 20))m" "train_s1_k$1" python -m pi05_train.train_distill --mode student --model checkpoints/s1 \
    --cache-model $ORIG --keep-text all --keep-vit all --tokens pool2 --objective endpoint --passes "$1" \
    --energy-weight 0.1 --samples 4 --kv-weight 0.1 --tok-weight 0.1 --lr 3e-5 --train "$TR" --teacher-cache "$TC" \
    --max-minutes "$2" --eval-every 1000 --out "$T/s1_k$1" --export "checkpoints/s1_k$1"
  distill_eval "s1_k$1" "tokens=pool2,schedule=euler$1"
}
# Only if s1 itself is within reach of R1: its bf16 arm (its levers, openpi's 10 steps; job s1) has a worst-subset
# e_mean bound of at most 0.15, five times the limit (round 2's trained token compressors reached 0.05-0.11). Fewer
# passes add error and do not repair the prefix, so a student far outside R1 is retrained or replaced instead; job s1
# measures the 1- and 2-pass latencies on s1's weights either way.
S1_E=$(python3 -I - results/r1_s1/scored/table.json <<'PY'
import json, sys
try:
    arms = json.load(open(sys.argv[1]))["arms"]
except (OSError, ValueError, KeyError):
    print(9)
    raise SystemExit
vals = [s["rows"].get("e_mean", {}).get("bound") for name, a in arms.items() if "weights=" not in name and "error" not in a
        for s in a["subsets"].values()]
vals = [v for v in vals if v is not None]
print(max(vals) if vals else 9)
PY
)
echo "s1 in R1 (bf16, worst subset e_mean bound; 9 = no result): $S1_E"
if [[ -f checkpoints/s1/config.json ]] && python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 0.15 else 1)' "$S1_E"; then
  student_k 1 170
  student_k 2 150
else
  echo "skipping s1_k1 and s1_k2: no checkpoints/s1, or s1 far outside R1 (e_mean bound $S1_E > 0.15)"
fi

run 140m train_a1_k1 python -m pi05_train.train_distill --mode lora --towers expert --rank 32 --skip 1 \
  --objective endpoint --passes 1 --energy-weight 0.1 --samples 4 --train "$TR" --teacher-cache "$TC" \
  --max-minutes 120 --eval-every 1000 --out $T/a1_k1 --export checkpoints/a1_k1
distill_eval a1_k1 "schedule=euler1,depth=skip:1"

# Latency. The fine-tuned checkpoints keep their base's shapes, so one ladder per shape: the student (1, 2 and C4's
# 4 steps) and pi05_droid (a1_k1's one pass against H2).
for k in 1 2; do
  if [[ -f results/quant/q1v_s1_k$k.json ]]; then
    W="weights=q1v_s1_k$k,kernels=best,tokens=pool2"
    run 30m ladder_s1k python bench/ladder.py --model "checkpoints/s1_k$k" --baseline-iters 0 \
      --rungs "S1K1:$W,schedule=euler1;S1K2:$W,schedule=euler2;S1W4:schedule=warp4s070,$W,noise=1.03" \
      --out results/ladder_s1k.json
    break
  fi
done
run 30m ladder_d2 python bench/ladder.py --baseline-iters 0 --out results/ladder_d2.json \
  --rungs "K1:schedule=euler1,weights=q1v,kernels=best,depth=skip:1;H2:weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
finish "d2 $PART"
