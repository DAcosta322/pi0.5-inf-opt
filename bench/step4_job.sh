#!/usr/bin/env bash
# One flow step fewer: schedule=warp4s070 (openpi's 4-step grid warped toward the data end) from 1.03 or 1.05 x the
# noise (noise lever: a wider start offsets the spread few steps lose; bench/sampler_study.py warp:4:0.7:g1.05 kept
# spread 0.85 where euler4, which failed R1 on spread, kept 0.80), with q1a and with q1v. One ladder (S6, S4w, S6v,
# S4wv) under the current flags; R1 for the four 4-step arms with those kernels. Pre-registered: the fastest arm that
# passes R1 is the candidate; between equally fast arms, the larger smallest margin.
#   scripts/gpu_submit.sh --time 01:00:00 --after 1383 --name step4 bash bench/step4_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/r1_step4
LOG=results/logs
TAIL="weights=q1a,kernels=best,depth=skip:1"
TAILV="weights=q1v,kernels=best,depth=skip:1"
S6="schedule=euler5,$TAIL"
S6V="schedule=euler5,$TAILV"
S4W="schedule=warp4s070,$TAIL,noise=1.05"
S4W3="schedule=warp4s070,$TAIL,noise=1.03"
S4WV="schedule=warp4s070,$TAILV,noise=1.05"
S4WV3="schedule=warp4s070,$TAILV,noise=1.03"
STEP=results/tuned_step_attn.json
echo "step4 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: step4 not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
VIT=results/tuned_vit2.json
grep -q '"lane2"' "$VIT" 2>/dev/null || VIT=results/tuned_vit.json
eval "$(python -I bench/lane_flags.py --step "$STEP" --vit "$VIT")"
export PI05_SPLITK_ROPE=1
grep -q '"3456,1152,1"' results/tuned_vit3.json 2>/dev/null && export PI05_TUNED_VIT="$ROOT/results/tuned_vit3.json"
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=$PI05_TUNED_VIT PI05_TUNED_STEP=${PI05_TUNED_STEP:-}"
# GPU clocks, power and throttle reasons every 100 ms while the ladder runs (is the card power-limited? job 1383: the
# fp8 SigLIP qkv took 0.18 ms off the vision stage alone, 0.08 ms off the back-to-back graph, 0.03 ms per call)
SMI_FIELDS="timestamp,index,utilization.gpu,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu"
nvidia-smi --query-gpu="$SMI_FIELDS,clocks_event_reasons.active" --format=csv -c 1 > /dev/null 2>&1 \
  && SMI_FIELDS+=",clocks_event_reasons.active" || SMI_FIELDS+=",clocks_throttle_reasons.active"
nvidia-smi --query-gpu="$SMI_FIELDS" --format=csv -lms 100 > "$LOG/smi_step4.csv" 2>&1 &
SMI_PID=$!
run 25m ladder_step4 python bench/ladder.py --rungs "S6:$S6;S4w:$S4W;S6v:$S6V;S4wv:$S4WV" \
  --out results/ladder_step4.json
kill "$SMI_PID" 2>/dev/null
nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "$LOG/smi_step4_q.txt" 2>&1
run 40m r1_step4 python scripts/r1_sample.py --configs "$S4W;$S4W3;$S4WV;$S4WV3" --out-dir results/r1_step4
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_VIT_ATTN PI05_FAST_ATTN
finish step4
