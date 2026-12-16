#!/usr/bin/env bash
# How much the expert's side-stream L2 prefetch matters with today's split-K kernels, and whether its CTA count (64,
# tuned on the older kernels: bench/microbench_step.py side48-side128) is still right: C4 latency with
# PI05_L2_PREFETCH_CTAS = 0 (no prefetch), 32, 48, 64, 96, 128, each in its own process (the count is read at load).
# The lane's outputs do not depend on it (prefetch only warms L2).
#   scripts/gpu_submit.sh --time 00:45:00 --name prefetch bash bench/prefetch_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/prefetch
LOG=results/logs
C4="schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,noise=1.03"
STEP=results/tuned_step_attn.json
echo "prefetch job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: prefetch not run"; exit 3; }
TAIL_LINES=20
. bench/job_common.sh   # run, finish
eval "$(python -I bench/lane_flags.py --step "$STEP" --vit results/tuned_vit2.json)"
export PI05_SPLITK_ROPE=1
grep -q '"3456,1152,1"' results/tuned_vit3.json 2>/dev/null && export PI05_TUNED_VIT="$ROOT/results/tuned_vit3.json"
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=$PI05_TUNED_VIT PI05_TUNED_STEP=${PI05_TUNED_STEP:-}"
for n in 64 0 32 48 96 128; do
  PI05_L2_PREFETCH_CTAS=$n run 8m "ladder_pf$n" python bench/ladder.py --rungs "C4:$C4" --baseline-iters 0 \
    --out "results/prefetch/ladder_pf$n.json"
done
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_VIT_ATTN PI05_FAST_ATTN
finish prefetch
