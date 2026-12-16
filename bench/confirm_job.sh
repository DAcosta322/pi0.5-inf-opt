#!/usr/bin/env bash
# The first gate-passing configuration under 10 ms, C4 = schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,
# noise=1.03 (R1 PASS, job 1384), confirmed: an alternating ladder S6 / C4 / S6 / C4 (each rung its own lane and 1000
# calls) with the current flags; Nsight Systems kernel profiles of S6, S6v and C4 (where the time goes next, and why the
# fp8 SigLIP qkv saved 0.18 ms of vision alone but less end to end); the full GPU op test suite.
#   scripts/gpu_submit.sh --time 01:00:00 --name confirm bash bench/confirm_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/nsys
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
S6V="schedule=euler5,weights=q1v,kernels=best,depth=skip:1"
C4="schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,noise=1.03"
STEP=results/tuned_step_attn.json
echo "confirm job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: confirm not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
VIT=results/tuned_vit2.json
grep -q '"lane2"' "$VIT" 2>/dev/null || VIT=results/tuned_vit.json
eval "$(python -I bench/lane_flags.py --step "$STEP" --vit "$VIT")"
export PI05_SPLITK_ROPE=1
grep -q '"3456,1152,1"' results/tuned_vit3.json 2>/dev/null && export PI05_TUNED_VIT="$ROOT/results/tuned_vit3.json"
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=$PI05_TUNED_VIT PI05_TUNED_STEP=${PI05_TUNED_STEP:-}"
run 25m ladder_confirm python bench/ladder.py --rungs "S6a:$S6;C4a:$C4;S6b:$S6;C4b:$C4" --out results/ladder_confirm.json
run 25m nsys_c4 nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o results/nsys/lanes_c4 --force-overwrite true python bench/nsys_stages.py --specs "S6:$S6;S6v:$S6V;C4:$C4" \
  --out results/nsys_stages_c4.json
run 15m nsys_c4_summary python bench/nsys_summary.py results/nsys/lanes_c4.nsys-rep --top 40
run 20m ops_gpu_all python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_VIT_ATTN PI05_FAST_ATTN
finish confirm
