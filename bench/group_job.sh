#!/usr/bin/env bash
# After job 1382: kernels=group (SigLIP fc1 -> fc2 through group-quantised E4M3, no token_quant; 1382's test compared
# against a reference dividing by 448 as a reciprocal multiply, now fixed) and weights=q1v (q1a plus W8A8 SigLIP qkv,
# RTN, bias kept). The group test; the fp8 qkv tile swept (bench/tune_vit.py, on top of 1382's tuning); one ladder with
# S6, S6v, S6g, S6gv under 1382's flags; R1 for S6v, S6g, S6gv with those kernels (S6's R1 is in job 1382).
# (This is the version job 1383 ran. Job 1382 had already measured the group pair slower, 46.1 against 45.1 us per
# layer, so S6g / S6gv are kept for their R1 record only.)
#   scripts/gpu_submit.sh --time 01:00:00 --after 1382 --name group bash bench/group_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/r1_vit2
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
S6G="schedule=euler5,weights=q1a,kernels=group,depth=skip:1"
S6V="schedule=euler5,weights=q1v,kernels=best,depth=skip:1"
S6GV="schedule=euler5,weights=q1v,kernels=group,depth=skip:1"
STEP=results/tuned_step_attn.json
echo "group job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: group not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
passed() { grep -qE "[0-9]+ passed" "$LOG/$1.log" && ! grep -qE "[0-9]+ (failed|error)" "$LOG/$1.log"; }
run 10m ops_vit_group2 python -m pytest -q -s -p no:cacheprovider tests/test_ops_gpu.py -k "vit_group"
VIT=results/tuned_vit2.json
grep -q '"lane2"' "$VIT" 2>/dev/null || VIT=results/tuned_vit.json
eval "$(python -I bench/lane_flags.py --step "$STEP" --vit "$VIT")"
export PI05_SPLITK_ROPE=1
run 15m tune_qkv8 python bench/tune_vit.py --base "$VIT" --shapes qkv_fp8 --out results/tuned_vit3.json
grep -q '"3456,1152,1"' results/tuned_vit3.json 2>/dev/null && export PI05_TUNED_VIT="$ROOT/results/tuned_vit3.json"
RUNGS="S6:$S6;S6v:$S6V"
CONFIGS="$S6V"
if passed ops_vit_group2; then
  RUNGS+=";S6g:$S6G;S6gv:$S6GV"
  CONFIGS+=";$S6G;$S6GV"
else
  echo "group test failed: no ladder or R1 for S6g / S6gv"
fi
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=$PI05_TUNED_VIT PI05_TUNED_STEP=${PI05_TUNED_STEP:-}; rungs $RUNGS"
run 20m ladder_group python bench/ladder.py --rungs "$RUNGS" --out results/ladder_group.json
run 30m r1_group python scripts/r1_sample.py --configs "$CONFIGS" --out-dir results/r1_vit2
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_VIT_ATTN PI05_FAST_ATTN
finish group
