#!/usr/bin/env bash
# Toward 10 ms on S6: SigLIP attention on ops/vit_kernels (PI05_VIT_ATTN), the Triton prefix attention backend tuned
# (PI05_FAST_ATTN=triton), and kernels=group (SigLIP fc1 stores group-quantised E4M3, fc2 reads the group scales: no
# token_quant; a numerics change, so R1). GPU tests per lever; tuning and lane checks (bench/tune_vit.py); flags from
# the checks (bench/lane_flags.py); an A/B ladder (S6 with the old flags, then S6 and S6g with the new ones); R1 for
# S6 and S6g with the final kernels.
#   scripts/gpu_submit.sh --time 02:00:00 --name vit2 bash bench/vit2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/r1_vit2
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
S6G="schedule=euler5,weights=q1a,kernels=group,depth=skip:1"
STEP=results/tuned_step_attn.json
echo "vit2 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: vit2 not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
passed() { grep -qE "[0-9]+ passed" "$LOG/$1.log" && ! grep -qE "[0-9]+ (failed|error)" "$LOG/$1.log"; }
PYTEST=(python -m pytest -q -s -p no:cacheprovider tests/test_ops_gpu.py)
run 10m ops_vit_attn "${PYTEST[@]}" -k "vit_attention"
run 10m ops_vit_group "${PYTEST[@]}" -k "vit_group"
run 15m ops_prefix_attn "${PYTEST[@]}" -k "prefix_attention_triton"
eval "$(python -I bench/lane_flags.py --step "$STEP")"
export PI05_SPLITK_ROPE=1
run 20m ladder_vit2_off python bench/ladder.py --rungs "S6:$S6" --out results/ladder_vit2_off.json
run 75m tune_vit2 python bench/tune_vit.py --base results/tuned_vit.json --shapes "" --extra attn,group,prefix_attn \
  --check-lane2 --out results/tuned_vit2.json
if grep -q '"lane2"' results/tuned_vit2.json 2>/dev/null; then
  eval "$(python -I bench/lane_flags.py --step "$STEP" --vit results/tuned_vit2.json)"
  export PI05_SPLITK_ROPE=1
  passed ops_vit_attn || export PI05_VIT_ATTN=0
  passed ops_prefix_attn || export PI05_FAST_ATTN=fa2
fi
RUNGS="S6:$S6"
CONFIGS="$S6"
if passed ops_vit_group && grep -q '"group"' results/tuned_vit2.json 2>/dev/null; then
  RUNGS+=";S6g:$S6G"
  CONFIGS+=";$S6G"
fi
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=$PI05_TUNED_VIT PI05_TUNED_STEP=${PI05_TUNED_STEP:-}" \
  "PI05_SPLITK_ROPE=$PI05_SPLITK_ROPE; rungs $RUNGS"
run 30m ladder_vit2 python bench/ladder.py --rungs "$RUNGS" --out results/ladder_vit2.json
run 40m r1_vit2 python scripts/r1_sample.py --configs "$CONFIGS" --out-dir results/r1_vit2
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_VIT_ATTN PI05_FAST_ATTN
finish vit2
