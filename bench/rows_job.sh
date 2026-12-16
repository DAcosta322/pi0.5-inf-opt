#!/usr/bin/env bash
# Toward 10 ms with frozen weights: (1) the expert attention variants (1-3 preloaded key blocks, balanced splits,
# cooperative combine) tested and tuned; (2) the split-K GEMM in row tiles for parallel-in-time passes, tested, then
# P6 (parz3s10) with PI05_SPLITK_ROWS=0/1 next to S6, all with the fused RoPE epilogue (PI05_SPLITK_ROPE=1).
# Tuning steps run only if their kernels' bit-exactness tests passed.
#   scripts/gpu_submit.sh --time 02:00:00 --after <job> --name rows bash bench/rows_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
P6="schedule=parz3s10,weights=q1a,kernels=best,depth=skip:1"
echo "rows job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: rows not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
passed() { grep -qE "[0-9]+ passed" "$LOG/$1.log" && ! grep -qE "[0-9]+ (failed|error)" "$LOG/$1.log"; }
run 25m ops_attn_variants python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py -k "attention_variants or attention_preload"
run 30m ops_rows python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py -k "splitk_rows or rope_rows or splitk_rope"
eval "$(python -I bench/lane_flags.py)"
export PI05_SPLITK_ROPE=1
if passed ops_attn_variants; then
  run 40m tune_attn python bench/tune_step.py --specs "S6:$S6" --base results/tuned_step.json --attn-variants 8 \
    --out results/tuned_step_attn.json
  [[ -s results/tuned_step_attn.json ]] && eval "$(python -I bench/lane_flags.py --step results/tuned_step_attn.json)"
fi
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_PREFIX_TRITON=$PI05_PREFIX_TRITON" \
  "PI05_TUNED_STEP=${PI05_TUNED_STEP:-} PI05_SPLITK_ROPE=$PI05_SPLITK_ROPE"
export PI05_SPLITK_ROWS=0
run 40m ladder_rows0 python bench/ladder.py --rungs "S6:$S6;P6:$P6" --out results/ladder_rows0.json
if passed ops_rows; then
  export PI05_SPLITK_ROWS=1
  run 30m ladder_rows1 python bench/ladder.py --rungs "P6:$P6" --out results/ladder_rows1.json
fi
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE PI05_SPLITK_ROWS
finish rows
