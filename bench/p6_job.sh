#!/usr/bin/env bash
# P6 (parz3s10, 3 parallel passes; R1 PASS with cuBLAS passes) on fast kernels, next to S6:
#   row-tiled split-K GEMMs on the packed weights (PI05_SPLITK_ROWS=1) and their RoPE epilogue, tested; the passes'
#   GEMM tiles and attention tiling tuned in the real denoise graph; S6 and P6 measured; R1 for both with these kernels
#   (S6 now uses balanced splits and the cooperative attention combine, which change its summation order).
#   scripts/gpu_submit.sh --time 02:00:00 --name p6 bash bench/p6_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/r1_final
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
P6="schedule=parz3s10,weights=q1a,kernels=best,depth=skip:1"
echo "p6 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: p6 not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
passed() { grep -qE "[0-9]+ passed" "$LOG/$1.log" && ! grep -qE "[0-9]+ (failed|error)" "$LOG/$1.log"; }
run 25m ops_rows python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py -k "splitk_rows"
run 15m ops_rope_rows python -m pytest -q -s -p no:cacheprovider tests/test_ops_gpu.py -k "rope_rows"
eval "$(python -I bench/lane_flags.py --step results/tuned_step_attn.json)"
export PI05_SPLITK_ROPE=1
passed ops_rope_rows || export PI05_SPLITK_ROWS_ROPE=0
if passed ops_rows; then
  export PI05_SPLITK_ROWS=1
  run 60m tune_rows python bench/tune_step.py --specs "P6:$P6" --base results/tuned_step_attn.json \
    --out results/tuned_step_rows.json
  grep -q '"rows"' results/tuned_step_rows.json 2>/dev/null && export PI05_TUNED_STEP="$ROOT/results/tuned_step_rows.json"
fi
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_PREFIX_TRITON=$PI05_PREFIX_TRITON" \
  "PI05_TUNED_STEP=${PI05_TUNED_STEP:-} PI05_SPLITK_ROPE=$PI05_SPLITK_ROPE PI05_SPLITK_ROWS=${PI05_SPLITK_ROWS:-0}" \
  "PI05_SPLITK_ROWS_ROPE=${PI05_SPLITK_ROWS_ROPE:-1}"
run 40m ladder_p6 python bench/ladder.py --rungs "S6:$S6;P6:$P6" --out results/ladder_p6.json
run 40m r1_final python scripts/r1_sample.py --configs "$S6;$P6" --out-dir results/r1_final
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE \
  PI05_SPLITK_ROWS PI05_SPLITK_ROWS_ROPE
finish p6
