#!/usr/bin/env bash
# Levers toward 10 ms with frozen weights, after job 1354 (Triton SigLIP: S6 10.73 ms):
#   q1b       q1a plus E4M3 expert attention projections (scripts/derive_artifact.py); split-K tiles of its new GEMM
#             shapes tuned on top of results/tuned_step.json; ladder and gate R1 with real kernels;
#   RoPE      PI05_SPLITK_ROPE=1: the split-K qkv GEMM also applies RoPE and writes the K/V stash (one kernel fewer per
#             expert layer, bit-identical): GPU tests, an A/B ladder and JAX parity;
#   parz3s10  the 3-pass parallel schedule with the shift-penalised fit (CPU screen: shift 0.016, spread 0.99), on top of
#             q1a and depth skip 1: gate R1 (its 150-row passes still run cuBLAS; faster kernels come next).
# Every rung runs the kernel paths bench/lane_flags.py switches on (split-K, Triton SigLIP; prefix Triton GEMMs off: the
# lane was slower with them in job 1354).
#   scripts/gpu_submit.sh --time 03:00:00 --name q1b bash bench/q1b_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/r1_q1b
LOG=results/logs
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
S6B="schedule=euler5,weights=q1b,kernels=best,depth=skip:1"
P6="schedule=parz3s10,weights=q1a,kernels=best,depth=skip:1"
echo "q1b job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: q1b not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 25m ops_gpu_tests_splitk python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py -k "splitk"
run 60m tune_step_q1b python bench/tune_step.py --base results/tuned_step.json --specs "S6b:$S6B" \
  --out results/tuned_step_q1b.json
eval "$(python -I bench/lane_flags.py --step results/tuned_step_q1b.json)"
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_PREFIX_TRITON=$PI05_PREFIX_TRITON" \
  "PI05_PREFIX_TRITON_FP8=$PI05_PREFIX_TRITON_FP8 PI05_TUNED_STEP=${PI05_TUNED_STEP:-}"
export PI05_SPLITK_ROPE=0
run 40m ladder_q1b python bench/ladder.py --rungs "S6:$S6;S6b:$S6B;P6:$P6" --out results/ladder_q1b.json
export PI05_SPLITK_ROPE=1
run 30m ladder_rope python bench/ladder.py --rungs "S6:$S6;S6b:$S6B" --out results/ladder_rope.json
run 20m parity_rope python scripts/parity.py --out results/parity_rope.json
export PI05_SPLITK_ROPE=0
run 45m r1_q1b python scripts/r1_sample.py --configs "$S6B;$P6" --out-dir results/r1_q1b
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP PI05_SPLITK_ROPE
finish q1b
