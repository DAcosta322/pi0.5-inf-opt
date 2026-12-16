#!/usr/bin/env bash
# Denoise kernels toward 10 ms: GPU tests of the split-K GEMM and the attention PRELOAD mode, their in-graph tuning
# (bench/tune_step.py -> results/tuned_step.json), then the ladder with and without them in the same job, parity against
# JAX with them (bf16 tolerance: only fp32 summation order changes), gate R1 for S6 with them (own output directory), and
# an Nsight Systems profile of the tuned lanes.
#   scripts/gpu_submit.sh --time 05:00:00 --name tune bash bench/tune_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/nsys results/r1_splitk
LOG=results/logs
S5="schedule=euler5,weights=q1a,kernels=best"
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
RUNGS="L1:lossless;S5:$S5;S6:$S6"
TUNED=results/tuned_step.json
echo "tune job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: tune not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 20m ops_gpu_tests python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py
run 90m tune_step python bench/tune_step.py --specs "S6:$S6;L1:lossless" --out "$TUNED"
run 40m ladder_base python bench/ladder.py --rungs "$RUNGS" --out results/ladder_base.json
export PI05_SPLITK=1 PI05_TUNED_STEP="$TUNED"
run 40m ladder_tuned python bench/ladder.py --rungs "$RUNGS" --out results/ladder_tuned.json
run 20m parity_tuned python scripts/parity.py --out results/parity_tuned.json
run 25m nsys_tuned nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o results/nsys/lanes_tuned --force-overwrite true python bench/nsys_stages.py --specs "L1:lossless;S6:$S6" \
  --out results/nsys_stages_tuned.json
run 15m nsys_tuned_summary python bench/nsys_summary.py results/nsys/lanes_tuned.nsys-rep --top 30
run 30m r1_tuned python scripts/r1_sample.py --configs "$S6" --out-dir results/r1_splitk
unset PI05_SPLITK PI05_TUNED_STEP
finish tune
