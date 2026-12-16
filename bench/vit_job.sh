#!/usr/bin/env bash
# Vision and prefix GEMMs toward 10 ms: GPU tests of ops/vit_kernels, the tile sweep (SigLIP and prefix shapes) and the
# lane check (bench/tune_vit.py); then, with each kernel path the measurements support (bench/lane_flags.py: the tuned
# denoise kernels of job 1353, the Triton SigLIP, the Triton prefix GEMMs), the ladder, fast-lane parity against the
# vLLM path and JAX (bench/latency_fast.py), an Nsight profile, and gate R1 for S6 (own output directory).
#   scripts/gpu_submit.sh --time 05:00:00 --name vit bash bench/vit_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/nsys results/r1_vit
LOG=results/logs
S5="schedule=euler5,weights=q1a,kernels=best"
S6="schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
RUNGS="L1:lossless;S5:$S5;S6:$S6"
echo "vit job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: vit not run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 20m ops_gpu_tests_vit python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py -k "vit or splitk or preload"
run 60m tune_vit python bench/tune_vit.py --check-lane --out results/tuned_vit.json
eval "$(python -I bench/lane_flags.py)"
echo "flags: PI05_SPLITK=$PI05_SPLITK PI05_VIT_TRITON=$PI05_VIT_TRITON PI05_PREFIX_TRITON=$PI05_PREFIX_TRITON" \
  "PI05_PREFIX_TRITON_FP8=$PI05_PREFIX_TRITON_FP8 PI05_TUNED_STEP=${PI05_TUNED_STEP:-}"
run 40m ladder_vit python bench/ladder.py --rungs "$RUNGS" --out results/ladder_vit.json
run 30m parity_fast_vit python bench/latency_fast.py --quick --out results/phase1_fast_vit.json
run 25m nsys_vit nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o results/nsys/lanes_vit --force-overwrite true python bench/nsys_stages.py --specs "L1:lossless;S6:$S6" \
  --out results/nsys_stages_vit.json
run 15m nsys_vit_summary python bench/nsys_summary.py results/nsys/lanes_vit.nsys-rep --top 30
run 30m r1_vit python scripts/r1_sample.py --configs "$S6" --out-dir results/r1_vit
unset PI05_VIT_TRITON PI05_PREFIX_TRITON PI05_PREFIX_TRITON_FP8 PI05_TUNED_VIT PI05_SPLITK PI05_TUNED_STEP
finish vit
