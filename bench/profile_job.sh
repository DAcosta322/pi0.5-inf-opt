#!/usr/bin/env bash
# Kernel-level profile of the lanes under Nsight Systems (bench/nsys_stages.py, summarised by bench/nsys_summary.py),
# gate R1 for the best gate-passing configuration with its real 8-bit kernels (the earlier arms used kernels=fake), and
# the GPU op tests.
#   scripts/gpu_submit.sh --time 01:30:00 --name profile bash bench/profile_job.sh ["L1:lossless;S6:..."]
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/nsys
LOG=results/logs
SPECS="${1:-L1:lossless;S6:schedule=euler5,weights=q1a,kernels=best,depth=skip:1}"
echo "profile job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: profile not run"; exit 3; }
TAIL_LINES=60
. bench/job_common.sh   # run, finish
run 25m nsys_lanes nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o results/nsys/lanes --force-overwrite true python bench/nsys_stages.py --specs "$SPECS"
run 15m nsys_summary python bench/nsys_summary.py results/nsys/lanes.nsys-rep --top 30
run 15m ops_gpu_tests python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py
run 25m r1_real_kernels python scripts/r1_sample.py --configs "schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
finish profile
