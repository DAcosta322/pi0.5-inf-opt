#!/usr/bin/env bash
# Phase 3 follow-up: the parallel-in-time sampler on the GPU, and the R1 arms that Phase 3 and 4 were missing (every
# quantisation arm there also dropped the letterbox padding, which fails R1 by itself).
#   scripts/gpu_submit.sh --time 02:40:00 --name phase3c bash bench/phase3c_job.sh
# Steps: unit tests of the multi-timestep kernels; bench/parallel_denoise.py (exactness against single timesteps, cost
# per pass, tile sweep, whole chunks); bench/gemm_split_k.py (wide-K GEMMs, expert GEMMs at up to 160 rows); R1 samples.
# R1 verdicts run afterwards on the CPU: .venv/bin/python -I scripts/dist_gate.py table --out results/r1/table.json
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase3c job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python bench/lane_guard.py || { echo "guard failed: nothing run"; exit 3; }
TAIL_LINES=40
. bench/job_common.sh   # run, finish
run 15m ops_gpu_tests    python -m pytest -q -p no:cacheprovider tests/test_ops_gpu.py
run 35m parallel_denoise python bench/parallel_denoise.py --out results/parallel_denoise.json
run 15m gemm_split_k     python bench/gemm_split_k.py --out results/gemm_split_k.json
# One engine per call: the sampler arms first (they decide the most), then 8-bit (q1 is the missing must-pass anchor).
run 25m r1_parallel      python scripts/r1_sample.py --configs "schedule=parz2;schedule=parz3;schedule=par3"
run 60m r1_fulltokens    python scripts/r1_sample.py --configs \
  "weights=q1;weights=q1a;schedule=parz2,weights=q1a;schedule=parz3,weights=q1a;schedule=parz2,weights=q1a,depth=skip:1"
finish phase3c
