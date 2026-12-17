#!/usr/bin/env bash
# The prefix's GEMMs at its real 176 rows (2026-12-16). (1) Plain FP8 on the small-tile, split-K Triton kernel
# (ops/w4a8.fp8_gemm) against CUTLASS and cuBLAS. (2) The real lane with 4-bit weights and activations (q2ra: gate_up and
# SigLIP fc1; q3ra: every MLP), which fail R1 without training: is the speed worth training with them in the loop?
#   scripts/modal_jobs.sh submit nv4 bash bench/nv4_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
run 20m tests_w4a8b python -m pytest tests/test_ops_gpu.py -q -k lin4
run 40m bench_fp8small python bench/w4a8_bench.py --weights fp8 --rows 176 --out results/fp8small_bench.json
L="tokens=pool2,depth=skip:1,schedule=euler1"
run 60m ladder_nv4 python bench/ladder.py --baseline-iters 0 --iters 500 --out results/ladder_nv4.json \
  --rungs "FP8:weights=q1v,kernels=best,$L;Q2V:weights=q2ra,kernels=vllm,$L;Q3V:weights=q3ra,kernels=vllm,$L;Q3Q:weights=q3ra,kernels=quack,$L"
run 60m ladder_nv4s env PI05_NVFP4_SPLITK=4:PARALLEL python bench/ladder.py --baseline-iters 0 --iters 500 \
  --out results/ladder_nv4s.json --rungs "Q3QS:weights=q3ra,kernels=quack,$L"
finish "nv4"
