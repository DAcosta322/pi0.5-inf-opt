#!/usr/bin/env bash
# Prefix MLP weights prefetched into L2 by a side stream and cuBLAS for gate_up, 2026-12-16:
# the parity tests that touch the prefix kernels, then bench/prefix_prefetch.py. Latency only.
#   scripts/modal_jobs.sh submit prefix_prefetch bash bench/prefix_prefetch_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=60
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
run 40m prefix_prefetch python bench/prefix_prefetch.py --out results/prefix_prefetch.json
finish "prefetch"
