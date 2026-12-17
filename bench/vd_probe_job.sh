#!/usr/bin/env bash
# Latency of vitdrop=A:B (SigLIP layers A..B-1 do not run; 2026-12-16) on the original weights, with pooled tokens
# and one expert pass (a5_pk1's layout): none, 15:21 (the least harmful stretch untrained) and 12:24.
#   scripts/modal_jobs.sh submit vd_probe bash bench/vd_probe_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "vd_probe job on $(hostname) at $(date -Is)"
TAIL_LINES=20
. bench/job_common.sh
. bench/kernel_flags.sh
B="tokens=pool2,weights=q1v,kernels=best,depth=skip:1,schedule=euler1"
run 40m ladder_vd python bench/ladder.py --baseline-iters 0 --out results/ladder_vd_probe.json \
  --rungs "PK1:$B;PK1V6:$B,vitdrop=15:21;PK1V12:$B,vitdrop=12:24"
finish vd_probe
