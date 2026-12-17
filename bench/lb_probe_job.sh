#!/usr/bin/env bash
# Latency of the token layouts for one-pass adapters, on the original weights (2026-12-16; latency does not depend on
# weight values): K1 (all 512 image tokens), letterbox (320 content patches through SigLIP and the prefix) and pool2
# (128 pooled tokens), each with one expert pass, q1v and kernels=best; and letterbox under C4's schedule.
#   scripts/modal_jobs.sh submit lb_probe bash bench/lb_probe_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "lb_probe job on $(hostname) at $(date -Is)"
TAIL_LINES=20
. bench/job_common.sh
. bench/kernel_flags.sh
B="weights=q1v,kernels=best,depth=skip:1"
run 40m ladder_lb python bench/ladder.py --baseline-iters 0 --out results/ladder_lb_probe.json \
  --rungs "K1:schedule=euler1,$B;LBK1:schedule=euler1,patches=letterbox,$B;PK1:schedule=euler1,tokens=pool2,$B;LBC4:schedule=warp4s070,patches=letterbox,$B,noise=1.03"
finish lb_probe
