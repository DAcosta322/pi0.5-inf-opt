#!/usr/bin/env bash
# Letterbox on the Triton SigLIP path (2026-12-16, pi05_vllm/fastpath.py _vit_triton(content_rows=True)): image tokens
# against vLLM's SigLIP modules (bench/vit_letterbox_check.py), then the one-pass layouts again in one ladder: all
# tokens, letterbox (now on the Triton path), pool2, and letterbox with pool2 (80 content tokens).
#   scripts/modal_jobs.sh submit lb2 bash bench/lb2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "lb2 job on $(hostname) at $(date -Is)"
TAIL_LINES=20
. bench/job_common.sh
. bench/kernel_flags.sh
run 30m vit_lb_check python bench/vit_letterbox_check.py
B="weights=q1v,kernels=best,depth=skip:1,schedule=euler1"
run 40m ladder_lb2 python bench/ladder.py --baseline-iters 0 --out results/ladder_lb2.json \
  --rungs "K1:$B;LBK1:patches=letterbox,$B;PK1:tokens=pool2,$B;LBPK1:patches=letterbox,tokens=pool2,$B"
finish lb2
