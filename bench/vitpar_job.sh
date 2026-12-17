#!/usr/bin/env bash
# Side-by-side SigLIP layers (lever vitpar=A:K, 2026-12-16) on the original weights: kernel tests, tile sweep, the lane
# against vLLM's modules, and latency with pooled tokens and one expert pass (a5_pk1's layout) and with all tokens
# (a1_k1's). Go for training with pairs if a pair takes 125 us or less (two layers one by one: about 176 us).
#   scripts/modal_jobs.sh submit vitpar bash bench/vitpar_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "vitpar job on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh
. bench/kernel_flags.sh
run 30m tests_vitpar python -m pytest tests/test_ops_gpu.py -q -k "vit_gemm or vit_par or vit_layer_norm"
run 60m check_vitpar python bench/vitpar_check.py
[[ -f results/tuned_vit4.json ]] && export PI05_TUNED_VIT="$ROOT/results/tuned_vit4.json"
B="weights=q1v,kernels=best,depth=skip:1,schedule=euler1"
run 60m ladder_vitpar python bench/ladder.py --baseline-iters 0 --out results/ladder_vitpar.json \
  --rungs "PK1:tokens=pool2,$B;PK1P2:tokens=pool2,$B,vitpar=3:2;PK1P3:tokens=pool2,$B,vitpar=3:3;K1P2:$B,vitpar=3:2"
finish vitpar
