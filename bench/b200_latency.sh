#!/usr/bin/env bash
# Latency on a B200, for reference only (2026-12-16; the target GPU is the RTX PRO 6000): H2, K1, PK1 and s1 with one
# pass, back to back and at 15 Hz. The kernels compile for the B200, but every tile table here was tuned on the RTX PRO
# 6000, so these times are upper bounds for that card.
#   scripts/modal_jobs.sh sh b200 'bash bench/b200_latency.sh' 40m results/logs/b200_latency.log
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
. bench/kernel_flags.sh
nvidia-smi --query-gpu=name,driver_version --format=csv
B="weights=q1v,kernels=best,depth=skip:1"
python bench/ladder.py --baseline-iters 0 --iters 500 --pace-hz 15 --pace-iters 150 --out results/ladder_b200.json --rungs \
  "H2:$B,head=t1c_k2;K1:$B,schedule=euler1;PK1:$B,schedule=euler1,tokens=pool2"
python bench/ladder.py --model checkpoints/s1 --baseline-iters 0 --iters 500 --pace-hz 15 --pace-iters 150 \
  --out results/ladder_b200_s1.json --rungs "S1K1:weights=q1v_s1,kernels=best,tokens=pool2,schedule=euler1"
