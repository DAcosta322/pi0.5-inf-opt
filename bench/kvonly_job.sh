#!/usr/bin/env bash
# Latency of depth=kv:A.B.C (Gemma layers that only project K/V, 2026-12-16) on the original weights, pooled tokens, one
# pass, FP8 prefix qkv (q1p): how much each reduced layer saves, alone and with SigLIP layers dropped. Speed only: these
# layouts need training. First a check that kv:16 is skip:1, bit for bit.
#   scripts/modal_jobs.sh submit kvonly bash bench/kvonly_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=30
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
B="tokens=pool2,weights=q1p,kernels=best,schedule=euler1"
[[ -f results/quant/q1p.json ]] || run 20m derive_q1p env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py \
  --base q1v --add prefix_qkv:fp8_channel --act prefix_qkv:fp8_token --name q1p
run 20m compare_kvonly python bench/lane_compare.py --frames 8 --seeds 2 --out results/compare_kvonly.json \
  --specs "$B,depth=skip:1;$B,depth=kv:16;$B,depth=kv:15.16;$B,depth=skip:2"
K4=kv:3.9.11.16 K8=kv:2.3.7.8.9.11.12.16 K10=kv:2.3.4.7.8.9.11.12.13.16
run 40m ladder_kvonly python bench/ladder.py --baseline-iters 0 --iters 500 --out results/ladder_kvonly.json --rungs \
  "F17:$B,depth=skip:1;F14:$B,depth=$K4;F10:$B,depth=$K8;F8:$B,depth=$K10;F10V6:$B,depth=$K8,vitdrop=15:21;F8V12:$B,depth=$K10,vitdrop=12:24"
finish "kvonly"
