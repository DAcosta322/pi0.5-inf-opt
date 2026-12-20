#!/usr/bin/env bash
# Extend clean LIBERO paired non-inferiority on libero_10 from 500 to 1,000 pairs (trials 50..99)
# against the already-computed 1,000-episode Mesa reference (results/r2_libero_mesa/ref).
#
#   scripts/modal_jobs.sh submit j1_libero_clean_ext bash bench/j1_libero_clean_ext.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/j1_libero
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

M="$ROOT/checkpoints/libero_s2"
SPEC="weights=q4a8_f_libero_s2,kernels=triton,depth=skip:2,head=j1_libero_h_w4a8f,head_dtype=bf16"
LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"

export LIBERO_EGL_VENDOR=Mesa

RUN_GPU=rtxw run_shards 4 150m lib_j1_clean_ext env ENGINE=edge MODEL="$M" OUT_ROOT="$ROOT/results/r2_libero_j1_clean" \
  bash bench/libero_job.sh "$SPEC" --workers 10 --suites libero_10 --trials 50 --first-trial 50 --block 5

RUN_GPU=cpu run 15m ni_j1_clean_1000 python3 -I bench/libero/ni_libero.py \
  results/r2_libero_mesa/ref "results/r2_libero_j1_clean/$LABEL" \
  --margin 0.02 --out results/j1_libero/ni_clean_1000.json

finish j1_libero_clean_ext
