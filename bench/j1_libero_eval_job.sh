#!/usr/bin/env bash
# Phase 4c (LIBERO closed-loop certification): paired non-inferiority of standalone zero-vLLM EdgeEngine
# (checkpoints/libero_s2, weights=q4a8_f_libero_s2, depth=skip:2, head=j1_libero_h_w4a8f, head_dtype=bf16)
# against the lossless pi05_libero reference (Mesa renderer, same request seeds and initial states):
#   1. Clean: 500 pairs on libero_10 (trials 0..49), paired against results/r2_libero_mesa/ref (same Mesa image).
#   2. Perturbed: 480 pairs on libero_10 (trials 0..7 x 6 pi05_vllm/perturb.py kinds), both ref and cand fresh.
# Sharded 4-way across rtxw containers (~$35 total).
#
#   scripts/modal_jobs.sh submit j1_libero_eval bash bench/j1_libero_eval_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/j1_libero
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

M="$ROOT/checkpoints/libero_s2"
ORIG="$ROOT/checkpoints/pi05_libero_vllm"
SPEC="weights=q4a8_f_libero_s2,kernels=triton,depth=skip:2,head=j1_libero_h_w4a8f,head_dtype=bf16"
LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
KINDS="brightness,contrast,blur,noise,crop,jpeg"

export LIBERO_EGL_VENDOR=Mesa

# 1. Clean 500 episodes on libero_10 (trials 0..49), sharded 4-way across rtxw (40 workers total).
RUN_GPU=rtxw run_shards 4 150m lib_j1_clean env ENGINE=edge MODEL="$M" OUT_ROOT="$ROOT/results/r2_libero_j1_clean" \
  bash bench/libero_job.sh "$SPEC" --workers 10 --suites libero_10 --trials 50 --block 5

RUN_GPU=cpu run 15m ni_j1_clean python3 -I bench/libero/ni_libero.py \
  results/r2_libero_mesa/ref "results/r2_libero_j1_clean/$LABEL" \
  --margin 0.02 --out results/j1_libero/ni_clean_500.json

# 2. Perturbed 480 pairs on libero_10 (trials 0..7 x 6 kinds): lossless ref + EdgeEngine 4-bit cand.
RUN_GPU=rtxw run_shards 4 180m lib_j1_pert_ref env ENGINE=fast MODEL="$ORIG" OUT_ROOT="$ROOT/results/r2_libero_j1_pert" \
  bash bench/libero_job.sh ref --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"

RUN_GPU=rtxw run_shards 4 180m lib_j1_pert_cand env ENGINE=edge MODEL="$M" OUT_ROOT="$ROOT/results/r2_libero_j1_pert" \
  bash bench/libero_job.sh "$SPEC" --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"

RUN_GPU=cpu run 15m ni_j1_pert python3 -I bench/libero/ni_libero.py \
  results/r2_libero_j1_pert/ref "results/r2_libero_j1_pert/$LABEL" \
  --margin 0.02 --out results/j1_libero/ni_perturbed_480.json

finish j1_libero_eval
