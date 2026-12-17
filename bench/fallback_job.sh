#!/usr/bin/env bash
# The prepared policy beside H2, with the fallback to H2 for sudden changes (pi05_vllm/prepared.py, call_or_full), 2026-12-17.
# Exports a trained bridge run, then bench/prepared_bench.py --lane: H2's actions unchanged, the engine against PyTorch, latency of
# normal calls with the check running and of calls sent to H2.
#   scripts/modal_jobs.sh submit b_fallback bash bench/fallback_job.sh b2 [bench: exported already]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh   # run, finish
N="${1:?a run in results/train, e.g. b3}"
[[ ${2:-} == bench ]] || run 20m export_$N python -m pi05_train.bridge results/train/$N/bridge.pt checkpoints/$N
. bench/kernel_flags.sh
run 40m fallback_$N python bench/prepared_bench.py --lane "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2" \
  --bridge checkpoints/$N/bridge.pt --out results/prepared_fallback_$N.json
finish "b_fallback"
