#!/usr/bin/env bash
# R1 of the prepared policy as the engine serves it, with the fallback to H2 (scripts/r1_sample_prepared.py), 2026-12-17.
#   scripts/modal_jobs.sh submit b_engine_r1 bash bench/engine_r1_job.sh <run> <set> [limits] [noise]   e.g. b3 dev 0.08 0.98
# <run>: exported by bench/fallback_job.sh (checkpoints/<run>/bridge.pt); <set>: dev, test2, test3 (reference results/r1_<set>).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
N="${1:?run}" S="${2:?frame set}"
OUT=results/r1_${S}_${N}_engine
run 60m engine_r1_${S}_$N python scripts/r1_sample_prepared.py --bridge checkpoints/$N/bridge.pt --data data/droid101_$S.npz \
  --limits "${3:-0.08}" --noise ${4:-1.0} --out-dir $OUT
run 30m score_engine_${S}_$N env R1_REF_DIR=results/r1_$S bash bench/score_r1_dir.sh $OUT
finish "b_engine_r1"
