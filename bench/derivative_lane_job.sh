#!/usr/bin/env bash
# The derivative policy in the engine (bench/derivative_lane_bench.py), RTX, 2026-12-17.
#   scripts/modal_jobs.sh submit dl_<run> bash bench/derivative_lane_job.sh <run> [options of the bench, e.g. --cut 14 for f3]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
N="${1:?run}"
shift
run 40m derivative_lane_$N python bench/derivative_lane_bench.py --small checkpoints/$N --out results/derivative_bench_$N.json "$@"
finish "dl_$N"
