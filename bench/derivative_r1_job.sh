#!/usr/bin/env bash
# R1 samples from the derivative policy's engine lane (scripts/r1_sample_derivative_lane.py), three RTX machines at once, 2026-12-17.
#   scripts/modal_jobs.sh submit dr1_<run> bash bench/derivative_r1_job.sh <run> <out name> [options of the sampler, e.g. --every 4 --arms bridge]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=5
. bench/job_common.sh   # run, run_shards, finish
. bench/kernel_flags.sh
N="${1:?run}" OUT="${2:?name of the output}"
shift 2
RUN_GPU=rtx run_shards 3 170m "$OUT" python scripts/r1_sample_derivative_lane.py --student checkpoints/$N --out results/$OUT "$@"
finish "dr1_$N"
