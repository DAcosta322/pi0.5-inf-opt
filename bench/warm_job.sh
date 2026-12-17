#!/usr/bin/env bash
# Prepared track: correct the earlier frame's finished actions instead of sampling from noise (bench/warm_probe.py), 2026-12-17.
# diff: a small model's difference between the two frames as the correction (bench/diff_probe.py).
#   scripts/modal_jobs.sh submit b_warm bash bench/warm_job.sh [diff]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=80
. bench/job_common.sh   # run, finish
if [[ ${1:-} == diff ]]; then
  run 50m diff_probe python bench/diff_probe.py
else
  run 40m warm_probe python bench/warm_probe.py
fi
finish "b_warm"
