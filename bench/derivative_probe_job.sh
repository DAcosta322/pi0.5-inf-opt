#!/usr/bin/env bash
# How well the original model's own derivative at the earlier frame predicts its actions on the newest (bench/linear_full_probe.py),
# 2026-12-17.   scripts/modal_jobs.sh submit linear_full bash bench/derivative_probe_job.sh [options]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=60
. bench/job_common.sh   # run, finish
run 90m linear_full_probe python bench/linear_full_probe.py --out results/linear_full_probe.npz "$@"
finish "linear_full"
