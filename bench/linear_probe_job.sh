#!/usr/bin/env bash
# How linear is S over one frame (bench/linear_probe.py), 2026-12-17.   scripts/modal_jobs.sh submit <name> bash bench/linear_probe_job.sh <student>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=60
. bench/job_common.sh   # run, finish
N="${1:?a checkpoint}"
run 60m linear_probe_$N python bench/linear_probe.py --student checkpoints/$N --out results/linear_probe_$N.npz ${2:-}
finish "linear_$N"
