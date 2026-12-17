#!/usr/bin/env bash
# What limits the prepared track's K/V correction (bench/bridge_fit.py), 2026-12-16: natural changes between neighbouring frames, and
# half of the newest frames changed artificially. Two B200 containers at once, about 50 minutes each.
#   scripts/modal_jobs.sh submit b_fit bash bench/fit_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=44
. bench/job_common.sh   # run_bg, wait_bg, finish
export RUN_GPU=b200
M=${1:-35}
run_bg 75m bridge_fit python bench/bridge_fit.py --minutes "$M" --out results/bridge_fit.json
run_bg 75m bridge_fit_aug python bench/bridge_fit.py --minutes "$M" --aug 0.5 --out results/bridge_fit_aug.json
wait_bg
finish "b_fit"
