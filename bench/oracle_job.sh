#!/usr/bin/env bash
# What a K/V correction could reach at best on the prepared track (bench/bridge_oracle.py), 2026-12-16.
#   scripts/modal_jobs.sh submit q_oracle bash bench/oracle_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=60
. bench/job_common.sh   # run, finish
run 40m bridge_oracle python bench/bridge_oracle.py
finish "q_oracle"
