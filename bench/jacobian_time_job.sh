#!/usr/bin/env bash
# Time of the derivative between calls (bench/jacobian_time.py), 2026-12-17.   scripts/modal_jobs.sh submit jac_time bash bench/jacobian_time_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, finish
S="${1:-jacobian_time}"; shift || true  # jacobian_time or jacobian_rank
run 60m "$S" python "bench/$S.py" "$@"
finish "jac_time"
