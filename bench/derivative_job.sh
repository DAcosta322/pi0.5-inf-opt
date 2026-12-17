#!/usr/bin/env bash
# The derivative policy's samples on R1's frames (scripts/r1_sample_derivative.py), PyTorch fp32, on <n> RTX machines at once, 2026-12-17;
# bench/derivative_score.py scores them on the CPU.
#   scripts/modal_jobs.sh submit <name> bash bench/derivative_job.sh <out name> <shards> <options of r1_sample_derivative.py ...>
#   e.g. deriv_lags 2 --lags 1,4,7 --clean 192 --per-kind 0
#   a small model's derivative: env SCRIPT=r1_sample_small_derivative bash bench/derivative_job.sh r1_dev_<run> 2 --student checkpoints/<run>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=6
. bench/job_common.sh   # run_shards, finish
N="${1:?out name}" S="${2:?shards}"
shift 2
run_shards "$S" 120m "$N" python "scripts/${SCRIPT:-r1_sample_derivative}.py" --out "results/$N" "$@"
finish "$N"
