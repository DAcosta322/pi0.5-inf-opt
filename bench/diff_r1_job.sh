#!/usr/bin/env bash
# R1 of the difference policy: the original model's finished actions on the earlier frame, moved by what a cheaper model says changed
# (scripts/r1_sample_diff.py), 2026-12-17.
#   scripts/modal_jobs.sh submit b_diff_r1 bash bench/diff_r1_job.sh <name> <student checkpoint> <tokens> <time> [<set>]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=24
. bench/job_common.sh   # run, finish
N="$1" S="${5:-dev}"
OUT=results/r1_${S}_diff_$N
run 60m diff_r1_${S}_$N python scripts/r1_sample_diff.py --student "$2" --tokens "$3" --time "$4" --data data/droid101_$S.npz --out-dir $OUT
run 30m score_diff_${S}_$N env R1_REF_DIR=results/r1_$S bash bench/score_r1_dir.sh $OUT
finish "b_diff_r1"
