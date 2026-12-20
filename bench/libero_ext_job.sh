#!/usr/bin/env bash
# The LIBERO extension of the plan of 2026-12-19. Rule written at 08:57 (results/REPORT.md): if budget remains after the held-out sets,
# trials 50-99 of libero_10 (LIBERO's 50 initial states again, as trial % 50; new request seeds) are added to both arms whatever the
# first 500 pairs showed, and the 1,000 pairs are the result. Phase 4's arms and size limit (0.2921, results/libero_deriv_size_limit.json),
# Mesa rendering on Modal (rtxw), as bench/libero_deriv_job.sh ran them.
#   scripts/modal_jobs.sh submit libext bash bench/libero_ext_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
export OUT_ROOT=results/r2_libero_mesa LIBERO_EGL_VENDOR=Mesa
LIMIT=0.2921
[[ -d $OUT_ROOT/ref && -d $OUT_ROOT/deriv_$LIMIT ]] || { echo "Phase 4's arms are missing under $OUT_ROOT"; exit 1; }
echo "libero extension ${PI05_JOB:-local} at $(date -Is): libero_10 trials 50-99, size limit $LIMIT"
run_bg 300m lib_ref_ext bash bench/libero_job.sh ref --suites libero_10 --trials 50 --first-trial 50
run_bg 600m lib_deriv_ext bash bench/libero_job.sh "deriv:$LIMIT" --suites libero_10 --trials 50 --first-trial 50
wait_bg
run 30m lib_ni_1000 python -I bench/libero/ni_libero.py "$OUT_ROOT/ref" "$OUT_ROOT/deriv_$LIMIT" --margin 0.02 \
  --out results/libero_deriv_ni_1000.json
finish "libero extension"
