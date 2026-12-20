#!/usr/bin/env bash
# Phase 4 of the plan of 2026-12-19: the derivative policy's design in LIBERO's closed loop with pi05_libero's own exact derivative
# (pi05_vllm/derivative_libero.py, C4L as the fallback). The rule is in results/REPORT.md, written before any of these episodes. On Modal
# (rtxw: the policy server and 10 LIBERO workers rendering with Mesa); results in results/r2_libero_mesa/ (never paired with the Slurm arms
# of results/r2_libero/, which rendered with NVIDIA's EGL).
#   scripts/modal_jobs.sh submit libderiv bash bench/libero_deriv_job.sh [trials per task, default 50] [cost guard in dollars, default 20]
# 1. derivsmoke: 2 libero_10 tasks x 2 trials of the derivative arm (no size fallback) with videos; the job stops unless all 4 run and
#    at least 2 succeed, or if the arm's projected cost (its median call time x 60 calls per episode x the episodes, on an rtxw container
#    at about $5.5 an hour) is above the guard
# 2. derivcal: 50 libero_10 episodes from random placements (seed base 100, never the evaluation's initial states), no size fallback;
#    bench/libero/size_limit.py gives the size limit (calls that fall back for either reason: i7's 21.1%)
# 3. the new lossless reference (seed base 0) and the derivative arm with that limit, libero_10 x <trials>, paired (at once)
# 4. bench/libero/ni_libero.py, margin 2 points
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
export OUT_ROOT=results/r2_libero_mesa LIBERO_EGL_VENDOR=Mesa
TRIALS="${1:-50}" GUARD="${2:-20}"
mkdir -p "$OUT_ROOT"
echo "libero derivative job ${PI05_JOB:-local} at $(date -Is): libero_10 x $TRIALS trials, cost guard \$$GUARD"

run 60m lib_deriv_smoke bash bench/libero_job.sh derivsmoke
read -r OK N MS < <(python3 -I -c 'import json, pathlib, statistics, sys
rows = [json.loads(l) for p in pathlib.Path(sys.argv[1]).glob("episodes*.jsonl") for l in p.read_text().splitlines() if l.strip()]
ms = [r["server_ms_p50"] for r in rows if r.get("server_ms_p50") is not None]
print(sum(bool(r["success"]) for r in rows), sum(r["error"] is None for r in rows), statistics.median(ms) if ms else 1e9)' "$OUT_ROOT/derivsmoke")
COST=$(python3 -I -c "print(round(${MS:-1e9} / 1e3 * 60 * 10 * $TRIALS / 3600 * 5.5, 1))")
echo "smoke: ${OK:-?} of 4 succeeded, ${N:-?} ran without error; median call ${MS:-?} ms; derivative arm projected at \$$COST"
if [[ " ${FAILED_STEPS[*]:-} " == *" lib_deriv_smoke "* || "${N:-0}" -lt 4 || "${OK:-0}" -lt 2 ]]; then
  FAILED_STEPS+=("lib_deriv_smoke_check")
  finish "libero derivative (stopped after the smoke arm)"
  exit 1
fi
if python3 -I -c "import sys; sys.exit(0 if $COST > $GUARD else 1)"; then
  FAILED_STEPS+=("lib_deriv_cost_guard")
  echo "the derivative arm would cost about \$$COST, over the guard of \$$GUARD: stopped (report and ask)"
  finish "libero derivative (stopped by the cost guard)"
  exit 1
fi

run 120m lib_deriv_cal bash bench/libero_job.sh derivcal --suites libero_10 --trials 5
LIMIT=$(python -I bench/libero/size_limit.py "$OUT_ROOT/derivcal" --out results/libero_deriv_size_limit.json | tail -n 1)
echo "size limit: $LIMIT"
[[ "$LIMIT" =~ ^([0-9.e+-]+|inf)$ ]] || { FAILED_STEPS+=("lib_deriv_size_limit"); finish "libero derivative"; exit 1; }

run_bg 300m lib_ref bash bench/libero_job.sh ref --suites libero_10 --trials "$TRIALS"
run_bg 600m lib_deriv bash bench/libero_job.sh "deriv:$LIMIT" --suites libero_10 --trials "$TRIALS"
wait_bg
LABEL="$(printf '%s' "deriv:$LIMIT" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
run 30m lib_ni python -I bench/libero/ni_libero.py "$OUT_ROOT/ref" "$OUT_ROOT/$LABEL" --margin 0.02 --out results/libero_deriv_ni.json
finish "libero derivative"
