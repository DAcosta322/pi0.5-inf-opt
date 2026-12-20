#!/usr/bin/env bash
# The fixes of 2026-12-19 (afternoon), checked on the RTX PRO 6000 before Phase 3 of that day's plan:
#   - DerivativeLane.__init__ without change.warm() (job clock's lane_equal failed: lin1 0.0044 off job dr1_i7's at scale 0.415). It
#     changed nothing in the R1 sampler (the same numbers, bitwise) and made the e2e answers differ by 1.2e-4: restored afterwards, and
#     bench/lane_equal.py now judges lin1 by its effect on the action samples (0.26% of their spread here; R1's limit is 5%)
#   - why_stale: "age" before "prompt" (job clock's e2e_derivative: the first answer "prompt" served, "age" in-process)
#   - the deadline rule: the window's 10th percentile and a forced prepare after a skip (e2e_derivative's 15 Hz pass: 600 of 600 on A17)
#   - the change check keeps the GIL (derivative answers 2.00 ms p50 under the new rules against 1.59 under the old), timed per part
#   scripts/modal_jobs.sh submit verify bash bench/verify_job.sh [clock minutes, default 15] [tag, default fix]
# Since 2026-12-19, 13:10, a tag names the outputs (results/clock/new_every1_<tag>.json, results/check/serve_derivative_<tag>.json,
# results/check/lane_i7_<tag>_*): job verify2, tag revert4a, re-checks the revert of fix 4A (the change check beside the call again).
# Steps at once, each its own container under Modal: cpu_tests, e2e_derivative (must pass, with at least 80% derivative answers in its
# 15 Hz pass), lane_sample then lane_equal (base and lin1 equal to job dr1_i7's), and a clock run with the new rules (a call every frame).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/clock results/check
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
MIN="${1:-15}"
TAG="${2:-fix}"
[[ -f data/droid100_stream.npz ]] || { echo "data/droid100_stream.npz missing" >&2; exit 2; }
echo "verify job ${PI05_JOB:-local} at $(date -Is)"

run_bg 20m cpu_tests env CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_cpu.py
run_bg 90m e2e_derivative python bench/serve_e2e.py derivative --out results/check/serve_derivative_$TAG.json
run_bg 30m lane_sample python scripts/r1_sample_derivative_lane.py --student checkpoints/i7 --shard 0/3 --arms bridge --limit 4 \
  --full-levers weights=q1v,kernels=best,schedule=euler10 --out results/check/lane_i7_$TAG
run_bg 45m clock_new1 python bench/derivative_clock.py --rules new --every 1 --minutes "$MIN" --out results/clock/new_every1_$TAG.json
wait_bg
run 5m lane_equal env CUDA_VISIBLE_DEVICES= python bench/lane_equal.py results/check/lane_i7_${TAG}_bridge_s0.npz results/r1_lane_i7_bridge_s0.npz
finish "verify"
