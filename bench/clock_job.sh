#!/usr/bin/env bash
# Phase 1 of the plan of 2026-12-19 on the RTX PRO 6000: the derivative policy's fixes (pi05_vllm/derivative_rules.py, the leaner prepare,
# the change check before the call, the server's --engine derivative) checked and timed as a robot would use them.
#   scripts/modal_jobs.sh push data/droid100_stream.npz        (once: scripts/droid_stream.py builds it)
#   scripts/modal_jobs.sh submit clock bash bench/clock_job.sh [new1 minutes, default 45]
# Checks first, at once (each step its own container under Modal):
#   cpu_tests       tests/test_cpu.py on a CPU container
#   lane_sample, lane_equal   4 dev frames of shard 0 through the changed lane against job dr1_i7's samples: base and lin1 must be equal
#   clock_sanity    the harness in the old benchmark's mode (bench/derivative_clock.py --sanity): call() p50 must be within 1.2-1.8 ms
#                   (job dl_i7: 1.47 ms); the clock runs below start only then
#   e2e_a17, e2e_derivative   the server against the in-process lanes (bench/serve_e2e.py), and its latency at 15 Hz
# Then the clock runs, at once: the opt-in with the 2026-12-19 rules (a call every frame, 45 minutes; every 8 frames, 15), the rules
# before 2026-12-19 (every frame, 15) and A17 alone (every frame, 15). Results in results/clock/ and results/check/.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/clock results/check
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
MIN="${1:-45}"
[[ -f data/droid100_stream.npz ]] || { echo "data/droid100_stream.npz missing: scripts/modal_jobs.sh push data/droid100_stream.npz" >&2; exit 2; }
echo "clock job ${PI05_JOB:-local} at $(date -Is)"

run_bg 20m cpu_tests env CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_cpu.py
run_bg 60m e2e_a17 python bench/serve_e2e.py a17 --out results/check/serve_a17.json
run_bg 90m e2e_derivative python bench/serve_e2e.py derivative --out results/check/serve_derivative.json
run_bg 30m lane_sample python scripts/r1_sample_derivative_lane.py --student checkpoints/i7 --shard 0/3 --arms bridge --limit 4 \
  --full-levers weights=q1v,kernels=best,schedule=euler10 --out results/check/lane_i7
run 40m clock_sanity python bench/derivative_clock.py --sanity --out results/clock/sanity.json
if python3 -I -c 'import json, sys
c = json.load(open(sys.argv[1]))["sanity"]["call"]["p50"]
print(f"sanity: call() p50 {c:.3f} ms (job dl_i7: 1.47)")
sys.exit(0 if 1.2 <= c <= 1.8 else 1)' results/clock/sanity.json; then
  run_bg 75m clock_new1 python bench/derivative_clock.py --rules new --every 1 --minutes "$MIN" --out results/clock/new_every1.json
  run_bg 40m clock_new8 python bench/derivative_clock.py --rules new --every 8 --minutes 15 --out results/clock/new_every8.json
  run_bg 40m clock_old1 python bench/derivative_clock.py --rules old --every 1 --minutes 15 --out results/clock/old_every1.json
  run_bg 40m clock_a17 python bench/derivative_clock.py --rules a17 --every 1 --minutes 15 --out results/clock/a17_every1.json
else
  FAILED_STEPS+=("clock_sanity_p50")
  echo "the harness does not reproduce dl_i7's call time: no clock runs"
fi
wait_bg
run 5m lane_equal env CUDA_VISIBLE_DEVICES= python bench/lane_equal.py results/check/lane_i7_bridge_s0.npz results/r1_lane_i7_bridge_s0.npz
finish "clock"
