#!/usr/bin/env bash
# The lane's run-to-run drift (2026-12-19, 13:30): job verify2's lane samples were 0.026 of R1's sd off job dr1_i7's on a frame (0.0065 over
# its 4 frames), where jobs clock and verify had been 0.0009 off, with the sampler's code unchanged in between. Host or code? In each of
# <copies> RTX containers: the driver, then bench/lane_repro.py with the lane committed at 5bbda6c (--impl head, 1 rep) and with today's
# (--impl new, 2 reps in one process), on the 4 dev frames lane_equal checks. Then on the CPU, each against dr1_i7's samples and the new
# against the head of the same container, in R1's units (bench/lane_equal.py, descriptive).
#   scripts/modal_jobs.sh submit drift bash bench/drift_job.sh [copies, default 4]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/check/drift
LOG=results/logs
TAIL_LINES=12
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
C="${1:-4}"
export RUN_GPU=rtx
for ((c = 0; c < C; c++)); do
  run_bg 30m drift_$c bash -c "nvidia-smi --query-gpu=name,driver_version,vbios_version --format=csv,noheader; uname -r; \
python bench/lane_repro.py --impl head --reps 1 --out results/check/drift/head_$c.json | grep -A3 vs_saved; \
python bench/lane_repro.py --impl new --reps 2 --out results/check/drift/new_$c.json | grep -A3 'vs_saved\|vs_rep0'"
done
wait_bg
unset RUN_GPU
run 10m drift_compare env CUDA_VISIBLE_DEVICES= bash -c 'for c in $(seq 0 '"$((C - 1))"'); do for impl in head new; do \
f=results/check/drift/${impl}_$c.npz; [[ -f $f ]] || continue; echo "== copy $c $impl vs dr1_i7"; \
python bench/lane_equal.py $f results/r1_lane_i7_bridge_s0.npz | grep "lin1_equal\|lin1_max\|r1_"; done; \
[[ -f results/check/drift/new_$c.npz && -f results/check/drift/head_$c.npz ]] && { echo "== copy $c new vs head"; \
python bench/lane_equal.py results/check/drift/new_$c.npz results/check/drift/head_$c.npz | grep "lin1_equal\|lin1_max\|r1_"; }; done'
finish drift
