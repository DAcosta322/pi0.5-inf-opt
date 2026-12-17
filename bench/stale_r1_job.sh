#!/usr/bin/env bash
# The prepared track's baselines without any trained network, on R1's dev frames (2026-12-16): the policy on the frame 1/15 s
# earlier, its chunk read one step late; plus a check that the PyTorch sampler reproduces the engine's a8_k1 arm.
#   scripts/modal_jobs.sh submit stale_r1 bash bench/stale_r1_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=30
. bench/job_common.sh   # run, finish
run 60m r1_stale python scripts/r1_sample_bridge.py --data data/droid101_dev.npz --adapter results/train/a8_k1/adapter.pt \
  --arms now1,stale1,stale10 --out-dir results/r1_dev_stale
run 30m score_stale env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_stale
finish "stale_r1"
