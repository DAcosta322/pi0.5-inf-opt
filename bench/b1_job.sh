#!/usr/bin/env bash
# b1 (2026-12-16): the prepared track's first network (pi05_train/bridge.py). Gemma runs between calls on the frame 1/15 s
# before the newest one; a call corrects its K/V from the newest frame (8 SigLIP layers + a 4-layer network) and runs the
# expert once, read one step late. Starts from a8_k1's one-pass expert adapter. Targets: the original model on the newest
# frame. Without the network this baseline fails R1 on dev frames (job stale_r1: shift 0.082, energy 0.043, ooc +6.8).
# Then R1 on the dev frames: a lasting change (bridge) and a change that starts with the newest frame (news).
#   scripts/modal_jobs.sh submit b1 bash bench/b1_job.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
N=b1
run 170m train_$N python -m pi05_train.train_bridge --init-adapter results/train/a8_k1/adapter.pt --max-minutes 120 \
  --eval-every 2500 --workers 14 --auto-resume --out results/train/$N
run 60m r1_dev_$N python scripts/r1_sample_bridge.py --data data/droid101_dev.npz --bridge results/train/$N/bridge.pt \
  --arms bridge,news --out-dir results/r1_dev_$N
run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
finish "$N"
