#!/usr/bin/env bash
# b3 (2026-12-16): the prepared track's third network: b2's design (same latency), trained where the newest frame matters. b2 left
# 97% of Gemma's K/V change uncorrected, and bench/bridge_fit.py shows that matching the K/V is the wrong target: the best network
# that fits in 2.5 ms gains nothing in the actions. Changes against b2:
#   no --kv-weight     the actions are the only target
#   --aug 0.5          half of the newest frames are changed, with the original model's actions on the changed images as targets
#   --far 0.3          30% of the earlier frames come from 4 steps back instead of 1
#   --init-bridge      continues from b2's averaged weights
#   --lr-fast 5e-5     the SigLIP copy learns faster (training it helped in bridge_fit.py)
#   scripts/modal_jobs.sh submit b3_prep bash bench/b3_job.sh prep     frames 4 steps back (CPU), then 2 minutes of training (RTX)
#   scripts/modal_jobs.sh submit b3 bash bench/b3_job.sh train         120 minutes on a B200, then R1 on dev
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
OPT=(--predict --kv-from 12 --passes 2 --no-state-token --aug 0.5 --far 0.3 --far-lag 4 --lr-fast 5e-5 --eval-news 16
  --init-bridge results/train/b2/bridge.pt)
case "${1:?prep or train}" in
  prep)
    RUN_GPU=cpu run 300m fetch_prev4 python scripts/fetch_droid_prev.py --lag 4 --sets data/droid_train,data/droid_train2 --workers 12
    RUN_GPU=rtx run 20m b3_start python -m pi05_train.train_bridge "${OPT[@]}" --max-minutes 2 --workers 8 --out results/train/b3_start
    finish "b3_prep" ;;
  train)
    N=b3
    run 170m train_$N python -m pi05_train.train_bridge "${OPT[@]}" --max-minutes 120 --eval-every 2500 --workers 14 \
      --auto-resume --out results/train/$N
    run 60m r1_dev_$N python scripts/r1_sample_bridge.py --data data/droid101_dev.npz --bridge results/train/$N/bridge.pt \
      --arms bridge,news --out-dir results/r1_dev_$N
    run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
    finish "$N" ;;
esac
