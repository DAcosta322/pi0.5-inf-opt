#!/usr/bin/env bash
# b2 (2026-12-16): the prepared track's second network. b1 stayed at dev energy 0.035 (0.037 with the newest frame hidden), and
# bench/bridge_oracle.py shows why: the robot's state in the prompt matters as much as the images, b1 never corrects those
# rows, and one pass cannot get below 0.025 even with exact K/V. Changes against b1:
#   --predict     the prompt prepared between calls holds the state extrapolated to the next frame (no latency)
#   --kv-from 12  only Gemma layers 12-17 are corrected (they carry nearly all of the gain)
#   --kv-weight   the corrected K/V are also trained against the newest frame's true K/V
#   --passes 2, --no-state-token
#   scripts/modal_jobs.sh submit b2_start bash bench/b2_job.sh start    both starting points, 1.5 minutes each on an RTX
#   scripts/modal_jobs.sh submit b2 bash bench/b2_job.sh train [<init adapter>]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
OPT=(--predict --kv-from 12 --kv-weight 0.03 --passes 2 --no-state-token)
case "${1:?start or train}" in
  start)
    RUN_GPU=rtx run 20m b2_start_base python -m pi05_train.train_bridge "${OPT[@]}" --max-minutes 1.5 --workers 8 --out results/train/b2_start_base
    RUN_GPU=rtx run 20m b2_start_k1 python -m pi05_train.train_bridge "${OPT[@]}" --init-adapter results/train/a8_k1/adapter.pt \
      --max-minutes 1.5 --workers 8 --out results/train/b2_start_k1
    . bench/kernel_flags.sh
    RUN_GPU=rtx run 20m b2_latency python bench/prepared_bench.py --weights q1v --no-state-token --passes 2 --predict --kv-from 12 \
      --out results/prepared_bench_b2.json
    finish "b2_start" ;;
  train)
    N=b2
    run 170m train_$N python -m pi05_train.train_bridge "${OPT[@]}" ${2:+--init-adapter "$2"} --max-minutes 120 \
      --eval-every 2500 --workers 14 --auto-resume --out results/train/$N
    run 60m r1_dev_$N python scripts/r1_sample_bridge.py --data data/droid101_dev.npz --bridge results/train/$N/bridge.pt \
      --arms bridge,news --out-dir results/r1_dev_$N
    run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
    finish "$N" ;;
esac
