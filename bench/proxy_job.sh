#!/usr/bin/env bash
# Proxy GPUs (2026-12-19, fix plan items 11 and 12): the strict default A17 on an L4 (sm_89, ~300 GB/s, close to Jetson
# Thor's 273 GB/s) and an L40S (sm_89, 48 GB), and on the L40S the derivative policy's preparation, to see what a GPU
# slower than the deployment one does to its 67 ms deadline. The kernels and their tile tables were tuned on the RTX PRO
# 6000 (sm_120), so each GPU runs the lanes twice: with the gated kernel flags (bench/kernel_flags.sh) and with none (the
# default kernels). A rung that fails is reported in its log, not fatal.
#   scripts/modal_jobs.sh submit proxy bash bench/proxy_job.sh [l4] [l40s]
# Results: results/proxy/ladder_<gpu>_<flags>_{lossless,a17}.json, results/proxy/derivative_bench_l40s_<flags>.json.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/proxy
LOG=results/logs
TAIL_LINES=24
. bench/job_common.sh   # run, run_bg, wait_bg, finish
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"
# The original model's lane as the derivative policy prepares with it (job dl_i7).
FULL="weights=q1v,kernels=best,schedule=euler10"
GPUS="${*:-l4 l40s}"
for G in $GPUS; do
  case $G in
    l4) MEM=0.6 ;;    # 24 GB: the default 0.3 is less than the 6.3 GB of weights
    l40s) MEM=0.3 ;;
    *) echo "unknown GPU $G"; exit 2 ;;
  esac
  for F in tuned plain; do
    SRC=": no kernel flags"
    [[ $F == tuned ]] && SRC=". bench/kernel_flags.sh"
    RUN_GPU=$G run_bg 90m proxy_${G}_$F bash -c "$SRC
      nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
      export PI05_GPU_MEMORY_UTILIZATION=$MEM
      python bench/ladder.py --baseline-iters 100 --iters 500 --pace-hz 15 --pace-iters 200 --rungs 'L1:lossless' \
        --out results/proxy/ladder_${G}_${F}_lossless.json
      python bench/ladder.py --model checkpoints/a14_s2 --baseline-iters 0 --iters 500 --pace-hz 15 --pace-iters 200 \
        --rungs 'A17:$A17' --out results/proxy/ladder_${G}_${F}_a17.json"
  done
done
wait_bg
if [[ " $GPUS " == *" l40s "* ]]; then
  # Two vLLM engines at 0.2 of 48 GB each, plus the small model outside vLLM: fits. Preparing will take longer than the
  # frame period here; the bench reports how much.
  for F in tuned plain; do
    SRC=": no kernel flags"
    [[ $F == tuned ]] && SRC=". bench/kernel_flags.sh"
    RUN_GPU=l40s run 60m proxy_l40s_derivative_$F bash -c "$SRC
      unset PI05_GPU_MEMORY_UTILIZATION
      python bench/derivative_lane_bench.py --small checkpoints/i7 --full-levers '$FULL' --frames 16 --iters 100 \
        --pace-iters 100 --out results/proxy/derivative_bench_l40s_$F.json"
  done
fi
finish proxy
