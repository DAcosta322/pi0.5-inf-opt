#!/usr/bin/env bash
# Phase 1 (Jetson/RTX 4-bit plan): multi-arch Triton tile tuning (L4 SM89, L40S SM89, RTX SM120), 4-bit calibration on
# checkpoints/a14_s2 (q4a8 W4A8, q4nv/q4nv_v NVFP4, q4w16 W4A16), standalone EdgeEngine latency benchmarks on L4/L40S/RTX,
# and dev R1 screen (with existing a17_h in bf16 before Phase 2 head retraining).
#
#   scripts/modal_jobs.sh submit j1_tune bash bench/j1_tune_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/profiles results/j1
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

M=checkpoints/a14_s2
DEV=data/droid101_dev.npz
H=a17_h

# Step 1: tune tiles per GPU arch + calibrate 4-bit artifacts on a14_s2 in parallel.
RUN_GPU=l4   run_bg 60m tune_l4   python bench/tune_edge.py --out results/profiles/sm89_l4.json
RUN_GPU=l40s run_bg 60m tune_l40s python bench/tune_edge.py --out results/profiles/sm89_l40s.json
RUN_GPU=rtx  run_bg 60m tune_rtx  python bench/tune_edge.py --out results/profiles/sm120_rtx.json
if [[ ! -f results/quant/q4a8_a14_s2.json || ! -f results/quant/q4nv_a14_s2.json || ! -f results/quant/q4w16_a14_s2.json ]]; then
  RUN_GPU=rtx run_bg 75m calib_j1 python scripts/calibrate_quant.py \
    --model "$M" --recipes q4a8,q4nv,q4nv_v,q4w16 --suffix _a14_s2 \
    --calib-lossy schedule=euler1 --out results/j1/calib_a14_s2.json
fi
wait_bg

# Step 2: benchmark standalone EdgeEngine on L4 (Thor BW proxy), L40S, and RTX PRO 6000 + screen dev R1 in parallel.
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=$H"
A17B="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=$H,head_dtype=bf16"
W4A8="weights=q4a8_a14_s2,kernels=triton,depth=skip:2,head=$H,head_dtype=bf16"
W4NV="weights=q4nv_a14_s2,kernels=vllm,depth=skip:2,head=$H,head_dtype=bf16"
W4NVV="weights=q4nv_v_a14_s2,kernels=vllm,depth=skip:2,head=$H,head_dtype=bf16"
W4A16="weights=q4w16_a14_s2,kernels=triton,depth=skip:2,head=$H,head_dtype=bf16"

RUN_GPU=l4 run_bg 45m bench_l4 bash -c "
  python bench/edge_bench.py --model $M --lossy '$A17'   --out results/j1/bench_l4_a17.json
  python bench/edge_bench.py --model $M --lossy '$A17B'  --out results/j1/bench_l4_a17_bf16.json
  python bench/edge_bench.py --model $M --lossy '$W4A8'  --out results/j1/bench_l4_w4a8.json
  python bench/edge_bench.py --model $M --lossy '$W4A16' --out results/j1/bench_l4_w4a16.json
"
RUN_GPU=l40s run_bg 45m bench_l40s bash -c "
  python bench/edge_bench.py --model $M --lossy '$A17'   --out results/j1/bench_l40s_a17.json
  python bench/edge_bench.py --model $M --lossy '$W4A8'  --out results/j1/bench_l40s_w4a8.json
"
RUN_GPU=rtx run_bg 45m bench_rtx bash -c "
  python bench/edge_bench.py --model $M --lossy '$A17'   --out results/j1/bench_rtx_a17.json
  python bench/edge_bench.py --model $M --lossy '$A17B'  --out results/j1/bench_rtx_a17_bf16.json
  python bench/edge_bench.py --model $M --lossy '$W4A8'  --out results/j1/bench_rtx_w4a8.json
  python bench/edge_bench.py --model $M --lossy '$W4NV'  --out results/j1/bench_rtx_nvfp4.json
  python bench/edge_bench.py --model $M --lossy '$W4NVV' --out results/j1/bench_rtx_nvfp4v.json
  python bench/edge_bench.py --model $M --lossy '$A17' --wait-mode spin --out results/j1/bench_rtx_a17_spin.json
"
RUN_GPU=rtx run_bg 90m r1_dev_j1_screen python scripts/r1_sample.py --engine edge --model "$M" --data "$DEV" \
  --configs "$A17B;$W4A8;$W4NV;$W4NVV;$W4A16" --out-dir results/r1_dev_j1_screen
wait_bg

RUN_GPU=cpu run 30m score_dev_j1_screen env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j1_screen
finish j1_tune
