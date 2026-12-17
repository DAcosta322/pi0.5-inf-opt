#!/usr/bin/env bash
# FP8 prefix qkv projections (artifact q1p = q1v + class prefix_qkv, 2026-12-16): 8.4 against 21 us per Gemma layer at 176
# rows. The first FP8 gate, a numerical one, rejected them; R1 had never scored them. On the frozen model with H2's other
# levers: real kernels against simulated ones, R1 once on the test frames, latency with and without.
#   scripts/modal_jobs.sh submit q1p bash bench/q1p_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=30
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
H="depth=skip:1,head=t1c_k2" P="tokens=pool2,depth=skip:1,schedule=euler1"
[[ -f results/quant/q1p.json ]] || run 20m derive_q1p env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py \
  --base q1v --add prefix_qkv:fp8_channel --act prefix_qkv:fp8_token --name q1p
run 20m compare_q1p python bench/lane_compare.py --out results/compare_q1p.json \
  --specs "weights=q1p,kernels=fake,$H;weights=q1p,kernels=best,$H;weights=q1v,kernels=best,$H;$H"
run 30m ladder_q1p python bench/ladder.py --baseline-iters 0 --pace-hz 15 --out results/ladder_q1p.json --rungs \
  "H2:weights=q1v,kernels=best,$H;H2P:weights=q1p,kernels=best,$H;PK1:weights=q1v,kernels=best,$P;PK1P:weights=q1p,kernels=best,$P"
run 90m r1_q1p python scripts/r1_sample.py --configs "weights=q1p,kernels=best,$H" --out-dir results/r1_q1p
run 30m score_q1p bash bench/score_r1_dir.sh results/r1_q1p
finish "q1p"
