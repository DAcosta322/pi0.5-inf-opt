#!/usr/bin/env bash
# A trained difference policy (bench/f3_job.sh, checkpoints/<run>) as the engine serves it, 2026-12-17: 8-bit weights (q1v_<run>, as
# distill_eval makes them), R1 with the real fallback to H2 (scripts/r1_sample_diff_engine.py), latency with the change check.
#   scripts/modal_jobs.sh submit e_<run> bash bench/diff_engine_job.sh <run> <set> [limits] [nobench|smoke]
#     <set>: dev, test2, test3; smoke: R1 on a few frames, unscored, to try the code
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
N="${1:?run}" S="${2:?frame set}" LIM="${3:-0.08}"
H2=weights=q1v,kernels=best,depth=skip:1,head=t1c_k2
LEV=weights=q1v_$N,kernels=best,tokens=pool2,depth=skip:1
[[ -f checkpoints/$N/config.json ]] || { echo "no checkpoints/$N"; exit 1; }
if [[ ! -f results/quant/q1v_$N.json ]]; then
  run 40m calib_$N python scripts/calibrate_quant.py --model checkpoints/$N --recipes q1a --suffix "_$N" --calib-lossy tokens=pool2 \
    --out results/calib_$N.json
  run 20m derive_$N env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base "q1a_$N" --add siglip_qkv:fp8_channel \
    --act siglip_qkv:fp8_token --keep-bias --name "q1v_$N"
  [[ -f results/quant/q1v_$N.json ]] || { finish "e_$N"; exit 1; }
  rm -f "results/quant/q1a_$N.json" "results/quant/q1a_$N.safetensors"
fi
[[ ${4:-} == nobench ]] || run 40m diff_bench_$N python bench/diff_bench.py --small checkpoints/$N --levers $LEV --strict $H2 \
  --out results/diff_bench_$N.json
OUT=results/r1_${S}_${N}_engine
if [[ ${4:-} == smoke ]]; then
  run 30m diffe_smoke_$N python scripts/r1_sample_diff_engine.py --small checkpoints/$N --levers $LEV --strict $H2 \
    --data data/droid101_$S.npz --limits "$LIM" --clean 16 --per-kind 4 --out-dir results/r1_smoke_$N
  finish "e_$N"
  exit
fi
run 90m diffe_r1_${S}_$N python scripts/r1_sample_diff_engine.py --small checkpoints/$N --levers $LEV --strict $H2 \
  --data data/droid101_$S.npz --limits "$LIM" --out-dir $OUT
run 30m score_diffe_${S}_$N env R1_REF_DIR=results/r1_$S bash bench/score_r1_dir.sh $OUT
finish "e_$N"
