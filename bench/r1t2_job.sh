#!/usr/bin/env bash
# A second R1 test set (2026-12-16), to confirm passes found after many variants were scored on R1's test frames.
# R1's test frames (data/droid101_test.npz: DROID 1.0.1 shards 256, 768, 1280 and 1792) have scored several variants of
# the same models: for the one-pass expert adapter a1_k1, a4, a4b, a6_e3, a6_r64, a8_k1, a8_e3 and a noise fit of a8_k1.
# A pass found that way is selected on those frames, so REPORT.md counts it only once it also passes here.
#   1. fetch: 4 frames per episode from DROID 1.0.1 shards 128, 641, 1151 and 1664, which no other split uses (dev: 0,
#      512, 1024, 1536; test: 256, 768, 1280, 1792; training: data/droid_train and data/droid_train2) into
#      data/droid101_test2.npz, with scripts/fetch_droid_frames.py's selection (as for the test set)
#   2. R1's lossless ref and null arms there (results/r1_test2), with R1's frame selection, seeds and sample counts
#   3. H2 (passes R1 on the test frames) as a check that a known pass passes here too (results/r1_test2_h2)
# Thresholds and analysis are R1's own (scripts/dist_gate.py); nothing is fitted on these frames. Candidates later:
#   python scripts/r1_sample.py --model <ckpt> --data data/droid101_test2.npz --configs "<cfg>" --out-dir <dir>
#   R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh <dir>
#   scripts/modal_jobs.sh submit r1t2 bash bench/r1t2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "r1t2 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
T2=data/droid101_test2.npz
if [[ ! -f $T2 ]]; then
  RUN_GPU=cpu run 120m fetch_test2 python3 -I scripts/fetch_droid_frames.py --dataset droid_101 \
    --shards 128,641,1151,1664 --per-episode 4 --raw data/droid_101_raw_test2 --out $T2 --delete-raw
fi
[[ -f $T2 ]] || { finish r1t2; exit 1; }
run_bg 120m r1t2_ref python scripts/r1_sample.py --data $T2 --arms ref --out-dir results/r1_test2
run_bg 120m r1t2_null python scripts/r1_sample.py --data $T2 --arms null --out-dir results/r1_test2
run_bg 120m r1t2_h2 python scripts/r1_sample.py --data $T2 --configs "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2" \
  --out-dir results/r1_test2_h2
wait_bg
run 30m score_r1t2_h2 env R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh results/r1_test2_h2
finish r1t2
