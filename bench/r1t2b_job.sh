#!/usr/bin/env bash
# Confirmation of a8_k1 with the noise fit on the second R1 test set (2026-12-16; bench/r1t2_job.sh builds the set and
# its ref and null arms). Job p_nf_a8k1 chose noise=0.98 with the gripper's noise unscaled (noisekeep=7) on the dev
# frames, and that arm passed R1 on the original test frames, which had scored many variants of the one-pass adapter.
# Rule, fixed before these frames were scored: the pass counts only if the deployable arm passes every R1 row on both
# subsets here, with R1's thresholds (scripts/dist_gate.py), scored against results/r1_test2. The bf16 arm is reported
# alongside. Nothing is fitted on these frames, and this arm is scored on them once.
# This job samples only; scoring waits for r1t2's ref and null arms:
#   R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh results/r1_test2_a8_k1n
#   scripts/modal_jobs.sh submit r1t2b bash bench/r1t2b_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "r1t2b job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
T2=data/droid101_test2.npz
[[ -f $T2 ]] || { echo "missing $T2 (bench/r1t2_job.sh)"; exit 2; }
LEV="schedule=euler1,depth=skip:1,noise=0.98,noisekeep=7"
run 120m r1t2_a8k1n python scripts/r1_sample.py --model checkpoints/a8_k1 --data $T2 \
  --configs "weights=q1v_a8_k1,kernels=best,$LEV;$LEV" --out-dir results/r1_test2_a8_k1n
finish r1t2b
