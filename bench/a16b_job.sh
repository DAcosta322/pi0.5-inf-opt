#!/usr/bin/env bash
# a16b (2026-12-17): PI05_VIT_FC2_PAD=1 (SigLIP's fc1 N / fc2 K zero-padded 4304 -> 4352, fc2 unsplit, tile 64x64x128 with
# 5 stages). a16 found padding alone bit-exact on one MLP block and faster than split-K. Here:
#   1. bench/a16_probe.py mlp with the padded tile (pad against lane must be bit-equal)
#   2. H2 on the dev frames with the flag on, actions compared with a16's flag-off file (expected: max |difference| 0;
#      scored only if they differ)
#   3. latency: H2 off / on / off / on in one container
#   scripts/modal_jobs.sh submit a16b bash bench/a16b_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a16b job on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
H2="weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
run 30m probe_a16b python bench/a16_probe.py mlp --out results/a16b_probe.json
run 60m r1_dev_a16b_on env PI05_VIT_FC2_PAD=1 python scripts/r1_sample.py --data $DEV --configs "$H2" \
  --out-dir results/r1_dev_a16b_on
OFF=$(ls results/r1_dev_a16_off/cand__*.npz | head -1)
ON=$(ls results/r1_dev_a16b_on/cand__*.npz | head -1)
run 20m cmp_a16b env CUDA_VISIBLE_DEVICES= python bench/a16_probe.py compare "$OFF" "$ON" --out results/a16b_cmp_pad.json
if ! grep -q '"max_abs": 0.0,' results/a16b_cmp_pad.json 2>/dev/null; then
  run 30m score_a16b_on env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a16b_on
fi
L="python bench/ladder.py --baseline-iters 0 --rungs H2:$H2"
run 45m ladder_a16b bash -c "$L --out results/ladder_a16b_off1.json && PI05_VIT_FC2_PAD=1 $L \
  --out results/ladder_a16b_on1.json && $L --out results/ladder_a16b_off2.json && PI05_VIT_FC2_PAD=1 $L \
  --out results/ladder_a16b_on2.json"
finish a16b
