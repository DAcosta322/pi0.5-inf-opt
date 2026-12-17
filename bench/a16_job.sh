#!/usr/bin/env bash
# a16 (2026-12-17): SigLIP's fp8 MLP on zero-padded operands (pi05_vllm/fastpath.py _vit_triton). First run: fc2 split-K
# (flag PI05_VIT_FC2_SPLIT, since removed): padding alone was bit-exact and faster, so the flag is now PI05_VIT_FC2_PAD
# (fc1's N and fc2's K zero-padded 4304 -> 4352, fc2 unsplit). Off by default and kept out of bench/kernel_flags.sh
# until both sessions agree. Rerun (a16b): bit-exact actions expected (on against off: max |difference| 0).
#   1. tests: the CPU suite
#   2. bench/a16_probe.py mlp: one MLP block bit-compared (padding alone must be exact), timed in graphs, fc2 tiles swept
#   3. H2 on the dev frames with the flag off and on (separate processes); scored; actions compared (off against a12's
#      H2 file: run-to-run; on against off: the change)
#   4. latency: H2 off / on / off / on in one container (bench/ladder.py)
# Go: enable it for the strict line if the dev arm passes with every row within noise of H2's and the ladder saves at
# least 0.1 ms p50.
#   scripts/modal_jobs.sh submit a16 bash bench/a16_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a16 job on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
H2="weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
RUN_GPU=cpu run 30m cpu_tests_a16 python -m pytest -q tests/test_cpu.py
run 30m probe_a16 python bench/a16_probe.py mlp --out results/a16_probe.json
run_bg 60m r1_dev_a16_off python scripts/r1_sample.py --data $DEV --configs "$H2" --out-dir results/r1_dev_a16_off
run_bg 60m r1_dev_a16_on env PI05_VIT_FC2_PAD=1 python scripts/r1_sample.py --data $DEV --configs "$H2" \
  --out-dir results/r1_dev_a16_on
wait_bg
for S in off on; do
  run 30m score_a16_$S env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a16_$S
done
OFF=$(ls results/r1_dev_a16_off/cand__*.npz | head -1)
ON=$(ls results/r1_dev_a16_on/cand__*.npz | head -1)
A12=$(ls results/r1_dev_a12/cand__weights=q1v+kernels=best+*.npz | head -1)
run 20m cmp_a16 env CUDA_VISIBLE_DEVICES= bash -c "python bench/a16_probe.py compare '$A12' '$OFF' \
  --out results/a16_cmp_run.json && python bench/a16_probe.py compare '$OFF' '$ON' --out results/a16_cmp_split.json"
L="python bench/ladder.py --baseline-iters 0 --rungs H2:$H2"
run 45m ladder_a16 bash -c "$L --out results/ladder_a16_off1.json && PI05_VIT_FC2_PAD=1 $L \
  --out results/ladder_a16_on1.json && $L --out results/ladder_a16_off2.json && PI05_VIT_FC2_PAD=1 $L \
  --out results/ladder_a16_on2.json"
finish a16
