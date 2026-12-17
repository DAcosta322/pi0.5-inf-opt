#!/usr/bin/env bash
# a1_k1's over-dispersion corrected with the noise lever (2026-12-16). a1_k1 (d2: LoRA r32 on the expert, one trained
# Euler pass, 7.98 ms p50) is the most accurate distilled model so far (R1 energy bound 0.014-0.016 against 0.03) and
# fails only on spread (1.085) and out-of-cloud excess (+7.7 to +8.1 points against 3). As a2 did for a1_pool: its
# deployable arm (schedule=euler1, q1v_a1_k1, kernels=best) at noise 1 and 0.90-0.96 on R1's dev split
# (results/r1_dev, reference and null from a2), bench/pick_noise.py picks a scale (spread in [0.95, 1.05] and
# out-of-cloud bound at most 3, then the lowest energy bound), then both arms at that scale on R1's test frames.
#   scripts/modal_jobs.sh submit a4 bash bench/a4_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a4 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
CK=checkpoints/a1_k1
DEP="schedule=euler1,weights=q1v_a1_k1,kernels=best,depth=skip:1"
for f in results/r1_dev/ref__lossless__*.npz results/r1_dev/null__lossless__*.npz; do
  [[ -f $f ]] || { echo "no dev reference arms in results/r1_dev (job a2)"; FAILED_STEPS+=(no_dev_ref); finish a4; exit 1; }
done
[[ -f results/quant/q1v_a1_k1.json ]] || { echo "no q1v_a1_k1 (job d2k)"; FAILED_STEPS+=(no_artifact); finish a4; exit 1; }
for g in 1 0.9 0.92 0.93 0.94 0.95 0.96; do
  cfg=$DEP; [[ $g == 1 ]] || cfg+=",noise=$g"
  run_bg 120m "r1_dev_a1k1_$g" python scripts/r1_sample.py --model $CK --data $DEV --configs "$cfg" \
    --out-dir results/r1_dev_a1_k1
done
wait_bg
run 30m score_dev_a1k1 env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a1_k1
BEST=$(python3 -I bench/pick_noise.py results/r1_dev_a1_k1/scored/table.json)
echo "dev fit for a1_k1: noise=${BEST:-1 (no scale beats the trained sampler)}"
if [[ -n $BEST ]]; then
  run_bg 90m r1_a1_k1_noise_dep python scripts/r1_sample.py --model $CK --configs "$DEP,noise=$BEST" \
    --out-dir results/r1_a1_k1_noise
  run_bg 90m r1_a1_k1_noise_bf16 python scripts/r1_sample.py --model $CK --configs "schedule=euler1,depth=skip:1,noise=$BEST" \
    --out-dir results/r1_a1_k1_noise
  wait_bg
  run 30m score_a1_k1_noise bash bench/score_r1_dir.sh results/r1_a1_k1_noise
fi
finish a4
