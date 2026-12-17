#!/usr/bin/env bash
# Trained track, first experiments (plan: small distilled add-ons, pi0.5 frozen):
#  1. checks of the training model (pi05_train/check.py);
#  2. T1 sampler heads distilled from openpi's 10-step sampler: 1 expert pass; 2 passes with a learned grid;
#  3. T2 prefix-token compressors refining 2x2 pooling: 128 image tokens from all 512 patches; 80 from the 320
#     letterbox-content patches;
#  4. their R1 screen with the training model (bf16, lossless) against the engine's lossless arms, plus the training
#     model's own euler10 and C4 sampler (what the training model itself costs against the engine);
#  5. the add-ons in the fast lane on C4's levers with real kernels (head= and compress= levers): R1 arms, scored, and
#     a latency ladder against C4; plus R1 arms of the 4-bit prefix/SigLIP recipes on the full patch grid (until now
#     screened only together with the letterbox drop, which fails on its own).
#   scripts/gpu_submit.sh --time 08:00:00 --name t1 bash bench/t1_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "t1 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=12
. bench/job_common.sh   # run, finish
T=results/train
run 25m train_check python -m pi05_train.check --out $T/check.json
run 60m t1_k1 python -m pi05_train.train_sampler --passes 1 --steps 3000 --max-minutes 50 --out $T/t1_k1
run 75m t1_k2 python -m pi05_train.train_sampler --passes 2 --t-mid 0.5 --learn-grid --steps 3000 --max-minutes 60 \
  --out $T/t1_k2
run 85m t2_p22 python -m pi05_train.train_tokens --pool 2,2 --steps 4000 --max-minutes 70 --out $T/t2_p22
run 85m t2_lb22 python -m pi05_train.train_tokens --letterbox --pool 2,2 --steps 4000 --max-minutes 70 --out $T/t2_lb22
run 100m screen_t1 python -m pi05_train.screen_r1 --out-dir results/r1_train --arms \
  "euler10;warp4s070@1.03;head=$T/t1_k1/head.pt;head=$T/t1_k2/head.pt;tokens=$T/t2_p22/compressor.pt;tokens=$T/t2_lb22/compressor.pt;tokens=$T/t2_lb22/compressor.pt+head=$T/t1_k2/head.pt"
run 40m score_t1 bash bench/score_r1_dir.sh results/r1_train

# 5. engine: C4's levers plus the add-ons that exist (a failed training run drops its arms)
. bench/kernel_flags.sh
B="weights=q1v,kernels=best,depth=skip:1"
C4="schedule=warp4s070,$B,noise=1.03"
SPECS=()
RUNGS="C4:$C4"
add() { SPECS+=("$2"); RUNGS+=";$1:$2"; }
[[ -f $T/t1_k1/head.pt ]] && add H1 "$B,head=t1_k1"
[[ -f $T/t1_k2/head.pt ]] && add H2 "$B,head=t1_k2"
add LP "patches=letterbox,tokens=pool2,schedule=warp4s070,$B,noise=1.03"
[[ -f $T/t2_p22/compressor.pt ]] && add P22 "tokens=pool2,schedule=warp4s070,$B,noise=1.03,compress=t2_p22"
[[ -f $T/t2_lb22/compressor.pt ]] && add LB22 "patches=letterbox,tokens=pool2,schedule=warp4s070,$B,noise=1.03,compress=t2_lb22"
[[ -f $T/t2_lb22/compressor.pt && -f $T/t1_k2/head.pt ]] && add LB22H2 "patches=letterbox,tokens=pool2,$B,compress=t2_lb22,head=t1_k2"
SPECS+=("weights=q2r" "weights=q3r" "weights=q2ra" "weights=q3ra")
CONFIGS=$(IFS=';'; echo "${SPECS[*]}")
echo "engine arms: $CONFIGS"
run 100m r1_addons python scripts/r1_sample.py --configs "$CONFIGS" --out-dir results/r1_addons
run 45m score_addons bash bench/score_r1_dir.sh results/r1_addons
run 30m ladder_addons python bench/ladder.py --baseline-iters 0 --rungs "$RUNGS" --out results/ladder_addons.json
finish t1
