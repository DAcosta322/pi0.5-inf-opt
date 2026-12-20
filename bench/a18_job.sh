#!/usr/bin/env bash
# a18 (2026-12-17, strict 5 ms stage 4, approved by the user; Stage 4 capped at $50): two levers on A17's stack
# (checkpoints/a14_s2, weights=q1v_a14_s2,kernels=best,depth=skip:2), each trained under the deployed FP8 numerics
# (train_distill --weights q1v_a14_s2, pi05_train/fakequant.py) against the original model's 8-sample caches.
#   a18_k1  one expert pass: LoRA r32 on the expert, endpoint objective (schedule=euler1), energy weight 0.1, from
#           a11_ak1's adapters, 70 minutes. Saves the second expert pass and the head: about -0.7 ms (K1 7.88 against
#           H2 8.61 in a12). The one-pass adapters a8_k1 / a8_k1b / a11_ak1b failed three test sets by small margins
#           (shift, ooc) without the deployed numerics in training; a13 / a17 showed those numerics halve the shift.
#   a18_s3  depth=skip:3: LoRA r256 on the k / v of the K/V-only layers 14-16, from a14_s2 (its layers 15-16 trained
#           for skip:2), 60 minutes. -0.27 ms. Needs its own head afterwards (heads do not transfer; job a19).
# NVFP4 MLPs are not run: at most -0.44 ms on this card, untrained recipes fail clean ooc (4.4 against 3), and QAD of
# Gemma's MLPs would not fit the budget next to these two.
# Steps: CPU tests; an RTX smoke run of both recipes (k1 exported, then bench/a18_check.py: every tensor outside the
# expert equals a14_s2's, i.e. the export merged into the reference weights, not the dequantised ones); both trainings
# side by side on B200s; FP8 artifacts q1v_a18_k1 / q1v_a18_s3 (as a14); dev R1 arms:
#   k1: weights=q1v_a18_k1,kernels=best,schedule=euler1,depth=skip:2, then (as a11) the dev offset folded into the
#       output bias (checkpoints/a18_k1b) and its arms unscaled and noise=0.98,noisekeep=7, bench/pick_noise.py's pick
#   s3: weights=q1v_a18_s3,kernels=best,depth=skip:3,head=t1c_k2 (comparable with a14_s2's row with t1c_k2:
#       shift 0.031 / 0.041, e_mean 0.015 / 0.011, ooc 2.43 / 1.34)
# and a ladder: A17 and the k1 pick in one container.
# Go rules, fixed before any of this is scored:
#   k1 goes to a held-out set only if its picked arm passes every R1 row on both dev subsets with every shift bound
#      <= 0.040 and every ooc bound <= 2.5 (one-pass adapters passed dev narrowly and then failed test sets narrowly).
#   s3 gets a head (job a19) only if its t1c_k2 arm passes every R1 row on both dev subsets.
#   scripts/modal_jobs.sh submit a18 bash bench/a18_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a18 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
T=results/train
DEV=data/droid101_dev.npz
ORIG=checkpoints/pi05_droid_vllm BASE=checkpoints/a14_s2 Q=q1v_a14_s2
INIT=$T/a11_ak1/adapter.pt
[[ -f $INIT ]] || INIT=$T/a8_k1/adapter.pt
echo "k1 starts from $INIT"
COMMON=(--mode lora --model $BASE --cache-model $ORIG --weights $Q --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)
K1=(--towers expert --rank 32 --skip 2 --objective endpoint --passes 1 --energy-weight 0.1 --samples 4
  --init-adapter $INIT)
S3=(--towers kv --rank 256 --skip 3)
SMOKE=(--steps 2 --batch 2 --eval-frames 2 --eval-samples 2 --workers 2)
RUN_GPU=cpu run 30m cpu_tests_a18 python -m pytest -q tests/test_cpu.py
if [[ ! -f checkpoints/a18_k1/config.json || ! -f checkpoints/a18_s3/config.json ]]; then
  RUN_GPU=rtx run 40m smoke_a18 bash -c "python -m pi05_train.train_distill ${COMMON[*]} ${K1[*]} ${SMOKE[*]} \
    --out $T/a18_smoke_k1 --export checkpoints/a18_smoke_k1 \
    && python -m pi05_train.train_distill ${COMMON[*]} ${S3[*]} ${SMOKE[*]} --out $T/a18_smoke_s3 \
    && python3 -I bench/a18_check.py $BASE checkpoints/a18_smoke_k1 'expert\\.layers\\.'; rc=\$?; \
    rm -rf checkpoints/a18_smoke_k1; exit \$rc"
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_a18 "* ]]; then  # verdict (bench/job_common.sh) records failed steps
    echo "smoke run failed: no training"; finish a18; exit 1
  fi
  [[ -f checkpoints/a18_k1/config.json ]] || run_bg 100m train_a18_k1 python -m pi05_train.train_distill \
    "${COMMON[@]}" "${K1[@]}" --lr 1e-4 --max-minutes 70 --eval-every 1000 --out $T/a18_k1 --export checkpoints/a18_k1
  [[ -f checkpoints/a18_s3/config.json ]] || run_bg 90m train_a18_s3 python -m pi05_train.train_distill \
    "${COMMON[@]}" "${S3[@]}" --lr 1e-4 --max-minutes 60 --eval-every 3000 --out $T/a18_s3 --export checkpoints/a18_s3
  wait_bg
fi
for N in a18_k1 a18_s3; do  # calibrated at full depth with one pass, as a11 / a14
  [[ -f checkpoints/$N/config.json && ! -f results/quant/q1v_$N.json ]] || continue
  run_bg 60m quant_$N bash -c "python scripts/calibrate_quant.py --model checkpoints/$N --recipes q1a --suffix _$N \
    --calib-lossy schedule=euler1 --out results/calib_$N.json && env CUDA_VISIBLE_DEVICES= python \
    scripts/derive_artifact.py --base q1a_$N --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias \
    --name q1v_$N && rm -f results/quant/q1a_$N.json results/quant/q1a_$N.safetensors"
done
wait_bg
BK="weights=q1v_a18_k1,kernels=best,schedule=euler1,depth=skip:2"
CS="weights=q1v_a18_s3,kernels=best,depth=skip:3,head=t1c_k2"
[[ -f results/quant/q1v_a18_k1.json ]] && run_bg 60m r1_dev_a18_k1 python scripts/r1_sample.py \
  --model checkpoints/a18_k1 --data $DEV --configs "$BK" --out-dir results/r1_dev_a18_k1
[[ -f results/quant/q1v_a18_s3.json ]] && run_bg 60m r1_dev_a18_s3 python scripts/r1_sample.py \
  --model checkpoints/a18_s3 --data $DEV --configs "$CS" --out-dir results/r1_dev_a18_s3
wait_bg
for N in a18_k1 a18_s3; do
  ls results/r1_dev_$N/cand__*.npz > /dev/null 2>&1 || continue
  run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
done
CAND_DEV=$(ls results/r1_dev_a18_k1/cand__*.npz 2>/dev/null | head -1)
NULL_DEV=$(ls results/r1_dev/null__lossless__*.npz | head -1)
if [[ -n $CAND_DEV && ! -f checkpoints/a18_k1b/config.json ]]; then
  RUN_GPU=cpu run 30m bias_a18_k1 python scripts/bias_correct.py --model checkpoints/a18_k1 --out checkpoints/a18_k1b \
    --cand "$CAND_DEV" --null "$NULL_DEV"
fi
[[ -f checkpoints/a18_k1b/config.json ]] || { echo "no bias-corrected checkpoint"; finish a18; exit 1; }
run 120m r1_dev_a18_k1b python scripts/r1_sample.py --model checkpoints/a18_k1b --data $DEV \
  --configs "$BK;$BK,noise=0.98,noisekeep=7" --out-dir results/r1_dev_a18_k1b
run 30m score_dev_a18_k1b env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a18_k1b
G=$(python3 -I bench/pick_noise.py results/r1_dev_a18_k1b/scored/table.json)
PICK=$BK
[[ -n $G ]] && PICK="$BK,noise=$G,noisekeep=7"
echo "picked on dev: $PICK"
A17="weights=$Q,kernels=best,depth=skip:2,head=a17_h"
run 40m ladder_a18 bash -c "python bench/ladder.py --model $BASE --baseline-iters 0 --iters 1000 --rungs 'A17:$A17' \
  --out results/ladder_a18_a17.json && python bench/ladder.py --model checkpoints/a18_k1b --baseline-iters 0 \
  --iters 1000 --rungs 'K1:$PICK' --out results/ladder_a18_k1.json"
finish a18
