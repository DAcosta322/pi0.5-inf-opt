#!/usr/bin/env bash
# a11 (2026-12-17): a8_k1 (one expert pass, LoRA r32 on the expert, depth=skip:1) trained on with augmented frames.
# a8_k1b (a8_k1 with its dev offset folded into the output bias, noise=0.98,noisekeep=7) passed the third test set's
# clean subset and failed the perturbed subset's shift row (joint 4: 0.053 against 0.05). a8_k1 learned from a cache of
# clean frames only. Here the teacher's targets come from each step's own frames (train_distill --targets online, for
# the endpoint objective since 2026-12-17), half of them augmented as openpi trains pi0.5 (--augment 0.5: exterior crop,
# resize and rotation; brightness, contrast and saturation on every camera). Otherwise a8_k1's recipe (one pass,
# 4 samples against the teacher's 8, energy weight 0.1), from a8_k1's adapters at lr 1e-4 for 110 minutes.
#   1. tests: the CPU suite
#   2. a fourth test set, fetched in the background: 8 episodes from each of 16 DROID 1.0.1 shards that no other split
#      uses (none in data/droid_train, data/droid_train2, dev, test, test2 or test3), merged into
#      data/droid101_test4.npz by scripts/merge_frames.py
#   3. a 2-step smoke run of the new target path on the RTX, then training on a B200
#   4. as for a8_k1b: the FP8 artifact q1v_a11_ak1 (distill_eval's calibration), the deployable arm on the dev frames,
#      the dev offset folded into the output bias (checkpoints/a11_ak1b, which reuses q1v_a11_ak1), its dev arms
#      unscaled and with noise=0.98,noisekeep=7, and bench/pick_noise.py's pick
#   5. on the fourth set: the lossless ref and null arms, H2, and the picked arm. Rule, fixed before any of these frames
#      is scored: the picked arm passes R1 only if it passes every row on both subsets of the fourth set, scored once.
#      H2 there checks the set, not the rule. The picked arm on the first three test sets is reported for information.
#   6. the picked arm's latency (bench/ladder.py)
#   scripts/modal_jobs.sh submit a11 bash bench/a11_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "a11 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
T=results/train N=a11_ak1
TR=data/droid_train,data/droid_train2
INIT=$T/a8_k1/adapter.pt
DEV=data/droid101_dev.npz T1=data/droid101_test.npz T2=data/droid101_test2.npz T3=data/droid101_test3.npz
T4=data/droid101_test4.npz
PARTS=(96,224,352,480 608,736,864,992 1120,1248,1376,1505 1632,1761,1889,2017)
RECIPE=(--mode lora --towers expert --rank 32 --skip 1 --objective endpoint --passes 1 --energy-weight 0.1
  --samples 4 --teacher-samples 8 --targets online --augment 0.5 --train "$TR" --init-adapter "$INIT")
RUN_GPU=cpu run 30m cpu_tests_a11 python -m pytest -q tests/test_cpu.py
if [[ ! -f $T4 ]]; then
  for i in 0 1 2 3; do
    [[ -f data/droid101_t4_part$i.npz ]] && continue
    RUN_GPU=cpu run_bg 120m fetch_t4_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 \
      --shards "${PARTS[$i]}" --per-episode 4 --raw data/droid_101_raw_t4_$i --out data/droid101_t4_part$i.npz \
      --delete-raw
  done
fi
if [[ ! -f checkpoints/$N/config.json ]]; then
  RUN_GPU=rtx run 25m smoke_$N python -m pi05_train.train_distill "${RECIPE[@]}" --steps 2 --batch 2 \
    --eval-frames 2 --eval-samples 2 --workers 2 --out $T/${N}_smoke
  if [[ " ${FAILED_STEPS[*]} " == *" smoke_$N "* ]]; then  # verdict (bench/job_common.sh) records failed steps
    echo "smoke run failed: no training"; wait_bg; finish a11; exit 1
  fi
  run 140m train_$N python -m pi05_train.train_distill "${RECIPE[@]}" --lr 1e-4 --max-minutes 110 \
    --eval-every 1000 --out $T/$N --export checkpoints/$N
fi
[[ -f checkpoints/$N/config.json ]] || { echo "no checkpoint"; wait_bg; finish a11; exit 1; }
if [[ ! -f results/quant/q1v_$N.json ]]; then  # as distill_eval (bench/distill_common.sh), without its R1 arms
  run 40m calib_$N python scripts/calibrate_quant.py --model checkpoints/$N --recipes q1a --suffix "_$N" \
    --calib-lossy schedule=euler1 --out "results/calib_$N.json"
  run 20m derive_$N env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base "q1a_$N" \
    --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name "q1v_$N"
  [[ -f results/quant/q1v_$N.json ]] && rm -f "results/quant/q1a_$N.json" "results/quant/q1a_$N.safetensors"
fi
[[ -f results/quant/q1v_$N.json ]] || { echo "no FP8 artifact"; wait_bg; finish a11; exit 1; }
B="weights=q1v_$N,kernels=best,schedule=euler1,depth=skip:1"
run 60m r1_dev_$N python scripts/r1_sample.py --model checkpoints/$N --data $DEV --configs "$B" \
  --out-dir results/r1_dev_$N
run 30m score_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_$N
CAND_DEV=$(ls results/r1_dev_$N/cand__*.npz | head -1)
NULL_DEV=$(ls results/r1_dev/null__lossless__*.npz | head -1)
if [[ ! -f checkpoints/${N}b/config.json ]]; then
  RUN_GPU=cpu run 30m bias_$N python scripts/bias_correct.py --model checkpoints/$N --out checkpoints/${N}b \
    --cand "$CAND_DEV" --null "$NULL_DEV"
fi
[[ -f checkpoints/${N}b/config.json ]] || { echo "no bias-corrected checkpoint"; wait_bg; finish a11; exit 1; }
run 120m r1_dev_${N}b python scripts/r1_sample.py --model checkpoints/${N}b --data $DEV \
  --configs "$B;$B,noise=0.98,noisekeep=7" --out-dir results/r1_dev_${N}b
run 30m score_dev_${N}b env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_${N}b
G=$(python3 -I bench/pick_noise.py results/r1_dev_${N}b/scored/table.json)
PICK=$B
[[ -n $G ]] && PICK="$B,noise=$G,noisekeep=7"
echo "picked on dev: $PICK"
wait_bg
if [[ ! -f $T4 ]]; then
  RUN_GPU=cpu run 30m merge_t4 python3 -I scripts/merge_frames.py --per-shard 8 --out $T4 \
    --inputs data/droid101_t4_part0.npz,data/droid101_t4_part1.npz,data/droid101_t4_part2.npz,data/droid101_t4_part3.npz
fi
[[ -f $T4 ]] || { finish a11; exit 1; }
run_bg 120m r1t4_ref python scripts/r1_sample.py --data $T4 --arms ref --out-dir results/r1_test4
run_bg 120m r1t4_null python scripts/r1_sample.py --data $T4 --arms null --out-dir results/r1_test4
run_bg 120m r1t4_h2 python scripts/r1_sample.py --data $T4 --configs "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2" \
  --out-dir results/r1_test4_h2
run_bg 120m r1t4_$N python scripts/r1_sample.py --model checkpoints/${N}b --data $T4 --configs "$PICK" \
  --out-dir results/r1_test4_${N}b
run_bg 120m r1t1_$N python scripts/r1_sample.py --model checkpoints/${N}b --data $T1 --configs "$PICK" \
  --out-dir results/r1_${N}b
run_bg 120m r1t2_$N python scripts/r1_sample.py --model checkpoints/${N}b --data $T2 --configs "$PICK" \
  --out-dir results/r1_test2_${N}b
run_bg 120m r1t3_$N python scripts/r1_sample.py --model checkpoints/${N}b --data $T3 --configs "$PICK" \
  --out-dir results/r1_test3_${N}b
wait_bg
run 30m score_t4_h2 env R1_REF_DIR=results/r1_test4 bash bench/score_r1_dir.sh results/r1_test4_h2
run 30m score_t4_$N env R1_REF_DIR=results/r1_test4 bash bench/score_r1_dir.sh results/r1_test4_${N}b
run 30m score_t1_$N bash bench/score_r1_dir.sh results/r1_${N}b
run 30m score_t2_$N env R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh results/r1_test2_${N}b
run 30m score_t3_$N env R1_REF_DIR=results/r1_test3 bash bench/score_r1_dir.sh results/r1_test3_${N}b
run 30m ladder_$N python bench/ladder.py --model checkpoints/${N}b --baseline-iters 0 --rungs "K1:$PICK" \
  --out results/ladder_${N}b.json
finish a11
