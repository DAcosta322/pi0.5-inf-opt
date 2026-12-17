#!/usr/bin/env bash
# a8_k1 with its systematic action offset removed, judged on a third R1 test set (2026-12-16).
# a8_k1 (one pass, LoRA on the expert, corrected energy loss; 8.16 ms) passes R1's energy and spread rows but shifts
# some joints' means with the same sign on every frame set scored so far (dev, test, second test set): joint 7 by +0.02
# to +0.05 seed-std units, joint 5 by about -0.015. A noise fit passed R1's test frames and failed the second set's clean
# shift (0.061) and out-of-cloud (+3.24) rows; mean offsets also made up about a third of its out-of-cloud excess.
#   1. tests: the CPU suite
#   2. a third test set, fetched in the background: 8 episodes from each of 16 DROID 1.0.1 shards no other split uses
#      (scripts/merge_frames.py), so R1's 128 episodes come from 16 shards instead of 3-4
#   3. scripts/bias_correct.py folds the mean (a8_k1 - null) joint offset on the dev frames into the expert's output
#      bias: checkpoints/a8_k1b, which reuses the FP8 artifact q1v_a8_k1 (only the bias differs)
#   4. a8_k1b's deployable arm on the dev frames, unscaled and with noise=0.98,noisekeep=7; bench/pick_noise.py's rule
#      picks one (the dev shift is in-sample here, so it checks the sign, not the generalisation)
#   5. on the third set: the lossless ref and null arms, H2, and the picked arm. Rule, fixed before any of these frames
#      is scored: the picked arm passes R1 only if it passes every row on both subsets of the third set, scored once.
#      The same arm on the first and second test sets is reported alongside (both have scored other variants of it).
# Rerun as a8b2 (2026-12-16): in a8b the dev scoring and the merge ran in containers that did not yet see the files
# their previous steps had written (scripts/modal_app.py now reloads the volume in every step), so no third-set frame
# was scored and the dev pick saw one arm. Steps whose outputs exist are skipped.
#   scripts/modal_jobs.sh submit a8b2 bash bench/a8b_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a8b job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz T1=data/droid101_test.npz T2=data/droid101_test2.npz T3=data/droid101_test3.npz
PARTS=(64,192,320,448 576,704,832,960 1088,1216,1344,1472 1600,1728,1857,1984)
RUN_GPU=cpu run 30m cpu_tests_a8b python -m pytest -q tests/test_cpu.py
if [[ ! -f $T3 ]]; then
  for i in 0 1 2 3; do
    [[ -f data/droid101_t3_part$i.npz ]] && continue
    RUN_GPU=cpu run_bg 120m fetch_t3_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 \
      --shards "${PARTS[$i]}" --per-episode 4 --raw data/droid_101_raw_t3_$i --out data/droid101_t3_part$i.npz \
      --delete-raw
  done
fi
CAND_DEV=$(ls results/r1_dev_a8_k1/cand__schedule=euler1+weights=q1v_a8_k1+kernels=best+depth=skip_1__*.npz | head -1)
NULL_DEV=$(ls results/r1_dev/null__lossless__*.npz | head -1)
if [[ ! -f checkpoints/a8_k1b/config.json ]]; then
  RUN_GPU=cpu run 30m bias_a8_k1 python scripts/bias_correct.py --model checkpoints/a8_k1 --out checkpoints/a8_k1b \
    --cand "$CAND_DEV" --null "$NULL_DEV"
fi
B="weights=q1v_a8_k1,kernels=best,schedule=euler1,depth=skip:1"
run 120m r1_dev_a8k1b python scripts/r1_sample.py --model checkpoints/a8_k1b --data $DEV \
  --configs "$B;$B,noise=0.98,noisekeep=7" --out-dir results/r1_dev_a8_k1b
run 30m score_dev_a8k1b env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a8_k1b
G=$(python3 -I bench/pick_noise.py results/r1_dev_a8_k1b/scored/table.json)
PICK=$B
[[ -n $G ]] && PICK="$B,noise=$G,noisekeep=7"
echo "picked on dev: $PICK"
wait_bg
if [[ ! -f $T3 ]]; then
  RUN_GPU=cpu run 30m merge_t3 python3 -I scripts/merge_frames.py --per-shard 8 --out $T3 \
    --inputs data/droid101_t3_part0.npz,data/droid101_t3_part1.npz,data/droid101_t3_part2.npz,data/droid101_t3_part3.npz
fi
[[ -f $T3 ]] || { finish a8b; exit 1; }
run_bg 120m r1t3_ref python scripts/r1_sample.py --data $T3 --arms ref --out-dir results/r1_test3
run_bg 120m r1t3_null python scripts/r1_sample.py --data $T3 --arms null --out-dir results/r1_test3
run_bg 120m r1t3_h2 python scripts/r1_sample.py --data $T3 --configs "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2" \
  --out-dir results/r1_test3_h2
run_bg 120m r1t3_a8k1b python scripts/r1_sample.py --model checkpoints/a8_k1b --data $T3 --configs "$PICK" \
  --out-dir results/r1_test3_a8_k1b
run_bg 120m r1t1_a8k1b python scripts/r1_sample.py --model checkpoints/a8_k1b --data $T1 --configs "$PICK" \
  --out-dir results/r1_a8_k1b
run_bg 120m r1t2_a8k1b python scripts/r1_sample.py --model checkpoints/a8_k1b --data $T2 --configs "$PICK" \
  --out-dir results/r1_test2_a8_k1b
wait_bg
run 30m score_t3_h2 env R1_REF_DIR=results/r1_test3 bash bench/score_r1_dir.sh results/r1_test3_h2
run 30m score_t3_a8k1b env R1_REF_DIR=results/r1_test3 bash bench/score_r1_dir.sh results/r1_test3_a8_k1b
run 30m score_t1_a8k1b bash bench/score_r1_dir.sh results/r1_a8_k1b
run 30m score_t2_a8k1b env R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh results/r1_test2_a8_k1b
finish a8b
