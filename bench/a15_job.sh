#!/usr/bin/env bash
# Confirmation of the strict 5 ms plan (2026-12-17) on a fifth test set, data/droid101_test5.npz: 8 episodes from each of
# 16 DROID 1.0.1 shards that no other split uses (checked against data/droid_train and data/droid_train2 on the volume,
# dev/test 0, 256, ..., 1792, test2, test3 and test4): 32, 160, 287, 416, 544, 672, 800, 928, 1056, 1184, 1312, 1440,
# 1568, 1696, 1824, 1952.
#   bash bench/a15_job.sh prep               fetch and merge the set; its lossless ref and null arms; H2
#   bash bench/a15_job.sh pick MODEL SPEC    the stack picked on the dev frames (one arm, MODEL a checkpoint directory),
#                                            scored once; its latency against H2's in the same job (bench/ladder.py).
#                                            PICK_ENV (e.g. PI05_VIT_FC2_PAD=1): environment of the pick's runs only
# Rule, fixed before any of these frames is scored: the picked arm passes R1 only if it passes every row on both subsets
# of the fifth set, scored once. H2 there checks the set, not the rule.
#   scripts/modal_jobs.sh submit a15 bash bench/a15_job.sh prep
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
PHASE=${1:?prep or pick}
echo "a15 job ($PHASE) on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
T5=data/droid101_test5.npz
H2="weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
PARTS=(32,160,287,416 544,672,800,928 1056,1184,1312,1440 1568,1696,1824,1952)
case $PHASE in
  prep)
    if [[ ! -f $T5 ]]; then
      for i in 0 1 2 3; do
        [[ -f data/droid101_t5_part$i.npz ]] && continue
        RUN_GPU=cpu run_bg 120m fetch_t5_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 \
          --shards "${PARTS[$i]}" --per-episode 4 --raw data/droid_101_raw_t5_$i --out data/droid101_t5_part$i.npz \
          --delete-raw
      done
      wait_bg
      RUN_GPU=cpu run 30m merge_t5 python3 -I scripts/merge_frames.py --per-shard 8 --out $T5 \
        --inputs data/droid101_t5_part0.npz,data/droid101_t5_part1.npz,data/droid101_t5_part2.npz,data/droid101_t5_part3.npz
    fi
    [[ -f $T5 ]] || { finish a15; exit 1; }
    run_bg 120m r1t5_ref python scripts/r1_sample.py --data $T5 --arms ref --out-dir results/r1_test5
    run_bg 120m r1t5_null python scripts/r1_sample.py --data $T5 --arms null --out-dir results/r1_test5
    run_bg 120m r1t5_h2 python scripts/r1_sample.py --data $T5 --configs "$H2" --out-dir results/r1_test5_h2
    wait_bg
    run 30m score_t5_h2 env R1_REF_DIR=results/r1_test5 bash bench/score_r1_dir.sh results/r1_test5_h2
    ;;
  pick)
    MODEL=${2:?checkpoint directory}
    SPEC=${3:?lever spec}
    N=$(basename "$MODEL")
    [[ -f $T5 && -d results/r1_test5 ]] || { echo "run the prep phase first"; finish a15; exit 1; }
    [[ -d results/r1_test5_pick ]] && { echo "results/r1_test5_pick exists: the set is scored once"; finish a15; exit 1; }
    echo "picked on dev: $MODEL $SPEC"
    PE=${PICK_ENV:-PI05_NONE=0}
    echo "pick environment: $PE"
    run 120m r1t5_pick env $PE python scripts/r1_sample.py --model "$MODEL" --data $T5 --configs "$SPEC" \
      --out-dir results/r1_test5_pick
    run 30m score_t5_pick env R1_REF_DIR=results/r1_test5 bash bench/score_r1_dir.sh results/r1_test5_pick
    # one container, so one GPU: H2 on the original model, then the pick on its own checkpoint
    run 45m ladder_t5_pick bash -c "python bench/ladder.py --baseline-iters 0 --rungs 'H2:$H2' \
      --out results/ladder_t5_h2.json && env $PE python bench/ladder.py --model '$MODEL' --baseline-iters 0 \
      --rungs 'PICK:$SPEC' --out results/ladder_t5_pick.json"
    ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
finish a15
