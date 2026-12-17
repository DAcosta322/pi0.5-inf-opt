#!/usr/bin/env bash
# A sixth test set for the prepared track (2026-12-17; test3 was used up by f3): data/droid101_test6.npz, 8 episodes from each of 16 DROID 1.0.1
# shards that no other split uses (checked below against the training sets on the volume), and the frame 1/15 s before each. As bench/a15_job.sh.
#   scripts/modal_jobs.sh submit test6 bash bench/test6_job.sh prep       fetch; the original model's reference and null samples; H2's and A17's
#   scripts/modal_jobs.sh submit test6_pick bash bench/test6_job.sh pick <run> [options of scripts/r1_sample_derivative_lane.py]
# Rule: the run, its number of directions and both fallback limits are written into README.md before `pick` is submitted, and the set is scored once.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, run_shards, finish
. bench/kernel_flags.sh
T=data/droid101_test6.npz
H2="weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"  # on checkpoints/a14_s2: the fallback (REPORT.md, rule for i7)
PARTS=(16,144,272,400 528,656,784,912 1040,1168,1296,1424 1552,1680,1808,1937)
case "${1:?prep or pick}" in
  prep)
    for s in $(tr ',' ' ' <<<"${PARTS[*]}"); do
      f=$(printf '%05d.npz' "$s")
      [[ ! -e data/droid_train/$f && ! -e data/droid_train2/$f ]] || { echo "shard $s is a training shard"; exit 1; }
    done
    [[ -d data/droid_train && -d data/droid_train2 ]] || { echo "no training sets here to check against"; exit 1; }
    if [[ ! -f $T ]]; then
      for i in 0 1 2 3; do
        [[ -f data/droid101_t6_part$i.npz ]] && continue
        RUN_GPU=cpu run_bg 120m fetch_t6_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 --shards "${PARTS[$i]}" --per-episode 4 \
          --raw data/droid_101_raw_t6_$i --out data/droid101_t6_part$i.npz --delete-raw
      done
      wait_bg
      RUN_GPU=cpu run 30m merge_t6 python3 -I scripts/merge_frames.py --per-shard 8 --out $T \
        --inputs data/droid101_t6_part0.npz,data/droid101_t6_part1.npz,data/droid101_t6_part2.npz,data/droid101_t6_part3.npz
    fi
    [[ -f $T ]] || { finish test6; exit 1; }
    RUN_GPU=cpu run 60m prev_t6 python scripts/fetch_droid_prev.py --sets $T --workers 8
    RUN_GPU=cpu run 60m hist_t6 python scripts/fetch_droid_hist.py --sets $T --workers 8
    export RUN_GPU=rtx
    run_bg 120m r1t6_ref python scripts/r1_sample.py --data $T --arms ref --out-dir results/r1_test6
    run_bg 120m r1t6_null python scripts/r1_sample.py --data $T --arms null --out-dir results/r1_test6
    run_bg 120m r1t6_h2 python scripts/r1_sample.py --data $T --configs "$H2" --out-dir results/r1_test6_h2
    run_bg 120m r1t6_a17 python scripts/r1_sample.py --model checkpoints/a14_s2 --data $T --configs "$A17" --out-dir results/r1_test6_a17
    wait_bg
    RUN_GPU=cpu run 30m score_t6_h2 env R1_REF_DIR=results/r1_test6 bash bench/score_r1_dir.sh results/r1_test6_h2
    RUN_GPU=cpu run 30m score_t6_a17 env R1_REF_DIR=results/r1_test6 bash bench/score_r1_dir.sh results/r1_test6_a17
    finish test6 ;;
  pick)
    N="${2:?run}"
    shift 2
    [[ -f $T && -d results/r1_test6 ]] || { echo "run prep first"; exit 1; }
    compgen -G "results/r1_test6_lane_*" >/dev/null && { echo "results/r1_test6_lane_* exists: the set is scored once"; exit 1; }
    RUN_GPU=rtx run_shards 3 170m r1_test6_lane_$N python scripts/r1_sample_derivative_lane.py --student checkpoints/$N --data $T \
      --out results/r1_test6_lane_$N "$@"
    finish test6_pick ;;
esac
