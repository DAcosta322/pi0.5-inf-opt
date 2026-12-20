#!/usr/bin/env bash
# The held-out sets test7 and test8 (plan of 2026-12-19, fix 7; bench/test6_job.sh generalised): data/droid101_<set>.npz, 8 episodes from each
# of 16 DROID 1.0.1 shards that no other split uses (checked below against the training sets and every data/droid101_*.npz on the volume),
# with the frames 1 and 7 steps before each and the states before (prev, prev7, hist). Pass rules: results/REPORT.md ("Rules written before
# the data", 2026-12-19, and its amendment of 13:05: the jump and paste arms on all 512 frames); built only after every setting is frozen on
# dev, and each set scored once.
#   scripts/modal_jobs.sh submit <set> bash bench/heldout_job.sh <test7|test8> prep
#       fetch; the original model's reference and null samples (R1's clean and perturbed frames, and the 512-frame paste set); A17's; A17
#       scored (its pass rule), and the null and A17 against the paste set's reference (descriptive: results/check/<set>_paste_gate_*.json)
#   scripts/modal_jobs.sh submit <set>_pick bash bench/heldout_job.sh <test7|test8> pick <run> [scorer options, e.g. --scene-stats top8
#       --scene-limits 0.21] -- [options of scripts/r1_sample_derivative_lane.py]
#       the opt-in's lane samples (both changed, only the newest changed, jump, paste) and its one score with the frozen rules
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
TAIL_LINES=30
. bench/job_common.sh   # run, run_bg, wait_bg, run_shards, finish
. bench/kernel_flags.sh
SET="${1:?test7 or test8}"
case "$SET" in  # fixed on 2026-12-19 before either set existed: 48 + 128k and 80 + 128k, moved up past used shards
  test7) PARTS=(48,176,304,432 560,688,816,944 1073,1200,1329,1456 1586,1712,1840,1968) ;;
  test8) PARTS=(80,209,336,465 592,722,848,976 1104,1232,1360,1488 1616,1744,1872,2000) ;;
  *) echo "unknown set $SET"; exit 2 ;;
esac
T=data/droid101_$SET.npz
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"
FULL="weights=q1v,kernels=best,schedule=euler10"
case "${2:?prep or pick}" in
  prep)
    [[ -d data/droid_train && -d data/droid_train2 ]] || { echo "no training sets here to check against"; exit 1; }
    python3 -I - "${PARTS[*]}" "$T" <<'EOF' || exit 1
import glob, re, sys
import numpy as np
mine = [int(s) for s in sys.argv[1].replace(" ", ",").split(",")]
train = {int(p[-9:-4]) for d in ("data/droid_train", "data/droid_train2") for p in glob.glob(f"{d}/[0-9][0-9][0-9][0-9][0-9].npz")}
used = {}
for f in sorted(glob.glob("data/droid101_*.npz")):
    if re.search(r"_(prev\d*|hist|part\d+|t6_part\d+)\.npz$", f) or "_part" in f:
        continue
    try:
        src = np.load(f)["source"]
    except Exception:
        continue
    for s in src:
        m = re.search(r"tfrecord-(\d+)-of", str(s))
        if m:
            used.setdefault(int(m.group(1)), set()).add(f)
bad = {s: "training" for s in mine if s in train}
own = sys.argv[2]  # this set's own merged file, from an earlier partial run of this step: not a conflict
bad.update({s: sorted(used[s] - {own}) for s in mine if s in used and used[s] - {own}})
print(f"{len(mine)} shards; checked against {len(train)} training shards and {len(used)} shards of {len({f for v in used.values() for f in v})} sets")
if len(set(mine)) != 16 or bad:
    sys.exit(f"shards in use: {bad}")
EOF
    if [[ ! -f $T ]]; then
      for i in 0 1 2 3; do
        [[ -f data/droid101_${SET}_part$i.npz ]] && continue
        RUN_GPU=cpu run_bg 120m fetch_${SET}_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 --shards "${PARTS[$i]}" \
          --per-episode 4 --raw data/droid_101_raw_${SET}_$i --out data/droid101_${SET}_part$i.npz --delete-raw
      done
      wait_bg
      RUN_GPU=cpu run 30m merge_$SET python3 -I scripts/merge_frames.py --per-shard 8 --out $T \
        --inputs data/droid101_${SET}_part0.npz,data/droid101_${SET}_part1.npz,data/droid101_${SET}_part2.npz,data/droid101_${SET}_part3.npz
    fi
    [[ -f $T ]] || { finish "$SET"; exit 1; }
    RUN_GPU=cpu run 60m prev_$SET python scripts/fetch_droid_prev.py --sets $T --workers 8
    RUN_GPU=cpu run 60m prev7_$SET python scripts/fetch_droid_prev.py --sets $T --workers 8 --lag 7
    RUN_GPU=cpu run 60m hist_$SET python scripts/fetch_droid_hist.py --sets $T --workers 8
    export RUN_GPU=rtx
    run_bg 120m r1${SET}_ref python scripts/r1_sample.py --data $T --arms ref --out-dir results/r1_$SET
    run_bg 120m r1${SET}_null python scripts/r1_sample.py --data $T --arms null --out-dir results/r1_$SET
    run_bg 120m r1${SET}_a17 python scripts/r1_sample.py --model checkpoints/a14_s2 --data $T --configs "$A17" --out-dir results/r1_${SET}_a17
    P512=(--kinds paste --no-clean --per-kind 512 --stride 1)
    run_bg 90m r1${SET}_pref python scripts/r1_sample.py --data $T --arms ref "${P512[@]}" --out-dir results/r1_${SET}_paste
    run_bg 90m r1${SET}_pnull python scripts/r1_sample.py --data $T --arms null "${P512[@]}" --out-dir results/r1_${SET}_paste
    run_bg 90m r1${SET}_pa17 python scripts/r1_sample.py --model checkpoints/a14_s2 --data $T --configs "$A17" "${P512[@]}" \
      --out-dir results/r1_${SET}_paste_a17
    wait_bg
    unset RUN_GPU
    mkdir -p results/check
    RUN_GPU=cpu run 30m score_${SET}_a17 env R1_REF_DIR=results/r1_$SET bash bench/score_r1_dir.sh results/r1_${SET}_a17
    PREF=$(ls results/r1_${SET}_paste/ref__*.npz | head -n 1) PNULL=$(ls results/r1_${SET}_paste/null__*.npz | head -n 1)
    for c in null a17; do  # A17 with its own spread rule, as R1's tables judge a sampler head (--step-reduction; since 14:10)
      CAND=$([[ $c == null ]] && echo "$PNULL" || ls results/r1_${SET}_paste_a17/cand__*.npz | head -n 1)
      SR=$([[ $c == a17 ]] && echo --step-reduction)
      RUN_GPU=cpu run 30m ${SET}_paste_gate_$c env CUDA_VISIBLE_DEVICES= python scripts/dist_gate.py compare "$PREF" "$CAND" --null "$PNULL" \
        --frames-file $T $SR --out results/check/${SET}_paste_gate_$c.json
    done
    finish "$SET" ;;
  pick)
    N="${3:?run}"
    shift 3
    SCORE=()
    while [[ $# -gt 0 && $1 != -- ]]; do SCORE+=("$1"); shift; done
    [[ ${1:-} == -- ]] && shift
    [[ -f $T && -d results/r1_$SET && -d results/r1_${SET}_paste ]] || { echo "run prep first"; exit 1; }
    compgen -G "results/r1_${SET}_lane_*" >/dev/null && { echo "results/r1_${SET}_lane_* exists: the set is scored once"; exit 1; }
    RUN_GPU=rtx run_shards 8 240m r1_${SET}_lane_$N python scripts/r1_sample_derivative_lane.py --student checkpoints/$N --data $T \
      --arms bridge,news,jump,paste --scene-frames 512 --full-levers "$FULL" --out results/r1_${SET}_lane_$N "$@"
    FB=$(ls results/r1_${SET}_a17/cand__*.npz | head -n 1) PFB=$(ls results/r1_${SET}_paste_a17/cand__*.npz | head -n 1)
    RUN_GPU=cpu run 90m score_${SET}_lane_$N env CUDA_VISIBLE_DEVICES= python bench/derivative_lane_score.py results/r1_${SET}_lane_$N \
      --ref results/r1_$SET --fallback "$FB" --limits 1.85 --paste-ref results/r1_${SET}_paste --paste-fallback "$PFB" "${SCORE[@]}" \
      --json results/${SET}_lane_$N.json
    finish "${SET}_pick" ;;
esac
