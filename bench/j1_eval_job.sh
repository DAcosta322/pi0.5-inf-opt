#!/usr/bin/env bash
# Phase 3 (Jetson/RTX 4-bit plan): fresh held-out DROID test9 (16 shards disjoint from train/dev/test1..test8),
# one-shot scoring of the frozen production candidates (H=8 formal + H=15 diagnostic), and co-located GPU contention
# + end-to-end WebSocket serving benchmarks across L4 (Thor BW proxy), L40S, and RTX PRO 6000.
#
#   scripts/modal_jobs.sh submit test9_prep bash bench/j1_eval_job.sh prep
#   scripts/modal_jobs.sh submit test9_eval bash bench/j1_eval_job.sh eval "<edge_w4a8_spec>" "<edge_nvfp4_spec>"
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/j1_eval
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh

T=data/droid101_test9.npz
PARTS=(112,240,368,496 624,752,880,1008 1136,1264,1392,1520 1648,1776,1904,2032)
M=checkpoints/a14_s2
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h,head_dtype=bf16"

case "${1:?prep or eval}" in
  prep)
    [[ -d data/droid_train && -d data/droid_train2 ]] || { echo "missing training dirs for conflict check"; exit 1; }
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
own = sys.argv[2]
bad.update({s: sorted(used[s] - {own}) for s in mine if s in used and used[s] - {own}})
print(f"test9: {len(mine)} shards checked against {len(train)} train + {len(used)} existing split shards")
if len(set(mine)) != 16 or bad:
    sys.exit(f"shards in use: {bad}")
EOF
    if [[ ! -f $T ]]; then
      for i in 0 1 2 3; do
        [[ -f data/droid101_test9_part$i.npz ]] && continue
        RUN_GPU=cpu run_bg 120m fetch_test9_$i python3 -I scripts/fetch_droid_frames.py --dataset droid_101 \
          --shards "${PARTS[$i]}" --per-episode 4 --raw data/droid_101_raw_test9_$i \
          --out data/droid101_test9_part$i.npz --delete-raw
      done
      wait_bg
      RUN_GPU=cpu run 30m merge_test9 python3 -I scripts/merge_frames.py --per-shard 8 --out "$T" \
        --inputs data/droid101_test9_part0.npz,data/droid101_test9_part1.npz,data/droid101_test9_part2.npz,data/droid101_test9_part3.npz
    fi
    [[ -f $T ]] || { finish test9_prep; exit 1; }
    # Lossless reference & null from original model on test9
    RUN_GPU=rtx run_bg 90m r1_test9_ref  python scripts/r1_sample.py --data "$T" --arms ref  --out-dir results/r1_test9
    RUN_GPU=rtx run_bg 90m r1_test9_null python scripts/r1_sample.py --data "$T" --arms null --out-dir results/r1_test9
    wait_bg
    finish test9_prep ;;

  eval)
    W4_SPEC="${2:?frozen W4A8 LossyConfig spec}"
    NV_SPEC="${3:-}"
    W4_MODEL="${W4_MODEL:-$M}"
    NV_MODEL="${NV_MODEL:-$M}"
    [[ -f $T && -d results/r1_test9 ]] || { echo "run prep first"; exit 1; }
    compgen -G "results/r1_test9_j1/cand__*.npz" >/dev/null && { echo "results/r1_test9_j1 already scored: test9 is scored ONCE"; exit 1; }

    # 1. One-shot test9 R1 sampling (EdgeEngine, per-arm model checkpoint)
    RUN_GPU=rtx run_bg 90m r1_test9_j1 bash -c "
      set -e
      python scripts/r1_sample.py --engine edge --model '$M' --data '$T' --configs '$A17' --out-dir results/r1_test9_j1
      python scripts/r1_sample.py --engine edge --model '$W4_MODEL' --data '$T' --configs '$W4_SPEC' --out-dir results/r1_test9_j1
      ${NV_SPEC:+python scripts/r1_sample.py --engine edge --model '$NV_MODEL' --data '$T' --configs '$NV_SPEC' --out-dir results/r1_test9_j1}
    "

    # 2. Standalone EdgeEngine latency + co-located competing GPU workload contention (0%, 20%, 40% at 15 Hz)
    #    + end-to-end WebSocket serving benchmarks across L4 (Thor BW proxy), L40S, and RTX PRO 6000.
    RUN_GPU=l4 run_bg 45m cont_l4 bash -c "
      set -e
      python bench/edge_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --iters 200 --pace-hz 15 --pace-iters 150 --out results/j1_eval/bench_l4_w4a8s3.json
      python bench/contention_bench.py --model '$M' --lossy '$A17' --loads 0.0,0.2,0.4 --iters 150 --out results/j1_eval/contention_l4_a17.json
      python bench/contention_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --loads 0.0,0.2,0.4 --iters 150 --out results/j1_eval/contention_l4_w4a8.json
      python bench/serve_e2e.py edge --model '$W4_MODEL' --lossy '$W4_SPEC' --latency-frames 150 --out results/j1_eval/e2e_l4_w4a8.json
    "
    RUN_GPU=l40s run_bg 45m cont_l40s bash -c "
      set -e
      python bench/edge_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --iters 200 --pace-hz 15 --pace-iters 150 --out results/j1_eval/bench_l40s_w4a8s3.json
      python bench/contention_bench.py --model '$M' --lossy '$A17' --loads 0.0,0.2,0.4 --iters 150 --out results/j1_eval/contention_l40s_a17.json
      python bench/contention_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --loads 0.0,0.2,0.4 --iters 150 --out results/j1_eval/contention_l40s_w4a8.json
      python bench/serve_e2e.py edge --model '$W4_MODEL' --lossy '$W4_SPEC' --latency-frames 150 --out results/j1_eval/e2e_l40s_w4a8.json
    "
    RUN_GPU=rtx run_bg 45m cont_rtx bash -c "
      set -e
      python bench/edge_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --iters 200 --pace-hz 15 --pace-iters 150 --out results/j1_eval/bench_rtx_w4a8s3.json
      python bench/contention_bench.py --model '$M' --lossy '$A17' --loads 0.0,0.2,0.4 --iters 200 --out results/j1_eval/contention_rtx_a17.json
      python bench/contention_bench.py --model '$W4_MODEL' --lossy '$W4_SPEC' --loads 0.0,0.2,0.4 --iters 200 --out results/j1_eval/contention_rtx_w4a8.json
      ${NV_SPEC:+python bench/contention_bench.py --model '$NV_MODEL' --lossy '$NV_SPEC' --loads 0.0,0.2,0.4 --iters 200 --out results/j1_eval/contention_rtx_nvfp4.json}
      python bench/serve_e2e.py edge --model '$M' --lossy '$A17' --latency-frames 200 --out results/j1_eval/e2e_rtx_a17.json
      python bench/serve_e2e.py edge --model '$W4_MODEL' --lossy '$W4_SPEC' --latency-frames 200 --out results/j1_eval/e2e_rtx_w4a8.json
    "
    wait_bg

    # 3. Score test9 once (H=8 formal + H=15 diagnostic)
    RUN_GPU=cpu run 30m score_test9_j1 env R1_REF_DIR=results/r1_test9 bash bench/score_r1_dir.sh results/r1_test9_j1
    finish test9_eval ;;
esac
