#!/usr/bin/env bash
# a1_pool's over-dispersion, corrected with the noise lever at a scale fitted on the dev split (2026-12-15).
# a1_pool (LoRA rank 32 on SigLIP, Gemma and the expert, 128 image tokens, depth=skip:1; job d1) missed R1 narrowly
# in bf16: clean e_mean bound 0.033 (limit 0.03), largest shift bound 0.051 (0.05), out-of-cloud excess 6.0 points
# (3) and spread 1.066 (0.95-1.05). Its training log's dev evaluation agrees (spread 1.08, energy coefficient 0.033).
# Samples 7-8% too dispersed suggest starting the flow from less noise (noise=<scale>; C4's noise=1.03 corrects its
# 4-step grid's narrowness the other way). The scale is fitted on the dev split, never on R1's test frames:
#  1. at once: R1's lossless ref and null arms on data/droid101_dev.npz (results/r1_dev, R1's frame selection and
#     seeds; a dev reference for later fits too), and a1_pool in bf16 there at noise 1 (as trained), 0.90, 0.92,
#     0.94 and 0.96
#  2. dev scores (bench/score_r1_dir.sh with R1_REF_DIR=results/r1_dev). The chosen scale has the lowest worst-subset
#     e_mean bound among the arms whose spread points are all within 0.95-1.05 (among all arms if none is)
#  3. that scale on R1's test frames in bf16 (results/r1_a1_pool_noise: job d2a scores results/r1_a1_pool meanwhile)
# The deployable arm (C4's schedule with q1v_a1_pool) needs job d2a's artifact and a fit of its own: a later job.
#   scripts/modal_jobs.sh submit a2 bash bench/a2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a2 job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
LEV="tokens=pool2,depth=skip:1"
run_bg 120m r1_dev_ref python scripts/r1_sample.py --data $DEV --arms ref --out-dir results/r1_dev
run_bg 120m r1_dev_null python scripts/r1_sample.py --data $DEV --arms null --out-dir results/r1_dev
run_bg 120m r1_dev_a1pool_1 python scripts/r1_sample.py --model checkpoints/a1_pool --data $DEV --configs "$LEV" \
  --out-dir results/r1_dev_a1_pool
for g in 0.9 0.92 0.94 0.96; do
  run_bg 120m "r1_dev_a1pool_$g" python scripts/r1_sample.py --model checkpoints/a1_pool --data $DEV \
    --configs "$LEV,noise=$g" --out-dir results/r1_dev_a1_pool
done
wait_bg
run 30m score_dev_a1pool env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a1_pool
BEST=$(python3 -I - results/r1_dev_a1_pool/scored/table.json <<'PY'
import json, re, sys
try:
    arms = json.load(open(sys.argv[1]))["arms"]
except (OSError, ValueError, KeyError) as e:
    print(f"no dev table: {e}", file=sys.stderr)
    raise SystemExit
rows = []
for name, a in arms.items():
    if "error" in a:
        continue
    m = re.search(r"noise=([0-9.]+)", name)
    subs = a["subsets"].values()
    e = max(s["rows"]["e_mean"]["bound"] for s in subs)
    spread = [s["rows"]["spread"]["point"] for s in subs]
    rows.append((m.group(1) if m else "1", e, all(0.95 <= x <= 1.05 for x in spread)))
    print(f"dev: noise {rows[-1][0]}: worst-subset e_mean bound {e:.4f}, spread points "
          f"{[round(x, 3) for x in spread]}", file=sys.stderr)
pool = [r for r in rows if r[2]] or rows
if pool:
    best = min(pool, key=lambda r: r[1])
    print("" if best[0] == "1" else best[0])
PY
)
echo "dev fit for a1_pool: noise=${BEST:-1 (no scale beats the trained sampler)}"
if [[ -n $BEST ]]; then
  run 90m r1_a1_pool_noise python scripts/r1_sample.py --model checkpoints/a1_pool --configs "$LEV,noise=$BEST" \
    --out-dir results/r1_a1_pool_noise
  run 30m score_a1_pool_noise bash bench/score_r1_dir.sh results/r1_a1_pool_noise
fi
finish a2
