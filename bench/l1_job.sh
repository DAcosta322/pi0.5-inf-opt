#!/usr/bin/env bash
# The LIBERO twin of the student s1: closed-loop evidence for a student. pi05_libero distilled into s1's shape on
# rollouts of the lossless policy, then run in closed loop against job 1468's lossless reference arm.
#  1. collect: the lossless fast lane drives 40 tasks x 50 trials from random initial placements, never LIBERO's fixed
#     initial states (the evaluation's), recording every request's observation as JPEG (bench/libero_job.sh collect);
#     scripts/libero_train_shards.py packs them into data/libero_train
#  2. teacher cache with pi05_libero (8 noises, openpi's 10 steps): data/teacher_cache/libero_s8
#  3. l1: --mode student with s1's layers (Gemma and expert 0,1,5,6,10,14,16,17; SigLIP 0,1,2,7,10,13,22,24,25,26),
#     tokens=pool2, K/V and token terms 0.1, lr 1e-4; its eval compares with pi05_libero on data/libero_frames.npz
#     (R1's energy coefficient, as s1's log does on DROID)
#  4. FP8 artifact q1v_l1 calibrated on LIBERO frames, as q1v_libero
#  5. closed loop, 2,000 episodes per arm, paired with results/r2_libero/ref (seed base 0, the fixed initial states):
#     l1 in bf16 with openpi's 10 steps (tokens=pool2), and l1 deployable (C4's schedule, q1v_l1, kernels=best);
#     bench/libero/ni_libero.py at the 2-point margin -> results/libero_l1/<arm>.json
# Its latency is s1's (same shapes; job s1's ladder).
#   scripts/gpu_submit.sh --time 12:00:00 --name l1 --after <s1 job> bash bench/l1_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/libero_l1
LOG=results/logs
echo "l1 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
LCK=checkpoints/pi05_libero_vllm
TR=data/libero_train
TC=data/teacher_cache/libero_s8
COLLECT=results/r2_libero_collect
complete() { python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' \
  "$1/meta.json" 2> /dev/null; }
label() { printf '%s' "$1" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+'; }

# 1. training frames (a rerun resumes: the driver skips finished episodes, the packer deletes packed ones)
if [[ ! -f $TR/done ]]; then
  # smoke: two random placements of one task must be recorded as JPEG and differ from each other (identical
  # placements render identical frames); their distance to the fixed initial states' first frames is logged
  rm -rf results/r2_libero_collect_smoke
  run 20m libero_collect_smoke env OUT_ROOT="$ROOT/results/r2_libero_collect_smoke" bash bench/libero_job.sh \
    collect --suites libero_spatial --tasks 0 --trials 2 --block 1 --workers 2
  run 5m collect_check python -I - <<'PY'
import glob, io
import numpy as np
from PIL import Image

def first(f):
    z = np.load(f)
    assert "image_jpeg" in z.files and str(z["init"]) == "random", f
    off = z["image_off"]
    return np.asarray(Image.open(io.BytesIO(z["image_jpeg"][off[0]:off[1]].tobytes())).convert("RGB")).astype(float)

eps = sorted(glob.glob("results/r2_libero_collect_smoke/collect/frames/*.npz"))
assert len(eps) == 2, eps
a, b = first(eps[0]), first(eps[1])
fixed = [np.load(f)["image"][0].astype(float) for f in sorted(glob.glob("results/r2_libero/ref/frames/libero_spatial_t0_trial*_s0.npz"))]
print("frames per episode", [len(np.load(f)["chunk"]) for f in eps])
print("mean abs difference between the two random placements", round(float(np.abs(a - b).mean()), 2))
print("to the fixed initial states' first frames", [round(float(np.abs(x - r).mean()), 2) for x in (a, b) for r in fixed])
assert np.abs(a - b).mean() > 0.5, "the two random placements look identical"
print("[status] ok")
PY
  grep -q '^\[status\] ok' $LOG/collect_check.log || { FAILED_STEPS+=(collect_smoke); finish l1; exit 1; }
  run 150m libero_collect env OUT_ROOT="$ROOT/$COLLECT" bash bench/libero_job.sh collect
  run 30m libero_shards python -I scripts/libero_train_shards.py "$COLLECT/collect/frames" --out $TR --delete
  ls $TR/*.npz > /dev/null 2>&1 && touch $TR/done
fi
[[ -f $TR/done ]] || { FAILED_STEPS+=(no_frames); finish l1; exit 1; }

# 2. teacher cache
complete $TC || run 90m tcache_libero python -m pi05_train.teacher_cache --model $LCK --train $TR --out $TC

# 3. the student
run 430m train_l1 python -m pi05_train.train_distill --mode student --model $LCK \
  --keep-text 0,1,5,6,10,14,16,17 --keep-vit 0,1,2,7,10,13,22,24,25,26 --tokens pool2 --kv-weight 0.1 \
  --tok-weight 0.1 --lr 1e-4 --train $TR --teacher-cache $TC --dev data/libero_frames.npz --max-minutes 400 \
  --eval-every 3000 --out $T/l1 --export checkpoints/l1

# 4. its FP8 artifact, calibrated on LIBERO frames
. bench/kernel_flags.sh
if [[ -f checkpoints/l1/config.json && ! -f results/quant/q1v_l1.json ]]; then
  run 60m calib_l1 python scripts/calibrate_quant.py --model checkpoints/l1 --source libero \
    --data data/libero_frames.npz --calib-trials 0,2 --calib-lossy tokens=pool2 --recipes q1a --suffix _l1 \
    --out results/calib_l1.json
  run 20m derive_l1 env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base q1a_l1 \
    --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name q1v_l1
  [[ -f results/quant/q1v_l1.json ]] && rm -f results/quant/q1a_l1.json results/quant/q1a_l1.safetensors
fi

# 5. closed loop against the lossless reference (same initial states and request seeds)
if [[ -f checkpoints/l1/config.json ]]; then
  ARMS=("tokens=pool2")
  [[ -f results/quant/q1v_l1.json ]] && ARMS+=("schedule=warp4s070,tokens=pool2,weights=q1v_l1,kernels=best,noise=1.03")
  run 300m libero_l1 env MODEL="$ROOT/checkpoints/l1" OUT_ROOT="$ROOT/results/r2_libero_l1" \
    bash bench/libero_job.sh "$(IFS=';'; echo "${ARMS[*]}")"
  for arm in "${ARMS[@]}"; do
    lab="$(label "$arm")"
    run 10m "ni_l1_${lab:0:40}" python bench/libero/ni_libero.py results/r2_libero/ref "results/r2_libero_l1/$lab" \
      --out "results/libero_l1/$lab.json"
  done
fi
finish l1
