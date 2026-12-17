#!/usr/bin/env bash
# Fit the noise lever for one distilled model on R1's dev split, then run R1's test frames at the fitted scale
# (2026-12-16; generalises bench/a4_job.sh). The arm DEP runs on the dev frames at noise 1 and each scale in GRID,
# scored against results/r1_dev (the original model's reference and null, from job a2); bench/pick_noise.py picks
# the scale (spread in [0.95, 1.05] and out-of-cloud bound at most 3 points, then the lowest energy bound). Then
# DEP, and BF16 if given, at that scale on the test frames -> results/r1_<NAME>_noise.
#   env NAME=a5_r32 DEP="schedule=warp4s070,weights=q1v_a5_r32,kernels=best,tokens=pool2,depth=skip:1" \
#     BF16="tokens=pool2,depth=skip:1" GRID="1.03 1.06 1.09 1.12 1.15" \
#     scripts/modal_jobs.sh submit nf_a5_r32 bash bench/noise_fit_job.sh
# DEP and BF16 must not contain noise=; the grid's scales replace it. CK defaults to checkpoints/$NAME. KEEP=D adds
# noisekeep=D to every scaled arm (action dimension D starts from the unscaled noise: DROID's gripper is 7).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
: "${NAME:?NAME=<model name>}" "${DEP:?DEP=<deployable levers without noise=>}" "${GRID:?GRID=<scales>}"
CK="${CK:-checkpoints/$NAME}" BF16="${BF16:-}" KEEP="${KEEP:-}"
echo "noise fit for $NAME on $(hostname) at $(date -Is): $DEP over $GRID"
TAIL_LINES=14
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
fail() { echo "$1"; FAILED_STEPS+=("$2"); finish "noise fit $NAME"; exit 1; }
[[ $DEP != *noise=* && $BF16 != *noise=* ]] || fail "DEP and BF16 must not set noise=" bad_levers
[[ -f $CK/config.json ]] || fail "no checkpoint $CK" no_checkpoint
for f in results/r1_dev/ref__lossless__*.npz results/r1_dev/null__lossless__*.npz; do
  [[ -f $f ]] || fail "no dev reference arms in results/r1_dev (job a2)" no_dev_ref
done
OUT=results/r1_dev_$NAME
for g in 1 $GRID; do
  cfg=$DEP; [[ $g == 1 ]] || cfg+=",noise=$g${KEEP:+,noisekeep=$KEEP}"
  run_bg 120m "r1_dev_${NAME}_$g" python scripts/r1_sample.py --model "$CK" --data $DEV --configs "$cfg" --out-dir "$OUT"
done
wait_bg
run 30m "score_dev_$NAME" env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh "$OUT"
BEST=$(python3 -I bench/pick_noise.py "$OUT/scored/table.json")
echo "dev fit for $NAME: noise=${BEST:-1 (no scale beats the unscaled arm)}${KEEP:+, noisekeep=$KEEP}"
if [[ -n $BEST ]]; then
  BEST+="${KEEP:+,noisekeep=$KEEP}"
  run_bg 90m "r1_${NAME}_noise_dep" python scripts/r1_sample.py --model "$CK" --configs "$DEP,noise=$BEST" \
    --out-dir "results/r1_${NAME}_noise"
  [[ -n $BF16 ]] && run_bg 90m "r1_${NAME}_noise_bf16" python scripts/r1_sample.py --model "$CK" \
    --configs "$BF16,noise=$BEST" --out-dir "results/r1_${NAME}_noise"
  wait_bg
  run 30m "score_${NAME}_noise" bash bench/score_r1_dir.sh "results/r1_${NAME}_noise"
fi
finish "noise fit $NAME"
