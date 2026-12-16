#!/usr/bin/env bash
# The rest of l1 (bench/l1_job.sh) on Modal, 2026-12-15: Slurm job 1531 collected the frames, built the teacher cache,
# trained and exported checkpoints/l1, and was stopped there when the project moved to Modal. Steps 4 and 5 of
# l1_job.sh follow, with each closed loop split over SHARDS RTX PRO 6000 containers (bench/libero_job.sh SHARD=s/S):
#  4. the FP8 artifact q1v_l1, calibrated on LIBERO frames (as q1v_libero)
#  5. the lossless reference arm again on Modal (results/r2_libero_modal/ref, seed base 0, LIBERO's fixed initial
#     states): a pair must not mix renderers, and Modal's containers have no NVIDIA EGL libraries, so LIBERO renders
#     with Mesa on the CPU there (LIBERO_EGL_VENDOR=Mesa) where the Slurm node rendered on the GPU.
#     Then l1 in bf16 with openpi's 10 steps (tokens=pool2) and l1 deployable (C4's schedule, q1v_l1, kernels=best),
#     2,000 episodes each, and bench/libero/ni_libero.py at the 2-point margin -> results/libero_l1/<arm>.json
# A rerun resumes: calibration is skipped once q1v_l1 exists, and the driver skips finished episodes.
#   scripts/modal_jobs.sh submit l1m bash bench/l1m_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/libero_l1
LOG=results/logs
echo "l1m job on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, run_shards, finish
. bench/kernel_flags.sh
SHARDS="${SHARDS:-8}"
export LIBERO_EGL_VENDOR="${LIBERO_EGL_VENDOR:-Mesa}"
REF_ROOT=results/r2_libero_modal
label() { printf '%s' "$1" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+'; }
[[ -f checkpoints/l1/config.json ]] || { echo "no checkpoints/l1"; FAILED_STEPS+=(no_checkpoint); finish l1m; exit 1; }
# 4. its FP8 artifact, calibrated on LIBERO frames (a partial q1a_l1 from the stopped Slurm job is discarded)
if [[ ! -f results/quant/q1v_l1.json ]]; then
  rm -f results/quant/q1a_l1.json results/quant/q1a_l1.safetensors
  run 60m calib_l1 python scripts/calibrate_quant.py --model checkpoints/l1 --source libero \
    --data data/libero_frames.npz --calib-trials 0,2 --calib-lossy tokens=pool2 --recipes q1a --suffix _l1 \
    --out results/calib_l1.json
  run 20m derive_l1 env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base q1a_l1 \
    --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name q1v_l1
  [[ -f results/quant/q1v_l1.json ]] && rm -f results/quant/q1a_l1.json results/quant/q1a_l1.safetensors
fi
# 5. the reference on Modal, then l1's arms against it
run_shards "$SHARDS" 150m libero_ref_modal env OUT_ROOT="$ROOT/$REF_ROOT" bash bench/libero_job.sh ref
ARMS=("tokens=pool2")
[[ -f results/quant/q1v_l1.json ]] && ARMS+=("schedule=warp4s070,tokens=pool2,weights=q1v_l1,kernels=best,noise=1.03")
run_shards "$SHARDS" 240m libero_l1 env MODEL="$ROOT/checkpoints/l1" OUT_ROOT="$ROOT/results/r2_libero_l1" \
  bash bench/libero_job.sh "$(IFS=';'; echo "${ARMS[*]}")"
for arm in "${ARMS[@]}"; do
  lab="$(label "$arm")"
  run 10m "ni_l1_${lab:0:40}" python bench/libero/ni_libero.py "$REF_ROOT/ref" "results/r2_libero_l1/$lab" \
    --out "results/libero_l1/$lab.json"
done
finish l1m
