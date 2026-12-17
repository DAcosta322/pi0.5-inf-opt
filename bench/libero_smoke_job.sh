#!/usr/bin/env bash
# First LIBERO job: the openpi JAX golden set for pi05_libero, parity of our engine on it (vLLM path, lossless fast
# lane, and the distance and latency of C4's sampler and layer skip; C4's 8-bit weights artifact is built from
# pi05_droid, so LIBERO needs its own, calibrated on recorded LIBERO frames), then the closed-loop harness's smoke arm (2 tasks x 2 trials of
# libero_spatial with videos: EGL rendering inside Slurm, episode timings, success).
#   scripts/gpu_submit.sh --time 01:30:00 --name libsmoke bash bench/libero_smoke_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
C4_NOQ="schedule=warp4s070,depth=skip:1,noise=1.03"
echo "libero smoke job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=25
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
run 25m golden_libero env XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 .venv-openpi/bin/python \
  scripts/make_golden.py --config pi05_libero --ckpt checkpoints/openpi/pi05_libero --source libero --num 8 \
  --out golden/pi05_libero_golden.npz
run 20m parity_libero python scripts/parity.py --model checkpoints/pi05_libero_vllm \
  --golden golden/pi05_libero_golden.npz --out results/parity_libero.json
run 25m libero_parity python bench/libero_parity.py --lossy "$C4_NOQ" --out results/libero_parity.json
run 45m libero_smoke bash bench/libero_job.sh smoke
finish "libero smoke"
