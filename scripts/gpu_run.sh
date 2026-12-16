#!/usr/bin/env bash
# Run a command on one RTX PRO 6000 through Slurm with the project's runtime environment.
#   scripts/gpu_run.sh [--time 01:00:00] <command...>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIME="01:00:00"
if [[ "${1:-}" == "--time" ]]; then TIME="$2"; shift 2; fi
export PATH="$ROOT/.venv/bin:$PATH"
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"   # keep the sm_120 PTX-JIT cache (FA2 ships sm_80 PTX)
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PYTHONUNBUFFERED=1
# Project-local vLLM cache (compiled graphs), separate from other projects' caches.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ROOT/.cache/vllm}"
cd "$ROOT"
exec srun -p gpu --gres=gpu:1 --time="$TIME" --cpus-per-task=16 --mem=96G "$@"
