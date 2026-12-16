#!/usr/bin/env bash
# Queue a command on one RTX PRO 6000 as a Slurm batch job, with the same runtime environment as scripts/gpu_run.sh.
# Unlike gpu_run.sh (srun), the queued job does not depend on the submitting process, so it survives a closed shell or
# a stopped background task. Prints the job id; the command's output goes to results/logs/<name>_<job id>.out.
#   scripts/gpu_submit.sh [--time 01:00:00] [--after ID[:ID...]] [--name NAME] [--test-only] <command...>
# --after: start once those jobs have ended, however they ended (afterany). --test-only: print Slurm's start estimate
# without submitting. The site emails you when a batch job ends unless SLURM_NO_MAIL=1 is exported.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIME="01:00:00" NAME="pi05" OPTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --time) TIME="$2"; shift 2 ;;
    --after) OPTS+=(--dependency="afterany:$2"); shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --test-only) OPTS+=(--test-only); shift ;;
    *) break ;;
  esac
done
[[ $# -gt 0 ]] || { sed -n '2,7p' "${BASH_SOURCE[0]}" >&2; exit 2; }
export PATH="$ROOT/.venv/bin:$PATH"
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"   # keep the sm_120 PTX-JIT cache (FA2 ships sm_80 PTX)
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ROOT/.cache/vllm}"   # project-local vLLM cache (compiled graphs)
cd "$ROOT"
mkdir -p results/logs
# The batch script is the command itself; sbatch copies this environment into the job (--export=ALL).
{ echo '#!/usr/bin/env bash'; printf '%q ' "$@"; echo; } |
  sbatch --parsable --export=ALL -p gpu --gres=gpu:1 --time="$TIME" --cpus-per-task=16 --mem=96G -J "$NAME" \
    -o "results/logs/${NAME}_%j.out" "${OPTS[@]}"
