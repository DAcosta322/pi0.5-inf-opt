#!/usr/bin/env bash
# Run several GPU job scripts one after another inside one Slurm allocation, so that they wait in the queue once
# instead of once each: the gpu partition runs one job per user at a time, and a dependent job only starts queueing,
# behind everyone already waiting, when its predecessor ends. Each stage is a job step with its own time limit (the one
# its separate job had), and Slurm kills whatever a stage leaves running when the step ends, so a hung stage cannot
# disturb the next stage's timings. A failed or timed-out stage does not stop the next one (as with afterany).
#   scripts/gpu_submit.sh --time 10:30:00 --name chainA bash bench/chain_job.sh phase0 polaris_smoke phase2 phase3 phase4
# Stages: phase0 phase2 phase3 phase3b phase3c phase4 phase4k phase6r1 ladder polaris_smoke.
# Logs: results/logs/<stage>_job_<job id>.out. CHAIN_DRY_RUN=1 prints the stage commands without running them.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
JOB="${SLURM_JOB_ID:-local}"
declare -A LIMIT=([phase0]=01:30:00 [phase2]=01:00:00 [phase3]=03:00:00 [phase3b]=02:30:00 [phase3c]=02:40:00 [phase4]=03:30:00
                  [phase4k]=01:00:00 [phase6r1]=01:15:00 [ladder]=01:00:00 [polaris_smoke]=01:00:00)
stage_cmd() {  # sets CMD for stage $1
  case "$1" in
    polaris_smoke) CMD=(bash bench/polaris_job.sh smoke) ;;
    *) CMD=(bash "bench/$1_job.sh") ;;
  esac
}
[[ $# -gt 0 ]] || { sed -n '2,9p' "${BASH_SOURCE[0]}" >&2; exit 2; }
for s in "$@"; do
  [[ -n "${LIMIT[$s]:-}" ]] || { echo "unknown stage: $s" >&2; exit 2; }
  stage_cmd "$s"; [[ -f "${CMD[1]}" ]] || { echo "missing ${CMD[1]} for stage $s" >&2; exit 2; }
done
echo "chain job $JOB on $(hostname) at $(date -Is): $*"
failed=()
for s in "$@"; do
  stage_cmd "$s"
  log="results/logs/${s}_job_${JOB}.out"
  echo "=== $s ($(date +%T), limit ${LIMIT[$s]}): ${CMD[*]} > $log"
  [[ "${CHAIN_DRY_RUN:-0}" == 1 ]] && continue
  srun --ntasks=1 --time="${LIMIT[$s]}" "${CMD[@]}" > "$log" 2>&1
  rc=$?
  echo "=== $s ended at $(date +%T) with exit code $rc"
  [[ $rc -eq 0 ]] || failed+=("$s")
done
echo "chain job $JOB done at $(date -Is); failed stages: ${failed[*]:-none}"
[[ ${#failed[@]} -eq 0 ]]
