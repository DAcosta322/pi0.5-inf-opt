#!/usr/bin/env bash
# LIBERO R2, perturbed variant (the plan's "plus a perturbed variant"), for C4 on pi05_libero, then a sensitivity check:
#  0. smoke: the reference arm on libero_spatial task 0, trial 0, once per perturbation kind; the job stops unless all
#     6 episodes ran without an error;
#  1. the reference (lossless) and C4L arms on the six pi05_vllm/perturb.py kinds x 40 tasks x trials 0-9 (2,400 pairs,
#     same initial states and request seeds in both arms) -> results/r2_libero_perturbed/<arm>;
#  2. the analysis fixed before these data (bench/libero/ni_libero.py, margin 2 points), and the same analysis of the
#     clean arms of job 1468;
#  3. sensitivity (descriptive, not a gate): does closed-loop success on LIBERO detect levers that fail R1 on
#     pi05_droid? Four clean arms with C4L's other levers, each paired with job 1468's reference arm:
#       tokens=pool2       128 image tokens, 2x2 means (DROID R1 energy distance 0.33)
#       depth=skip:2       DROID R1 0.028, fails on the mean shift
#       schedule=euler2    2 Euler steps from unscaled noise (DROID R1 0.068)
#       tokens=random:64   the R1 must-fail anchor (DROID R1 0.23)
# Arms resume from their episode files, so a rerun continues where a timeout stopped it.
#   scripts/gpu_submit.sh --time 05:00:00 --name libpert bash bench/libero_perturb_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "libero perturbed job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=25
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
label() { printf '%s' "$1" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+'; }
C4L="schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03"
C4L_LABEL="$(label "$C4L")"
KINDS="brightness,contrast,blur,noise,crop,jpeg"
P=results/r2_libero_perturbed
SMOKE=results/r2_libero_perturbed_smoke
run 30m libero_p_smoke env OUT_ROOT="$ROOT/$SMOKE" bash bench/libero_job.sh ref --workers 6 --perturb "$KINDS" \
  --suites libero_spatial --tasks 0 --trials 1
read -r SMOKE_OK SMOKE_N < <(python3 -I -c 'import json, pathlib, sys
rows = [json.loads(l) for p in pathlib.Path(sys.argv[1]).glob("episodes*.jsonl") for l in p.read_text().splitlines() if l.strip()]
print(sum(r.get("error") is None for r in rows), len({r["perturb"] for r in rows}))' "$SMOKE/ref")
echo "smoke: ${SMOKE_OK:-?} episodes without an error, ${SMOKE_N:-?} perturbation kinds"
if [[ "${SMOKE_OK:-0}" -lt 6 || "${SMOKE_N:-0}" -ne 6 ]]; then
  FAILED_STEPS+=(smoke_gate)
  finish "libero perturbed"
  exit 1
fi
run 300m libero_perturbed env OUT_ROOT="$ROOT/$P" bash bench/libero_job.sh "ref;$C4L" --perturb "$KINDS" --trials 10
run 10m ni_perturbed python bench/libero/ni_libero.py "$P/ref" "$P/$C4L_LABEL" --out results/libero_ni_perturbed.json
run 10m ni_clean python bench/libero/ni_libero.py results/r2_libero/ref "results/r2_libero/$C4L_LABEL" \
  --out results/libero_ni_clean.json
SENS=(
  "schedule=warp4s070,tokens=pool2,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03"
  "schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:2,noise=1.03"
  "schedule=euler2,weights=q1v_libero,kernels=best,depth=skip:1"
  "schedule=warp4s070,tokens=random:64,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03"
)
run 240m libero_sens bash bench/libero_job.sh "$(IFS=';'; echo "${SENS[*]}")"
mkdir -p results/libero_sens
for arm in "${SENS[@]}"; do
  lab="$(label "$arm")"
  run 10m "ni_sens_${lab:0:40}" python bench/libero/ni_libero.py results/r2_libero/ref "results/r2_libero/$lab" \
    --out "results/libero_sens/$lab.json"
done
finish "libero perturbed"
