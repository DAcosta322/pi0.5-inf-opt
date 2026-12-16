#!/usr/bin/env bash
# LIBERO R2 pilot on pi05_libero (the closed-loop fallback for PolaRiS):
#  0. the smoke arm (4 libero_spatial episodes with videos); the job stops unless it runs and at least 2 succeed;
#  1. the reference arm: lossless fast lane, 4 suites x 10 tasks x 50 trials (openpi publishes 98.8 / 98.2 / 98.0 /
#     92.4 for spatial / object / goal / 10); records the observations of every 4th chunk of trials 0-4;
#  2. C4's 8-bit weights for this checkpoint: q1a_libero calibrated on the recorded frames of trials 0-1 (as q1a was on
#     DROID dev frames), q1v_libero derived from it on the CPU (as q1v);
#  3. C4 for LIBERO (its sampler, layer skip and q1v_libero): parity and latency against lossless, then its arm, paired
#     with the reference (same initial states and request seeds);
#  4. the A/A arm (lossless, other request seeds): the noise floor of a paired difference.
# Every arm resumes from its episode files, so a rerun continues where a timeout stopped it.
#   scripts/gpu_submit.sh --time 12:00:00 --name libpilot bash bench/libero_pilot_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "libero pilot job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=25
. bench/job_common.sh   # run, finish
. bench/kernel_flags.sh
C4L="schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03"
C4L_DIR="results/r2_libero/$(printf '%s' "$C4L" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
run 30m libero_smoke bash bench/libero_job.sh smoke
read -r SMOKE_OK SMOKE_N < <(python3 -I -c 'import json, pathlib, sys
rows = [json.loads(l) for p in pathlib.Path(sys.argv[1]).glob("episodes*.jsonl") for l in p.read_text().splitlines() if l.strip()]
print(sum(bool(r["success"]) for r in rows), len(rows))' results/r2_libero/smoke)
echo "smoke: ${SMOKE_OK:-?} of ${SMOKE_N:-?} episodes succeeded"
if [[ " ${FAILED_STEPS[*]:-} " == *" libero_smoke "* || "${SMOKE_N:-0}" -lt 4 || "${SMOKE_OK:-0}" -lt 2 ]]; then
  [[ " ${FAILED_STEPS[*]:-} " == *" libero_smoke "* ]] || FAILED_STEPS+=("libero_smoke_successes")
  finish "libero pilot (stopped after the smoke arm)"
  exit 1
fi
run 240m libero_ref bash bench/libero_job.sh ref
run 10m libero_frames python scripts/libero_frames.py results/r2_libero/ref/frames --out data/libero_frames.npz
if [[ ! -f results/quant/q1v_libero.json ]]; then
  run 60m calib_libero python scripts/calibrate_quant.py --model checkpoints/pi05_libero_vllm --source libero \
    --data data/libero_frames.npz --calib-trials 0,2 --calib-lossy lossless --recipes q1a --suffix _libero \
    --out results/phase4_calib_libero.json
  run 20m derive_libero env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base q1a_libero \
    --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name q1v_libero
fi
run 30m libero_parity_c4 python bench/libero_parity.py --lossy "$C4L" --lossy "schedule=warp4s070,depth=skip:1,noise=1.03" \
  --out results/libero_parity_c4.json
run 240m libero_c4 bash bench/libero_job.sh "$C4L"
run 10m libero_pair_c4 python3 -I bench/libero/summarize.py results/r2_libero/ref "$C4L_DIR"
run 200m libero_aa bash bench/libero_job.sh aa
run 10m libero_pair_aa python3 -I bench/libero/summarize.py results/r2_libero/ref results/r2_libero/aa
finish "libero pilot"
