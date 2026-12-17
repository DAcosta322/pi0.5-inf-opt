#!/usr/bin/env bash
# Follow-up to a12 (strict 5 ms plan, stage 0, 2026-12-17).
#   0e' SigLIP's GEMMs at 512 rows across providers and tiles, with split-K (fc2's K padded to 4352): its FP8 fc2 runs
#       at about 240 TFLOPS (21 us x 27 layers) against about 600 for Gemma's gate_up.
#   0f  the NVFP4 quality screen a12 could not run: its calibration used depth=skip:1, which never runs layer 16's MLP
#       (no GPTQ statistics). Calibrated here as a11's FP8 artifact was (schedule=euler1), on the dev frames as every
#       artifact so far; scored on the same dev frames, so a screen, not a result.
#   scripts/modal_jobs.sh submit a12b bash bench/a12b_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "a12b job on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
run_bg 45m vitgemm_a12b python bench/a12_probe.py gemm --shapes vqkv,vo,vfc1,vfc2,vfc2p --rows 512 \
  --arms cutlass,scaled_mm,triton_vit,triton_sweep --iters 20 --out results/a12b_vit_gemm.json
if [[ ! -f results/quant/q2gv.json ]]; then
  run 60m calib_a12b python scripts/calibrate_quant.py --recipes q2f,q2g --calib-lossy schedule=euler1 \
    --out results/calib_a12b.json
  for r in q2f q2g; do
    [[ -f results/quant/$r.json ]] || continue
    run 20m derive_${r}_a12b env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base $r \
      --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name ${r}v
  done
fi
C=""
for r in q2fv q2gv; do
  [[ -f results/quant/$r.json ]] && C="${C:+$C;}weights=$r,kernels=fake,depth=skip:1,head=t1c_k2"
done
if [[ -n $C ]]; then
  run 60m r1_dev_a12b python scripts/r1_sample.py --data $DEV --configs "$C" --out-dir results/r1_dev_a12b
  run 30m score_dev_a12b env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a12b
fi
wait_bg
finish a12b
