#!/usr/bin/env bash
# Stage 0 of the strict 5 ms plan (2026-12-17; plan file in README, "Strict 5 ms"): measure before building.
#   0a  FP8 gate_up / down at 448-640 rows: vLLM's 128-row CUTLASS tiles (560 and 576 rows pad to 640), its 64-row
#       config (VLLM_BATCH_INVARIANT=1), torch._scaled_mm, Triton tiles (bench/a12_probe.py gemm).
#   0b  the prefix attention at 560 / 576 rows: FlashAttention-2 (the lane's), FA4's SM120 kernel, FlashInfer, SDPA.
#   0c  NVFP4 MLPs in the real lane at 512 image tokens (q3ra on QuACK with split-K 4 on down, q3ra and q2ra on vLLM's
#       kernel; QuACK has no FP8 path for q2ra's down): the prefix stage is what counts.
#   0d  H2 with more K/V-only prefix layers (depth=skip:2, 3, 5): timing only, the weights are the original ones.
#   0e  H2 with kernels=group (SigLIP fc2's input quantised in fc1's epilogue).
#   0f  NVFP4 for Gemma's MLPs without the fold and rotation q2ra had (q2f: gate_up and down; q2g: gate_up only), on
#       the dev frames, with H2 (real and fake kernels) beside them. Dev frames only: no test set is touched.
#   scripts/modal_jobs.sh submit a12 bash bench/a12_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
mkdir -p results/logs
LOG=results/logs
echo "a12 job on $(hostname) at $(date -Is)"
TAIL_LINES=30
. bench/job_common.sh   # run, run_bg, wait_bg, finish
. bench/kernel_flags.sh
DEV=data/droid101_dev.npz
H2="weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
RUN_GPU=cpu run 30m cpu_tests_a12 python -m pytest -q tests/test_cpu.py

run_bg 45m gemm_a12 python bench/a12_probe.py gemm --out results/a12_gemm.json
run_bg 30m gemm_bi_a12 env VLLM_BATCH_INVARIANT=1 python bench/a12_probe.py gemm --arms cutlass,scaled_mm \
  --out results/a12_gemm_bi.json
run_bg 30m attn_a12 python bench/a12_probe.py attn --out results/a12_attn.json
run_bg 60m ladder_a12 python bench/ladder.py --baseline-iters 0 --iters 500 --out results/ladder_a12.json --rungs \
  "H2:$H2;H2s2:weights=q1v,kernels=best,depth=skip:2,head=t1c_k2;H2s3:weights=q1v,kernels=best,depth=skip:3,head=t1c_k2;H2s5:weights=q1v,kernels=best,depth=skip:5,head=t1c_k2;H2g:weights=q1v,kernels=group,depth=skip:1,head=t1c_k2;K1:weights=q1v,kernels=best,depth=skip:1,schedule=euler1"
run_bg 60m ladder_nv_a12 env PI05_NVFP4_SPLITK=4:PARALLEL python bench/ladder.py --baseline-iters 0 --iters 500 \
  --out results/ladder_nv_a12.json --rungs \
  "K1:weights=q1v,kernels=best,depth=skip:1,schedule=euler1;Q3QS:weights=q3ra,kernels=quack,depth=skip:1,schedule=euler1;Q3V:weights=q3ra,kernels=vllm,depth=skip:1,schedule=euler1;Q2V:weights=q2ra,kernels=vllm,depth=skip:1,schedule=euler1"

if [[ ! -f results/quant/q2gv.json ]]; then
  run 60m calib_a12 python scripts/calibrate_quant.py --recipes q2f,q2g --calib-lossy depth=skip:1 \
    --out results/calib_a12.json
  for r in q2f q2g; do
    [[ -f results/quant/$r.json ]] || continue
    run 20m derive_${r}_a12 env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base $r \
      --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name ${r}v
  done
fi
C="$H2;weights=q1v,kernels=fake,depth=skip:1,head=t1c_k2"
for r in q2fv q2gv; do
  [[ -f results/quant/$r.json ]] && C="$C;weights=$r,kernels=fake,depth=skip:1,head=t1c_k2"
done
run 60m r1_dev_a12 python scripts/r1_sample.py --data $DEV --configs "$C" --out-dir results/r1_dev_a12
run 30m score_dev_a12 env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_a12
wait_bg
finish a12
