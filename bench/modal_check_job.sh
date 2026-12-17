#!/usr/bin/env bash
# Checks of the Modal setup (scripts/modal_app.py), 2026-12-15, in two parts that run at the same time:
#   rtx    the CPU and GPU test suites, LIBERO's EGL renderer (bench/libero/egl_device.py must find an NVIDIA device,
#          not Mesa's software rasteriser), and the latency of C4 and H2 against the Slurm node's (the same RTX PRO 6000
#          Blackwell Server Edition: 9.52 and 8.95 ms p50)
#   b200   training on the B200: d2's a1_k1 command (LoRA on the expert, one pass) for 40 steps, then resumed to 60
#          (pi05_train/train_distill.py --resume continues the step count, the budget and the schedule)
#   ladder the latency part of rtx alone (after the artifacts' saved absolute paths were remapped)
#   libero LIBERO's smoke arm (2 tasks x 2 trials, videos) rendered with Mesa: Modal mounts no NVIDIA EGL libraries
#   scripts/modal_jobs.sh submit check_rtx bash bench/modal_check_job.sh rtx
#   scripts/modal_jobs.sh submit check_b200 bash bench/modal_check_job.sh b200
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:?rtx, b200, ladder or libero}"
echo "modal_check $PART on $(hostname) at $(date -Is)"
TAIL_LINES=25
. bench/job_common.sh   # run, finish
if [[ $PART == libero ]]; then
  run 40m mc_libero env LIBERO_EGL_VENDOR=Mesa OUT_ROOT="$ROOT/results/r2_libero_modal_smoke" \
    bash bench/libero_job.sh smoke
elif [[ $PART == ladder ]]; then
  . bench/kernel_flags.sh
  run 40m mc_ladder2 python bench/ladder.py --baseline-iters 0 --out results/ladder_modal_check.json \
    --rungs "C4:schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,noise=1.03;H2:weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
elif [[ $PART == rtx ]]; then
  RUN_GPU=cpu run 30m mc_test_cpu python -m pytest -q tests/test_cpu.py
  run 60m mc_test_gpu python -m pytest -q tests/test_ops_gpu.py
  run 10m mc_egl bash -c 'cat /proc/driver/nvidia/version; ls /usr/share/glvnd/egl_vendor.d/ 2>&1;
    ls /usr/lib/x86_64-linux-gnu/ | grep -i -E "nvidia|libEGL|libGLX" | head -30; env | grep -i nvidia;
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero/.venv/bin/python -I bench/libero/egl_device.py'
  . bench/kernel_flags.sh
  run 40m mc_ladder python bench/ladder.py --baseline-iters 0 --out results/ladder_modal_check.json \
    --rungs "C4:schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,noise=1.03;H2:weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"
else
  rm -rf results/train/mc_smoke
  A1=(python -m pi05_train.train_distill --mode lora --towers expert --rank 32 --skip 1 --objective endpoint
    --passes 1 --energy-weight 0.1 --samples 4 --train data/droid_train --teacher-cache data/teacher_cache/s8
    --eval-every 20 --out results/train/mc_smoke)
  run 40m mc_train "${A1[@]}" --steps 40
  run 40m mc_resume "${A1[@]}" --steps 60 --resume results/train/mc_smoke/adapter.pt
  grep -h '"event": "\(start\|eval\|done\)"' results/train/mc_smoke/log.jsonl 2> /dev/null | cut -c1-240
fi
finish "modal_check $PART"
