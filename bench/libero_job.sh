#!/usr/bin/env bash
# Closed-loop gate R2 on LIBERO (the fallback for PolaRiS): our policy server (project venv) and W LIBERO episode
# workers (envs/libero/.venv) in one Slurm job on one GPU. Needs `scripts/setup_envs.sh libero` and
# checkpoints/pi05_libero_vllm (scripts/convert_checkpoint.sh pi05_libero ..., see its header).
#
#   scripts/gpu_submit.sh --time 06:00:00 --name libero bash bench/libero_job.sh "<arm>[;<arm>...]" [--workers W] \
#       [driver args...]
#   arm: smoke   lossless fast lane, 2 tasks x 2 trials of libero_spatial with videos (install check, timings)
#        ref     lossless fast lane, seed base 0 (the reference arm); records the observations of every 4th chunk of
#                trials 0-4 of each task (results/r2_libero/ref/frames: calibration and open-loop frames)
#        aa      lossless fast lane, seed base 1 (A/A: the noise floor of a paired difference)
#        collect lossless fast lane from random initial placements (never LIBERO's fixed ones), seed base 100, every
#                request's observation recorded as JPEG (<arm>/frames: training frames for a LIBERO student;
#                scripts/libero_train_shards.py packs them)
#        <spec>  a LossyConfig spec for the server's --lossy (pi05_vllm/lossy.py), seed base 0
#        derivsmoke, derivcal, deriv:<size limit>   the derivative policy's design (2026-12-19, bench/libero_deriv_job.sh): 2 libero_10
#                tasks x 2 trials with videos; calibration from random placements (seed base 100); the arm (seed base 0)
# Arms run one after another, each with its own server. Driver args (bench/libero/libero_eval.py) apply to every arm,
# e.g. --suites libero_spatial --trials 10. ENGINE=vllm serves through LLM.encode (lossless arms only).
# Results: $OUT_ROOT/<arm label>/episodes.w<k>.jsonl and summary.json (OUT_ROOT defaults to results/r2_libero); logs in
# results/logs/libero_{server,w<k>}_<job>_<arm label>.log. Exits non-zero if an arm's server or a worker fails.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIBERO_PY="$ROOT/envs/libero/.venv/bin/python"
LIBERO_SRC="$ROOT/third_party/openpi/third_party/libero"
MODEL="${MODEL:-$ROOT/checkpoints/pi05_libero_vllm}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/r2_libero}"
PORT="${PORT:-8766}"
JOB="${SLURM_JOB_ID:-${PI05_JOB:-local}}"
# SHARD=s/S: this is copy s of S running at once (on Modal, one container each; scripts/modal_app.py): its W workers
# are numbers s*W..s*W+W-1 of S*W, so the copies split every arm's work units and write distinct episodes.w<k>.jsonl.
SHARD="${SHARD:-0/1}"
SH_I="${SHARD%/*}" SH_N="${SHARD#*/}"
[[ "$SH_I" =~ ^[0-9]+$ && "$SH_N" =~ ^[0-9]+$ && $SH_I -lt $SH_N ]] || { echo "bad SHARD=$SHARD (s/S, s < S)" >&2; exit 2; }
[[ $SH_N -gt 1 ]] && JOB+="_s$SH_I"
ARMS="${1:?usage: libero_job.sh \"<smoke|ref|aa|lossy spec>[;...]\" [--workers W] [driver args]}"; shift
WORKERS=10 EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers) WORKERS="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
cd "$ROOT"
[[ -n "${PI05_TUNED_STEP:-}" ]] || . "$ROOT/bench/kernel_flags.sh"   # the gated configurations' kernel flags
[[ -x "$LIBERO_PY" ]] || { echo "LIBERO env missing: run scripts/setup_envs.sh libero" >&2; exit 2; }
[[ -f "$MODEL/config.json" ]] || { echo "checkpoint missing: $MODEL" >&2; exit 2; }
mkdir -p "$ROOT/results/logs"
echo "job $JOB on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(nproc) CPUs"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used,memory.total --format=csv,noheader

# The renderer's GPU: robosuite takes MUJOCO_EGL_DEVICE_ID, else the value of CUDA_VISIBLE_DEVICES, as an index in
# EGL's own device order; bench/libero/egl_device.py picks the first NVIDIA device that initialises, so episodes never
# fall back to Mesa's software rasteriser.
# LIBERO_EGL_VENDOR=Mesa renders on the CPU instead (Modal's containers have no NVIDIA EGL libraries); the vector
# width is fixed so that llvmpipe draws the same pixels on AVX2 and AVX-512 machines. Pairs must share a renderer.
EGL_VENDOR="${LIBERO_EGL_VENDOR:-NVIDIA}"
# Each worker's llvmpipe gets nproc/W threads (LP_NUM_THREADS), not one per CPU each.
[[ $EGL_VENDOR == NVIDIA ]] || export LP_NATIVE_VECTOR_WIDTH="${LP_NATIVE_VECTOR_WIDTH:-256}"
if [[ -z "${MUJOCO_EGL_DEVICE_ID:-}" ]]; then
  MUJOCO_EGL_DEVICE_ID="$(MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$LIBERO_PY" -I "$ROOT/bench/libero/egl_device.py" \
    --vendor "$EGL_VENDOR" \
    2> "$ROOT/results/logs/libero_egl_$JOB.log" | tail -n 1)"
  cat "$ROOT/results/logs/libero_egl_$JOB.log"
  [[ "$MUJOCO_EGL_DEVICE_ID" =~ ^[0-9]+$ ]] || { echo "no $EGL_VENDOR EGL device for the LIBERO renderer" >&2; exit 2; }
fi
export MUJOCO_EGL_DEVICE_ID
echo "renderer: EGL device $MUJOCO_EGL_DEVICE_ID ($EGL_VENDOR)"

FAILED=()
IFS=';' read -r -a ARM_LIST <<< "$ARMS"
for ARM in "${ARM_LIST[@]}"; do
  SERVER_ARGS=() ARM_EXTRA=() ENGINE_ARM="${ENGINE:-fast}" W="$WORKERS"
  case "$ARM" in
    smoke) ARM_EXTRA=(--suites libero_spatial --tasks 0,5 --trials 2 --block 1 --video-dir "$ROOT/results/r2_libero/smoke/video"
           --record-every 4 --record-trials 1)
           W=2 ;;
    ref) ARM_EXTRA=(--record-every 4 --record-trials 5) ;;
    aa) ARM_EXTRA=(--seed-base 1) ;;
    collect) ARM_EXTRA=(--random-init --record-every 1 --record-trials 1000000 --record-jpeg 95 --seed-base 100) ;;
    # 2026-12-19: the derivative policy's design with pi05_libero's exact derivative (pi05_vllm/derivative_libero.py, C4L fallback)
    derivsmoke) ENGINE_ARM=libero-derivative SERVER_ARGS=(--max-size inf) W=2
                ARM_EXTRA=(--send-prev --suites libero_10 --tasks 0,5 --trials 2 --block 1 --video-dir "$OUT_ROOT/derivsmoke/video") ;;
    derivcal) ENGINE_ARM=libero-derivative SERVER_ARGS=(--max-size inf) ARM_EXTRA=(--send-prev --random-init --seed-base 100) ;;
    deriv:*) ENGINE_ARM=libero-derivative SERVER_ARGS=(--max-size "${ARM#deriv:}") ARM_EXTRA=(--send-prev) ;;
    *) SERVER_ARGS=(--lossy "$ARM") ;;
  esac
  LABEL="$(printf '%s' "$ARM" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  OUT="$OUT_ROOT/$LABEL"
  mkdir -p "$OUT"
  SLOG="$ROOT/results/logs/libero_server_${JOB}_$LABEL.log"
  echo "=== arm $ARM ($(date +%T)): server --engine $ENGINE_ARM ${SERVER_ARGS[*]}, $W workers -> $OUT"
  python "$ROOT/scripts/serve_openpi_ws.py" --engine "$ENGINE_ARM" --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --allow-multi-client --no-drop-stale "${SERVER_ARGS[@]}" > "$SLOG" 2>&1 &
  SERVER=$!
  READY=0
  for _ in $(seq 1 450); do
    curl -sf "http://127.0.0.1:$PORT/readyz" > /dev/null && { READY=1; break; }
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 2
  done
  if [[ $READY -ne 1 ]]; then
    echo "server for $ARM not ready; tail of $SLOG:" >&2; tail -20 "$SLOG" >&2
    kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
    FAILED+=("$ARM:server"); continue
  fi
  PIDS=()
  for ((k = 0; k < W; k++)); do
    LP_NUM_THREADS="${LP_NUM_THREADS:-$(( $(nproc) / W > 0 ? $(nproc) / W : 1 ))}" \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$ROOT/envs/libero/config" \
      PYTHONPATH="$LIBERO_SRC:$ROOT/third_party/openpi/packages/openpi-client/src" \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$LIBERO_PY" "$ROOT/bench/libero/libero_eval.py" --port "$PORT" --out "$OUT" --worker "$((SH_I * W + k))" \
      --workers "$((SH_N * W))" "${ARM_EXTRA[@]}" "${EXTRA[@]}" > "$ROOT/results/logs/libero_w${k}_${JOB}_$LABEL.log" 2>&1 &
    PIDS+=($!)
  done
  for ((k = 0; k < W; k++)); do
    if ! wait "${PIDS[$k]}"; then
      FAILED+=("$ARM:w$k")
      echo "worker $k failed; tail of its log:" >&2
      tail -15 "$ROOT/results/logs/libero_w${k}_${JOB}_$LABEL.log" >&2
    fi
  done
  kill -0 "$SERVER" 2>/dev/null || FAILED+=("$ARM:server-died")
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
  python3 -I "$ROOT/bench/libero/summarize.py" "$OUT" | tee "$ROOT/results/logs/libero_summary_${JOB}_$LABEL.txt"
done
echo "libero job done at $(date -Is); failed: ${FAILED[*]:-none}"
[[ ${#FAILED[@]} -eq 0 ]]
