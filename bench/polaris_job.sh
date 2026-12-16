#!/usr/bin/env bash
# One R2 arm in one Slurm job: our policy server (project venv) and the PolaRiS episode driver (PolaRiS venv) on the
# same GPU. Needs scripts/setup_polaris.sh first.
#
#   scripts/gpu_run.sh --time 04:00:00 bash bench/polaris_job.sh <arm> [--episodes N] [--seed-base S] [--perturb K]
#                                                                      [--environments a,b] [driver args...]
#   arm: smoke        lossless vLLM engine, 1 episode of 120 steps in FoodBussing (install check, episodes per hour)
#        ref          lossless fast lane (the reference arm)
#        aa           lossless fast lane with --seed-base 1 by default (the A/A pilot's second arm)
#        <spec>       any LossyConfig spec for the server's --lossy, e.g. "patches=letterbox,schedule=fit3"
# ENGINE=vllm|fast overrides the server engine (default fast; smoke uses vllm so that an install check does not
# depend on the fast lane). Lossy arms need fast.
# Results: results/r2/<arm label>/episodes.jsonl (driver), results/logs/polaris_{server,driver}_<job>.log.
# OMNI_KIT_ACCEPT_EULA=YES below accepts the NVIDIA Omniverse License Agreement that Isaac Sim asks for at launch.
# PolaRiS's splatting renderer JIT-compiles two CUDA extensions on first use (2-5 min, then cached under
# ~/.cache/torch_extensions): torch runs `ninja` from PATH (installed in PolaRiS's .venv/bin) and nvcc from CUDA_HOME.
# Exits non-zero when an environment's driver fails without writing an episode.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PSRC="$ROOT/third_party_untrusted/polaris_src"
PY_POLARIS="$PSRC/polaris/.venv/bin/python"
SYSLIBS="$PSRC/syslibs/root/usr/lib/x86_64-linux-gnu"   # libGLU.so.1 (scripts/setup_polaris.sh syslibs)
MODEL="${MODEL:-$ROOT/checkpoints/pi05_droid_jointpos_polaris_vllm}"
PORT="${PORT:-8765}"
ENGINE="${ENGINE:-}"
JOB="${SLURM_JOB_ID:-local}"
ARM="${1:?usage: polaris_job.sh <smoke|ref|aa|lossy spec> [args]}"; shift
ENVS="DROID-BlockStackKitchen,DROID-FoodBussing,DROID-PanClean,DROID-MoveLatteCup,DROID-OrganizeTools,DROID-TapeIntoContainer"
EXTRA=() SERVER_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --environments) ENVS="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
case "$ARM" in
  smoke) ENGINE="${ENGINE:-vllm}"; ENVS="DROID-FoodBussing"
         EXTRA=(--episodes 1 --max-steps 120 --video-dir "$ROOT/results/r2/smoke/video" "${EXTRA[@]}") ;;
  ref) ;;
  aa) [[ " ${EXTRA[*]} " == *" --seed-base "* ]] || EXTRA=(--seed-base 1 "${EXTRA[@]}") ;;
  *) SERVER_ARGS=(--lossy "$ARM") ;;
esac
ENGINE="${ENGINE:-fast}"
LABEL="$(printf '%s' "$ARM" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
OUT="$ROOT/results/r2/$LABEL/episodes.jsonl"
mkdir -p "$ROOT/results/logs" "$(dirname "$OUT")"
[[ -x "$PY_POLARIS" ]] || { echo "PolaRiS env missing: run scripts/setup_polaris.sh" >&2; exit 2; }
[[ -e /usr/lib/x86_64-linux-gnu/libGLU.so.1 || -e "$SYSLIBS/libGLU.so.1" ]] ||
  { echo "libGLU.so.1 is missing and Isaac Sim's renderer segfaults without it: run scripts/setup_polaris.sh syslibs" >&2; exit 2; }
[[ -f "$MODEL/config.json" ]] || { echo "checkpoint missing: $MODEL (scripts/setup_polaris.sh checkpoint)" >&2; exit 2; }

echo "=== server: --engine $ENGINE ${SERVER_ARGS[*]}"
python "$ROOT/scripts/serve_openpi_ws.py" --engine "$ENGINE" --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
  "${SERVER_ARGS[@]}" > "$ROOT/results/logs/polaris_server_$JOB.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 1 450); do
  curl -sf "http://127.0.0.1:$PORT/healthz" > /dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "server exited; see results/logs/polaris_server_$JOB.log" >&2; exit 1; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/healthz" > /dev/null || { echo "server not ready after 15 min" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

episodes() { if [[ -f "$OUT" ]]; then wc -l < "$OUT"; else echo 0; fi; }
IFS=',' read -r -a ENV_LIST <<< "$ENVS"
FAILED=()
for ENV in "${ENV_LIST[@]}"; do
  echo "=== $ARM / $ENV ($(date +%T))"
  BEFORE=$(episodes)
  set +e  # Kit can exit non-zero at shutdown after the episodes are written; the next environment still runs
  OMNI_KIT_ACCEPT_EULA=YES POLARIS_DATA_PATH="$PSRC/PolaRiS-Hub" PATH="$(dirname "$PY_POLARIS"):$PATH" \
    LD_LIBRARY_PATH="$SYSLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    "$PY_POLARIS" "$ROOT/bench/polaris/polaris_eval.py" \
    --environment "$ENV" --port "$PORT" --out "$OUT" "${EXTRA[@]}" 2>&1 | tee -a "$ROOT/results/logs/polaris_driver_$JOB.log"
  RC=${PIPESTATUS[0]}
  set -e
  if [[ $RC -ne 0 ]]; then
    echo "driver exit code $RC for $ENV"
    [[ $(episodes) -gt $BEFORE ]] || FAILED+=("$ENV")
  fi
  kill -0 "$SERVER" 2>/dev/null || { echo "server died; see results/logs/polaris_server_$JOB.log" >&2; exit 1; }
done
echo "=== done ($(date +%T)): $(episodes) episodes in $OUT; failed environments: ${FAILED[*]:-none}"
[[ ${#FAILED[@]} -eq 0 ]]
