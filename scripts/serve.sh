#!/usr/bin/env bash
# OpenAI-compatible vLLM server for pi0.5 (POST /pooling with {"model": ..., "data": <openpi DROID observation>}).
# Arrays in "data" are JSON lists or {"b64", "shape", "dtype"}; the response is {"data": {"actions": [[8]] * 15}}.
#   scripts/gpu_run.sh scripts/serve.sh [--port 8000] [--quantization fp8_per_channel] [...extra vllm args]
# For the lowest latency with one robot use scripts/serve_openpi_ws.py (in-process engine, openpi protocol).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${PI05_MODEL:-$ROOT/checkpoints/pi05_droid_vllm}"
COMPILATION="$(python -c 'import json; from pi05_vllm.engine import compilation_config as c; print(json.dumps(c()))')"
exec vllm serve "$MODEL" \
  --served-model-name pi05_droid \
  --runner pooling \
  --io-processor-plugin pi05_droid \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image": 2}' \
  --mm-processor-cache-gb 0 \
  --gpu-memory-utilization 0.3 \
  --compilation-config "$COMPILATION" \
  --disable-log-stats \
  "$@"
