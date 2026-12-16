#!/usr/bin/env bash
# Convert checkpoints/openpi/<name> into checkpoints/<name>_vllm (see convert_checkpoint.py).
#   scripts/convert_checkpoint.sh [name] [finalize args...]
#   pi05_libero: scripts/convert_checkpoint.sh pi05_libero --asset-id physical-intelligence/libero \
#                  --action-horizon 10 --robot-action-dim 7 --discrete-state-input 0 --observation-format libero
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:-pi05_droid}"
shift || true
DTYPE="${DTYPE:-bfloat16}"
SRC="$ROOT/checkpoints/openpi/$NAME"
OUT="$ROOT/checkpoints/${NAME}_vllm"

JAX_PLATFORMS=cpu "$ROOT/.venv-openpi/bin/python" "$ROOT/scripts/convert_checkpoint.py" weights \
  --src "$SRC" --out "$OUT" --dtype "$DTYPE"
"$ROOT/.venv/bin/python" "$ROOT/scripts/convert_checkpoint.py" finalize \
  --src "$SRC" --out "$OUT" --tokenizer "$ROOT/checkpoints/paligemma_tokenizer.model" "$@"
