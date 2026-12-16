#!/usr/bin/env bash
# Downloads the public openpi pi05 checkpoint and the PaliGemma tokenizer over HTTPS (no gsutil needed).
#   scripts/download_assets.sh [checkpoint_name]   (default: pi05_droid)
# Output: checkpoints/openpi/<name>/{params/,assets/}   checkpoints/paligemma_tokenizer.model
# The directory name keeps "pi05" in it: openpi's JAX->PyTorch converter selects the adaRMS
# mapping by checking for "pi05" in the checkpoint path.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:-pi05_droid}"
DEST="$ROOT/checkpoints/openpi/$NAME"
API="https://storage.googleapis.com/storage/v1/b/openpi-assets/o"
mkdir -p "$DEST"

python3 - "$API" "checkpoints/$NAME/" > "$DEST/.objects.tsv" <<'EOF'
import json, sys, urllib.parse, urllib.request
api, prefix = sys.argv[1], sys.argv[2]
token = None
while True:
    q = {"prefix": prefix, "fields": "items(name,size),nextPageToken"}
    if token:
        q["pageToken"] = token
    with urllib.request.urlopen(f"{api}?{urllib.parse.urlencode(q)}") as r:
        d = json.load(r)
    for it in d.get("items", []):
        print(f"{it['name']}\t{it['size']}")
    token = d.get("nextPageToken")
    if not token:
        break
EOF

echo "$(wc -l < "$DEST/.objects.tsv") objects -> $DEST"
fetch() {  # name size
  local rel="${1#checkpoints/$NAME/}" out
  out="$DEST/$rel"
  mkdir -p "$(dirname "$out")"
  if [[ -f "$out" && "$(stat -c %s "$out")" == "$2" ]]; then return 0; fi
  curl -sSfL --retry 5 -C - -o "$out" "https://storage.googleapis.com/openpi-assets/$1"
  [[ "$(stat -c %s "$out")" == "$2" ]] || { echo "size mismatch: $out" >&2; return 1; }
}
export -f fetch; export DEST NAME
awk -F'\t' '{print $1" "$2}' "$DEST/.objects.tsv" | xargs -P 6 -n 2 bash -c 'fetch "$0" "$1"'

TOK="$ROOT/checkpoints/paligemma_tokenizer.model"
[[ -s "$TOK" ]] || curl -sSfL --retry 5 -o "$TOK" "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
echo "done: $(du -sh "$DEST" | cut -f1) checkpoint, tokenizer $(stat -c %s "$TOK") bytes"
