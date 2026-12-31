#!/usr/bin/env bash
# Score every candidate arm in a directory against the serving engine's lossless R1 arms (CPU only):
#   bash bench/score_r1_dir.sh <dir with cand__*.npz> [<work dir>, default <dir>/scored]
# Links results/r1's ref and null arms (R1_REF_DIR=<dir> for another frame set's, e.g. results/r1_dev) and the
# candidates into the work dir, runs scripts/dist_gate.py table there (table.json) and prints per arm the verdict and
# each subset's bounds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$(cd "$1" && pwd)"; D="${2:-$SRC/scored}"
PY="$ROOT/.venv/bin/python"
[[ -x $PY ]] || PY=python3   # the Modal image installs the venv's packages into its system Python
rm -rf "$D"
mkdir -p "$D"
if [[ -n ${R1_REF_DIR:-} ]]; then
  REF_DIR="$(cd "$R1_REF_DIR" && pwd)"
  ln -sf "$REF_DIR"/ref__lossless__*.npz "$REF_DIR"/null__lossless__*.npz "$D/"
else
  ln -sf "$ROOT/results/r1/ref__lossless__2ebc01e7b104.npz" "$ROOT/results/r1/null__lossless__2ebc01e7b104.npz" "$D/"
fi
shopt -s nullglob
cands=("$SRC"/cand__*.npz)
shopt -u nullglob
if [[ ${#cands[@]} -eq 0 ]]; then
  echo "score_r1_dir.sh: no cand__*.npz files in $SRC" >&2
  exit 1
fi
for f in "${cands[@]}"; do ln -sf "$f" "$D/"; done
CUDA_VISIBLE_DEVICES= "$PY" -I "$ROOT/scripts/dist_gate.py" table --dir "$D" --out "$D/table.json"
"$PY" -I - "$D/table.json" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))
fmt = lambda v, f: "n/a" if v is None else format(v, f)
for name, a in t["arms"].items():
    if "error" in a:
        print(name, "ERROR", a["error"])
        continue
    print(name.split("__", 1)[1], "PASS" if a["PASS"] else "fail")
    for sub, s in a["subsets"].items():
        rows = s["rows"]
        val = lambda r: rows.get(r, {}).get("bound", rows.get(r, {}).get("point"))
        sh = val("shift") or {}
        worst = max(sh, key=lambda k: abs(sh[k])) if sh else None
        sp = rows.get("spread", {})
        print(f"  {sub:9s} shift {worst} {fmt(sh.get(worst), '+.3f')} | e_mean {fmt(val('e_mean'), '.4f')} | "
              f"e_p95 {fmt(val('e_p95'), '.4f')} | ooc {fmt(val('ooc'), '+.2f')} | spread {sp.get('point')} "
              f"{sp.get('interval')} | grip {val('grip')} | switch {val('switch')} | fails {s['fails']}")
    for sub, s in (a.get("horizon_15") or {}).items():
        rows = s["rows"]
        val = lambda r: rows.get(r, {}).get("bound", rows.get(r, {}).get("point"))
        sh = val("shift") or {}
        worst = max(sh, key=lambda k: abs(sh[k])) if sh else None
        print(f"  h15:{sub:5s} shift {worst} {fmt(sh.get(worst), '+.3f')} | e_mean {fmt(val('e_mean'), '.4f')} | "
              f"ooc {fmt(val('ooc'), '+.2f')} | fails {s['fails']}")
PY
