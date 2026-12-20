"""a18 (2026-12-17): an export from train_distill --weights merges the adapters into the reference weights.

Every tensor of OUT whose name does not match TARGETS (a regex) must equal SRC's bit for bit (an export merged into the
deployed, dequantised FP8 weights would differ in every quantised linear); tensors that match may differ. Exit 1 on a
mismatch. Prints counts and the largest change among the adapted tensors.
  python3 -I bench/a18_check.py checkpoints/a14_s2 checkpoints/a18_smoke_k1 'expert\\.layers\\.'
"""
import json
import pathlib
import re
import sys

import torch
from safetensors import safe_open


def tensors(d: pathlib.Path) -> dict:
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    return {k: d / f for k, f in wm.items()}


def main(src: str, out: str, targets: str) -> int:
    a, b = tensors(pathlib.Path(src)), tensors(pathlib.Path(out))
    if set(a) != set(b):
        print(f"names differ: {sorted(set(a) ^ set(b))[:5]}")
        return 1
    pat, bad, same, moved, largest = re.compile(targets), [], 0, 0, 0.0
    opened = {}

    def get(path, k):
        if path not in opened:
            opened[path] = safe_open(str(path), "pt")
        return opened[path].get_tensor(k)

    for k in sorted(a):
        x, y = get(a[k], k), get(b[k], k)
        eq = x.shape == y.shape and torch.equal(x, y)
        if eq:
            same += 1
        elif pat.search(k):
            moved += 1
            largest = max(largest, float((x.float() - y.float()).abs().max()))
        else:
            bad.append(k)
    print(json.dumps({"tensors": len(a), "equal": same, "adapted_and_changed": moved, "largest_change": largest,
                      "changed_outside_targets": bad[:10], "n_changed_outside_targets": len(bad)}))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    raise SystemExit(main(*sys.argv[1:]))
