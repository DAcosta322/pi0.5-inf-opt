#!/usr/bin/env python3
"""The LIBERO derivative arm's size limit (2026-12-19; rule in results/REPORT.md, written before any of these episodes): from the
calibration arm's episodes (bench/libero_job.sh derivcal: random placements, no size fallback), the limit at which the share of calls that
fall back, for the image change or for the size, equals i7's share on clean dev frames (21.1%, results/REPORT.md).
  python3 -I bench/libero/size_limit.py results/r2_libero_mesa/derivcal [--share 0.211] [--out f.json]
Prints a summary, then the limit alone on the last line (inf if the change fallbacks alone reach the share)."""
import argparse
import json
import math
import pathlib

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("arm_dir")
p.add_argument("--share", type=float, default=0.211)
p.add_argument("--max-change", type=float, default=0.05)
p.add_argument("--out", default="")
a = p.parse_args()
rows = [json.loads(line) for f in sorted(pathlib.Path(a.arm_dir).glob("episodes*.jsonl")) for line in f.read_text().splitlines() if line.strip()]
rows = [r for r in rows if r.get("sizes")]
if not rows:
    raise SystemExit(f"{a.arm_dir}: no episodes with sizes (an arm of --engine libero-derivative with --send-prev)")
size = np.concatenate([np.asarray(r["sizes"], np.float64) for r in rows])
moved = np.concatenate([np.asarray(r["changes"], np.float64) for r in rows])
fell = moved > a.max_change
if np.isnan(size[~fell]).any():
    raise SystemExit("a call without a change fallback has no size")
n, m = len(size), int((~fell).sum())
need = a.share * n - fell.sum()
limit = math.inf if need <= 0 else float(np.quantile(size[~fell], 1.0 - need / m))
res = {"episodes": len(rows), "calls": n, "change_fallbacks": int(fell.sum()), "share": a.share, "limit": limit,
       "fallback_share_at_limit": float(np.mean(fell | (np.nan_to_num(size, nan=0.0) > limit))),
       "size_quantiles": {q: float(np.quantile(size[~fell], q)) for q in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)},
       "success": float(np.mean([r["success"] for r in rows]))}
print(json.dumps(res, indent=1))
if a.out:
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
print(f"{limit:.4g}")  # the value the arm runs with
