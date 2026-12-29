#!/usr/bin/env python
"""Do new lane samples compute what saved ones did? (2026-12-19: the leaner prepare() and the Δh norms in the call graph must not change the
lane's function.)
  python bench/lane_equal.py results/check/lane_i7_bridge_s0.npz results/r1_lane_i7_bridge_s0.npz
Compares base and lin1 of the frames both files hold (by index). base (the original model's lane) must be bitwise equal. lin1 (the
correction) follows the FP8 prefix backward's rounding, which depends on the process's history (what was captured or compiled before the
first prepare): one bf16 step in one entry of h1 moves nearly every entry of J (bench/lane_sensitivity.py), and job verify's lin1 was
0.0044 off job dr1_i7's at scale 0.415 with this check's code unchanged. So lin1 passes if bitwise equal, or if its effect on the action
samples (base + lin1, per frame) is below --max-shift of their spread in R1's terms: the mean's shift and the spread's change, each over
the samples' standard deviation, at every row and dimension (R1's shift-bound limit is 0.05; job verify: 0.0026 and 0.0035).
Also printed, descriptive only (2026-12-19, after job verify2's 0.024): the effect in R1's own units, the per-frame mean over samples and
the first 8 rows of the difference over the pooled within-frame sd per dimension (dist_gate's mean shift): its largest value on any frame
(r1_frame_shift_max) and the largest over dimensions of its mean over the frames (r1_shift_mean)."""
import argparse
import json
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("new")
p.add_argument("old")
p.add_argument("--max-shift", type=float, default=0.01, help="the largest |mean shift| or |sd change| over the samples' sd")
a = p.parse_args()
new, old = np.load(a.new), np.load(a.old)
pos = {int(i): k for k, i in enumerate(old["index"])}
rows = [(k, pos[int(i)]) for k, i in enumerate(new["index"]) if int(i) in pos]
if not rows:
    raise SystemExit("no common frames")
pick = lambda z, key, which: z[key][[r[which] for r in rows]].astype(np.float64)  # noqa: E731
base_n, base_o, lin_n, lin_o = pick(new, "base", 0), pick(old, "base", 1), pick(new, "lin1", 0), pick(old, "lin1", 1)
n = min(base_n.shape[1], base_o.shape[1])  # samples both hold
base_n, base_o, lin_n, lin_o = base_n[:, :n], base_o[:, :n], lin_n[:, :n], lin_o[:, :n]
out = {"frames": len(rows), "samples": n, "base_equal": bool(np.array_equal(base_n, base_o)), "lin1_equal": bool(np.array_equal(lin_n, lin_o)),
       "lin1_max_diff": float(np.abs(lin_n - lin_o).max()), "lin1_scale": float(np.abs(lin_o).max())}
act_n, act_o = base_n + lin_n, base_o + lin_o
sd = np.maximum(act_o.std(axis=1), 1e-6)
out["mean_shift_over_sd"] = float((np.abs(act_n.mean(1) - act_o.mean(1)) / sd).max())
out["sd_change_over_sd"] = float((np.abs(act_n.std(1) - act_o.std(1)) / sd).max())
d8 = (act_n - act_o)[:, :, :8, :8]
pooled = np.sqrt(act_o[:, :, :8, :8].var(axis=1).mean(axis=(0, 1)))  # per dimension, as dist_gate's seed_std
per_frame = d8.mean(axis=(1, 2)) / pooled  # [frames, 8]
out["r1_frame_shift_max"] = float(np.abs(per_frame).max())
out["r1_shift_mean"] = float(np.abs(per_frame.mean(axis=0)).max())
if "change" in new.files and "change" in old.files:
    out["change_equal"] = bool(np.array_equal(new["change"][[k for k, _ in rows]], old["change"][[j for _, j in rows]]))
ok = out["base_equal"] and (out["lin1_equal"] or max(out["mean_shift_over_sd"], out["sd_change_over_sd"]) <= a.max_shift)
print(json.dumps(out, indent=1))
print("PASS" if ok else "FAIL", f"(base bitwise; lin1 bitwise or within {a.max_shift} of the samples' sd)")
sys.exit(0 if ok else 1)
