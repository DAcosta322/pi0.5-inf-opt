#!/usr/bin/env python
"""R1 (scripts/dist_gate.py compare) on a subset of a sample set's frames: the frames another file indexes (its "index"), e.g. the 128 frames of
the jump arm (2026-12-19: what A17 alone and the null give on the scene arms' frames, the floor those arms are judged against).
  python bench/subset_gate.py results/r1_lane_i7_jump_s0.npz,results/r1_lane_i7_jump_s1.npz,results/r1_lane_i7_jump_s2.npz \
      results/r1_dev/ref__*.npz <candidate.npz> --null results/r1_dev/null__*.npz --out results/check/jump_gate_a17.json"""
import argparse
import glob
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("index_files")
p.add_argument("ref")
p.add_argument("cand")
p.add_argument("--null", required=True)
p.add_argument("--frames-file", default=str(ROOT / "data/droid101_dev.npz"))
p.add_argument("--out", required=True)
a = p.parse_args()
idx = np.unique(np.concatenate([np.load(f)["index"] for f in a.index_files.split(",")]).astype(int))
with tempfile.TemporaryDirectory() as d:
    paths = []
    for name, f in (("ref", a.ref), ("cand", a.cand), ("null", a.null)):
        f = glob.glob(f)[0]
        z = dict(np.load(f, allow_pickle=False))
        n = len(z["robot"]) if "robot" in z else None
        sub = {k: (v[idx] if hasattr(v, "shape") and v.ndim and n is not None and len(v) == n else v) for k, v in z.items()}
        out = pathlib.Path(d) / f"{name}.npz"
        np.savez(out, **sub)
        paths.append(str(out))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/dist_gate.py"), "compare", paths[0], paths[1], "--null", paths[2],
                        "--frames-file", a.frames_file, "--out", a.out], capture_output=True, text=True)
    print(r.stdout[-400:], r.stderr[-800:])
res = json.load(open(a.out))
print(f"{len(idx)} frames; PASS {res['PASS']}")
