#!/usr/bin/env python
"""Merge the LIBERO observations recorded by bench/libero/libero_eval.py --record-every (one npz per episode in
<arm dir>/frames) into one file, for calibration (scripts/calibrate_quant.py --source libero) and open-loop screens on
pi05_libero:

  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/libero_frames.py results/r2_libero/ref/frames --out data/libero_frames.npz

Per frame: image, wrist [N, 224, 224, 3] uint8 (as the client sent them), state [N, 8] float32, prompt, suite,
task_id, trial, chunk (request index in the episode), success (of the episode), episode (source file index).
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames_dir")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    files = sorted(f for f in pathlib.Path(args.frames_dir).glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"no recorded episodes in {args.frames_dir}")
    cols: dict[str, list] = {k: [] for k in ("image", "wrist", "state", "prompt", "suite", "task_id", "trial", "chunk",
                                             "success", "episode")}
    for e, f in enumerate(files):
        with np.load(f, allow_pickle=False) as z:
            n = len(z["chunk"])
            cols["image"].append(z["image"])
            cols["wrist"].append(z["wrist"])
            cols["state"].append(z["state"].astype(np.float32))
            cols["chunk"].append(z["chunk"].astype(np.int32))
            for k, dt in (("prompt", None), ("suite", None), ("task_id", np.int32), ("trial", np.int32),
                          ("success", bool)):
                v = z[k].item() if z[k].ndim == 0 else z[k]
                cols[k].append(np.full(n, v, dtype=dt) if dt is not None else np.asarray([str(v)] * n))
            cols["episode"].append(np.full(n, e, dtype=np.int32))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    path = pathlib.Path(args.out)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    trials = sorted(set(out["trial"].tolist()))
    print(f"{path}: {len(out['chunk'])} frames from {len(files)} episodes, {len(set(out['prompt'].tolist()))} tasks, "
          f"trials {trials}, episode success {np.mean([out['success'][out['episode'] == e][0] for e in range(len(files))]):.3f}")


if __name__ == "__main__":
    main()
