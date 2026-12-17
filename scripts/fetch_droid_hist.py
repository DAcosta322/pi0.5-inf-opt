#!/usr/bin/env python
"""The robot's states just before every frame of existing DROID sets (2026-12-16; the prepared track predicts the next state
from them for the prompt it runs between calls). Same inputs as scripts/fetch_droid_prev.py; one small file per set file:

  data/droid_train/<shard>.npz -> data/droid_train_hist/<shard>.npz;  data/droid101_dev.npz -> data/droid101_dev_hist.npz

  state   [rows, 4, 8] float64: joint (7) and gripper (1) positions of frames t, t - 1, t - 2, t - 3 (the first frame before 0)
  source  [rows], as in the set
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_droid_frames import DATASETS, PREFIX, parse_example, tfrecords  # noqa: E402
from fetch_droid_prev import SOURCE  # noqa: E402
from fetch_droid_train import download  # noqa: E402

LAGS = 4


def history(shard: int, want: dict[int, list[tuple[int, int]]], raw: str) -> dict[tuple[int, int], np.ndarray]:
    base, template = DATASETS["droid_101"]
    name = template.format(shard)
    path = download(base + name, pathlib.Path(raw) / name)
    out = {}
    for ep, record in enumerate(tfrecords(path)):
        if ep not in want:
            continue
        ex = parse_example(record)
        n_steps = len(ex[PREFIX + "exterior_image_1_left"])
        s = np.concatenate([np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(n_steps, 7),
                            np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(n_steps, 1)], axis=1)
        for t, n in want[ep]:
            if n != n_steps:
                raise ValueError(f"shard {shard} episode {ep}: {n_steps} steps, the source says {n}")
            out[ep, t] = s[[max(t - k, 0) for k in range(LAGS)]]
    path.unlink()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", required=True, help="comma-separated: training directories and eval .npz files")
    p.add_argument("--raw", default="/tmp/droid_hist_raw")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    pathlib.Path(args.raw).mkdir(parents=True, exist_ok=True)
    files = []
    for s in args.sets.split(","):
        path = ROOT / s
        if path.is_dir():
            out = path.with_name(path.name + "_hist")
            out.mkdir(exist_ok=True)
            files += [(f, out / f.name) for f in sorted(path.glob("*.npz")) if not f.name.endswith(".tmp.npz")]
        else:
            files.append((path, path.with_name(path.stem + "_hist.npz")))
    rows, want = {}, collections.defaultdict(lambda: collections.defaultdict(set))
    for a, b in files:
        if b.exists():
            continue
        with np.load(a) as z:
            src = [str(x) for x in z["source"]]
            joint = z["joint"] if "joint" in z.files else z["joint_position"]
        rows[a, b] = (src, [tuple(int(x) for x in SOURCE.fullmatch(x).groups()) for x in src], joint)
        for sh, ep, t, n in rows[a, b][1]:
            want[sh][ep].add((t, n))
    print(f"{len(rows)} files to write, {len(want)} shards to read", flush=True)
    t0, got = time.time(), {}
    with cf.ProcessPoolExecutor(args.workers) as pool:
        futs = {pool.submit(history, s, {e: sorted(v) for e, v in want[s].items()}, args.raw): s for s in sorted(want)}
        for done, fut in enumerate(cf.as_completed(futs), 1):
            got[futs[fut]] = fut.result()
            if done % 20 == 0 or done == len(futs):
                print(f"{done}/{len(futs)} shards, {time.time() - t0:.0f} s", flush=True)
    for (_, b), (src, keys, joint) in rows.items():
        state = np.stack([got[sh][ep, t] for sh, ep, t, _ in keys])
        if not np.array_equal(state[:, 0, :7], joint):
            raise ValueError(f"{b}: lag 0 is not the set's own state")
        tmp = b.with_suffix(".tmp.npz")
        np.savez(tmp, state=state, source=np.asarray(src))
        tmp.replace(b)
    print(f"wrote {len(rows)} files", flush=True)


if __name__ == "__main__":
    main()
