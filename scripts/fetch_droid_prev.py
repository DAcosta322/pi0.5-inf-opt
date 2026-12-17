#!/usr/bin/env python
"""The frame one step (1/15 s) before every frame of existing DROID sets (2026-12-16; for the prepared track, whose Gemma
runs on the earlier frame). Reads each set's "source" strings ("<shard>#<episode>@<t>/<n>"), downloads those DROID 1.0.1
shards again (MD5-checked, deleted once parsed) and stores frame max(t - 1, 0):

  python3 -I scripts/fetch_droid_prev.py --sets data/droid_train,data/droid_train2,data/droid101_dev.npz,data/droid101_test.npz

  data/droid_train/<shard>.npz  -> data/droid_train_prev/<shard>.npz   (same rows in the same order)
  data/droid101_dev.npz         -> data/droid101_dev_prev.npz          (same rows in the same order)

Arrays as scripts/fetch_droid_train.py writes them (JPEG blobs, joint, gripper, source of the *newest* frame), so row i is
the predecessor of row i. Finished shards are skipped, so an interrupted run resumes.

--lag N stores frame max(t - N, 0) instead, in ..._prevN (b3's training pairs with more motion between the frames).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_droid_frames import DATASETS, PREFIX, parse_example, tfrecords  # noqa: E402
from fetch_droid_train import download, pack  # noqa: E402

SOURCE = re.compile(r"droid_101-train\.tfrecord-(\d{5})-of-02048#(\d+)@(\d+)/(\d+)")


def previous(shard: int, want: dict[int, list[tuple[int, int]]], raw: str, lag: int = 1) -> dict[tuple[int, int], tuple]:
    """{(episode, t): (exterior JPEG, wrist JPEG, joint, gripper) of frame max(t - lag, 0)} for want = {episode: [(t, n)]}."""
    base, template = DATASETS["droid_101"]
    name = template.format(shard)
    path = download(base + name, pathlib.Path(raw) / name)
    out = {}
    for ep, record in enumerate(tfrecords(path)):
        if ep not in want:
            continue
        ex = parse_example(record)
        ext, wrist = ex[PREFIX + "exterior_image_1_left"], ex[PREFIX + "wrist_image_left"]
        joints = np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(len(ext), 7)
        grip = np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(len(ext), 1)
        for t, n in want[ep]:
            if n != len(ext):
                raise ValueError(f"shard {shard} episode {ep}: {len(ext)} steps, the source says {n}")
            s = max(t - lag, 0)
            out[ep, t] = (bytes(ext[s]), bytes(wrist[s]), joints[s], grip[s])
    path.unlink()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", required=True, help="comma-separated: training directories and eval .npz files")
    p.add_argument("--raw", default="/tmp/droid_prev_raw")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--lag", type=int, default=1, help="steps before the set's frame")
    args = p.parse_args()
    if args.lag < 1:
        raise SystemExit("--lag: 1 or more")
    suffix = "_prev" + ("" if args.lag == 1 else str(args.lag))
    pathlib.Path(args.raw).mkdir(parents=True, exist_ok=True)
    files = []  # (input, output)
    for s in args.sets.split(","):
        path = ROOT / s
        if path.is_dir():
            out = path.with_name(path.name + suffix)
            out.mkdir(exist_ok=True)
            files += [(f, out / f.name) for f in sorted(path.glob("*.npz")) if not f.name.endswith(".tmp.npz")]
        else:
            files.append((path, path.with_name(path.stem + suffix + ".npz")))
    files = [(a, b) for a, b in files if not b.exists()]
    rows, shards_of, want = {}, {}, collections.defaultdict(lambda: collections.defaultdict(list))
    for a, _ in files:
        with np.load(a) as z:
            src = [str(x) for x in z["source"]]
        keys = [tuple(int(x) for x in SOURCE.fullmatch(x).groups()) for x in src]
        rows[a] = (src, keys)
        shards_of[a] = {k[0] for k in keys}
        for sh, ep, t, n in keys:
            want[sh][ep].append((t, n))
    print(f"{len(files)} files to write, {len(want)} shards to read", flush=True)
    t0, got, missing = time.time(), {}, {a: set(s) for a, s in shards_of.items()}
    with cf.ProcessPoolExecutor(args.workers) as pool:
        # Submitted in the files' order, so a file's shards finish close together and its frames leave memory early.
        order = list(dict.fromkeys(s for a, _ in files for s in sorted(shards_of[a])))
        futs = {pool.submit(previous, s, {e: list(v) for e, v in want[s].items()}, args.raw, args.lag): s for s in order}
        for done, fut in enumerate(cf.as_completed(futs), 1):
            s = futs[fut]
            got[s] = fut.result()
            for a, b in files:
                if s not in missing[a]:
                    continue
                missing[a].discard(s)
                if missing[a]:
                    continue
                src, keys = rows[a]
                fr = [got[sh][ep, t] for sh, ep, t, _ in keys]
                ext, ext_off = pack([x[0] for x in fr])
                wrist, wrist_off = pack([x[1] for x in fr])
                tmp = b.with_suffix(".tmp.npz")
                np.savez(tmp, ext_jpeg=ext, ext_off=ext_off, wrist_jpeg=wrist, wrist_off=wrist_off,
                         joint=np.asarray([x[2] for x in fr]), gripper=np.asarray([x[3] for x in fr]), source=np.asarray(src))
                tmp.replace(b)
            for sh in [sh for sh in got if not any(sh in m for m in missing.values())
                       and not any(missing[a] and sh in shards_of[a] for a in missing)]:
                del got[sh]
            if done % 10 == 0 or done == len(futs):
                print(f"{done}/{len(futs)} shards, {sum(b.exists() for _, b in files)}/{len(files)} files, "
                      f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
