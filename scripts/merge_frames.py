#!/usr/bin/env python
"""Merge DROID frame files (scripts/fetch_droid_frames.py) into one R1 frame set with at most K episodes per shard.

R1 takes the first 512 frames of its frame file (scripts/r1_sample.py), 4 per episode, so a file built shard by shard
draws its 128 episodes from 3-4 shards. On a second set built that way (bench/r1t2_job.sh) H2's mean shift on two
joints doubled against R1's test frames: scenes vary between shards more than the episode bootstrap admits. This merge
keeps the first K episodes of each shard, shards in ascending order, every frame of a kept episode in its original
order, so 16 shards x 8 episodes x 4 frames fill R1's 512 frames from 16 shards.
  python3 -I scripts/merge_frames.py --inputs a.npz,b.npz --per-shard 8 --out data/droid101_test3.npz
"""

from __future__ import annotations

import argparse
import re

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--inputs", required=True, help="comma-separated npz files")
    p.add_argument("--per-shard", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    parts = []
    for path in args.inputs.split(","):
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    keys = list(parts[0])
    if any(list(q) != keys for q in parts):
        raise SystemExit("the inputs hold different arrays")
    data = {k: np.concatenate([q[k] for q in parts]) for k in keys}
    src = [str(s) for s in data["source"]]
    episode = [s.split("@")[0] for s in src]
    shard = [int(re.search(r"tfrecord-(\d+)-of", s).group(1)) for s in src]
    order: dict[int, list[str]] = {}
    for sh, ep in zip(shard, episode):
        eps = order.setdefault(sh, [])
        if ep not in eps:
            eps.append(ep)
    keep_eps = {ep for sh in order for ep in order[sh][: args.per_shard]}
    rows = [i for sh in sorted(order) for i in range(len(src)) if shard[i] == sh and episode[i] in keep_eps]
    out = {k: v[rows] for k, v in data.items()}
    np.savez_compressed(args.out, **out)
    per = {sh: min(len(order[sh]), args.per_shard) for sh in sorted(order)}
    print(f"{len(rows)} frames from {len(keep_eps)} episodes of {len(order)} shards -> {args.out}; episodes per shard {per}")


if __name__ == "__main__":
    main()
