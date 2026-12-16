#!/usr/bin/env python
"""Pack LIBERO episodes recorded with JPEG images (bench/libero/libero_eval.py --record-jpeg Q, one npz per episode in
<arm dir>/frames) into training shards in data/droid_train's layout, for pi05_train on pi05_libero:

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I scripts/libero_train_shards.py results/libero_collect/frames \
      --out data/libero_train [--per-shard 2048] [--delete]

Per shard (<out>/<index>.npz): ext_jpeg/ext_off (the agent view) and wrist_jpeg/wrist_off (byte arrays and offsets
[N + 1]), state [N, 8], prompt [N], source [N] ("<episode file>@<chunk>"), success [N] (of the episode) and
format = "libero", which pi05_train.data.train_frames() reads to pick LiberoTrainFrames. Shards are written through a
temporary file; --delete removes each episode file once its shard is written.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np


def concat_blobs(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """[(blob, offsets)] -> one blob and offsets [sum N + 1]."""
    blobs, offs, base = [], [np.zeros(1, np.int64)], 0
    for blob, off in parts:
        blobs.append(blob[off[0]: off[-1]])
        offs.append(off[1:] - off[0] + base)
        base += int(off[-1] - off[0])
    return (np.concatenate(blobs) if blobs else np.zeros(0, np.uint8)), np.concatenate(offs)


def write_shard(path: pathlib.Path, eps: list[tuple[str, dict]]) -> int:
    ext = concat_blobs([(e["image_jpeg"], e["image_off"]) for _, e in eps])
    wrist = concat_blobs([(e["wrist_jpeg"], e["wrist_off"]) for _, e in eps])
    n = [len(e["chunk"]) for _, e in eps]
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(str(tmp), ext_jpeg=ext[0], ext_off=ext[1], wrist_jpeg=wrist[0], wrist_off=wrist[1],
             state=np.concatenate([e["state"] for _, e in eps]).astype(np.float32),
             prompt=np.array([str(e["prompt"]) for _, e in eps for _ in range(len(e["chunk"]))]),
             source=np.array([f"{name}@{int(c)}" for name, e in eps for c in e["chunk"]]),
             success=np.concatenate([np.full(k, bool(e["success"])) for k, (_, e) in zip(n, eps)]),
             format=np.array("libero"))
    tmp.replace(path)
    return sum(n)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--per-shard", type=int, default=2048, help="frames per shard (whole episodes)")
    p.add_argument("--delete", action="store_true", help="remove each episode file once its shard is written")
    args = p.parse_args()

    files = sorted(f for f in pathlib.Path(args.frames_dir).glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"no recorded episodes in {args.frames_dir}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard, pending, frames, done_files = len(list(out.glob("*.npz"))), [], 0, []
    for f in files:
        z = np.load(f)
        if "image_jpeg" not in z.files:
            raise SystemExit(f"{f.name}: no JPEG images (record with --record-jpeg)")
        pending.append((f.stem, {k: z[k] for k in z.files}))
        done_files.append(f)
        if sum(len(e["chunk"]) for _, e in pending) >= args.per_shard:
            frames += write_shard(out / f"{shard:05d}.npz", pending)
            shard += 1
            if args.delete:
                for g in done_files:
                    g.unlink()
            pending, done_files = [], []
    if pending:
        frames += write_shard(out / f"{shard:05d}.npz", pending)
        shard += 1
        if args.delete:
            for g in done_files:
                g.unlink()
    print(f"{frames} frames from {len(files)} episodes in {shard} shards under {out}")


if __name__ == "__main__":
    main()
