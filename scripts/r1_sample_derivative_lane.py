#!/usr/bin/env python
"""R1 samples of the derivative policy from its engine lane (pi05_vllm/derivative_lane.py), 2026-12-17: FP8, --ranks directions, as a robot would
run it. Same frames, noises and file layout as scripts/r1_sample_small_derivative.py (the exact derivative in PyTorch), so the two can be compared
sample by sample; no cap and no fallback here, the scorer applies them. 64 samples of a frame take about 4 s.

  python scripts/r1_sample_derivative_lane.py --student checkpoints/i7 --out results/r1_lane_i7 --arms bridge,news [--every 4] [--shard 0/3]

2026-12-19: the scene arms jump and paste (pi05_train/train_bridge.scene_pairs; --arms jump,paste), and per frame the change of SigLIP's
states per patch that the call measures (dh: |h(newest) - h(earlier)|, h1n: |h(earlier)|, [frames, 512]) for derivative_rules.scene_stat.
index: where the frame's reference samples are (jump: the clean frame's R1 position; paste: the paste set's), and its noise seeds.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--full-levers", default="schedule=euler10")
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--every", type=int, default=1, help="only every n-th frame")
    p.add_argument("--lag", type=int, default=7, help="jump: the earlier frame's images this many steps back")
    p.add_argument("--scene-frames", type=int, default=128, help="jump, paste: this many clean frames, evenly spread (128: every 4th, "
                   "R1's picks; 512: all, since the afternoon of 2026-12-19)")
    p.add_argument("--limit", type=int, default=0, help="only the shard's first n frames per arm (checks)")
    p.add_argument("--shard", default=os.environ.get("SHARD", "0/1"))
    p.add_argument("--out", required=True, help="writes <out>_<arm>_s<shard>.npz")
    args = p.parse_args()
    from pi05_train.train_bridge import eval_pairs, scene_pairs
    from pi05_vllm.change import change, sharpness
    from pi05_vllm.derivative_lane import DerivativeLane
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath
    from scripts.r1_sample import SEEDS

    si, sn = (int(x) for x in args.shard.split("/"))
    full = Pi05FastPath.from_llm(make_llm(args.model, gpu_memory_utilization=0.2), lossy=args.full_levers)
    lane = DerivativeLane(full, str(ROOT / args.student), ranks=args.ranks, cap=0.0)
    first = args.arms.split(",")[0]
    for arm in args.arms.split(","):
        if arm in ("jump", "paste"):
            items = scene_pairs(args.data, args.model, args.clean, args.scene_frames, arm, lag=args.lag,
                                stride=max(1, args.clean // args.scene_frames))
            todo = list(range(0, len(items), args.every))[si::sn]
            where = {f: items[f]["frame"] if arm == "jump" else f for f in todo}
        else:
            items = eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news", predict=True)
            todo = [f for f in list(range(0, len(items), args.every))[si::sn] if arm == first or items[f]["kind"] != "clean"]
            where = {f: f for f in todo}
        if args.limit:
            todo = todo[: args.limit]
        base, moved, dh, h1n, t0 = [], [], [], [], time.time()
        for j, f in enumerate(todo):
            it = items[f]
            eps = np.random.default_rng((SEEDS["B"], where[f])).standard_normal((args.samples, full.horizon, full.action_dim), dtype=np.float32)
            a, d = np.zeros((2, args.samples, full.horizon, 8), np.float32)
            for k in range(args.samples):
                lane.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], eps[k])
                a[k] = lane.x_old[:, :8]
                d[k, :8] = lane.call(it["new"], it["s_new"]) - a[k, :8]
            base.append(a)
            moved.append(d)
            dh.append(lane.dh.copy())
            h1n.append(lane.h1n.copy())
            if j % 16 == 0:
                print(f"{arm} {j + 1}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
        base, moved = np.stack(base), np.stack(moved)
        np.savez(f"{args.out}_{arm}_s{si}.npz", index=np.asarray([where[f] for f in todo]), kind=np.asarray([items[f]["kind"] for f in todo]),
                 cut=lane.cut, episode=np.asarray([items[f]["episode"] for f in todo]), lags=np.asarray([1]), frames=len(items), data=args.data,
                 base=base, lin1=moved, state1=np.zeros_like(moved), grip1=np.zeros_like(moved), dh=np.stack(dh), h1n=np.stack(h1n),
                 change=np.asarray([change(sharpness(items[f]["new"]), sharpness(items[f]["old"])) for f in todo]))


if __name__ == "__main__":
    main()
