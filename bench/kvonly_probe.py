#!/usr/bin/env python
"""Which Gemma layers could only project K/V (CPU, 2026-12-16)? A K/V-only layer costs about 0.02 ms instead of 0.15 and
the action expert keeps all of its layers, unlike s1, whose expert lost the layers Gemma lost. Untrained, on the pooled
near-teacher a1_pool (skip:1): d2 = squared change in actions at the same noises over the seed variance, per frame.
First each layer alone, then the least harmful ones together.
  CUDA_VISIBLE_DEVICES= python bench/kvonly_probe.py --frames 8
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--model", default=str(ROOT / "checkpoints/a1_pool"))
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--threads", type=int, default=40)
    p.add_argument("--full", default="", help="';'-separated sets of layers that stay full (A.B.C): score only these")
    p.add_argument("--out", default=str(ROOT / "results/kvonly_probe.json"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    from pi05_train.data import collate, eval_frames
    from pi05_train.model import Pi05Torch, assemble
    from pi05_train.train_distill import pool2_rows

    m = Pi05Torch(args.model, device="cpu", dtype=torch.float32)
    frames = eval_frames(ROOT / "data/droid101_dev.npz", args.teacher, args.frames)
    gen = torch.Generator().manual_seed(4321)
    items = []
    for i in range(len(frames)):
        imgs, ids, _ = collate([frames[i]])
        tok, pos = pool2_rows(m.vision(imgs.flatten(0, 1)).view(1, 512, -1), 2)
        items.append((assemble(m, tok, pos, None, ids), torch.randn(1, args.samples, m.horizon, m.action_dim, generator=gen)))

    def run(**kw) -> torch.Tensor:
        out = []
        for (h, pos, valid, _, pos0), eps in items:
            out.append(m.sample(m.prefix(h, pos, valid, **{"skip": 1, **kw}), valid, pos0, eps, "euler10")[:, :, :8, :8])
        return torch.cat(out).float()

    ref = run()
    var = ref.var(1).mean(dim=(0, 1))  # [8] seed variance per dim
    res, t0 = {}, time.time()

    def score(name: str, **kw) -> float:
        x = run(**kw)
        d2 = ((x - ref).pow(2).mean(dim=(1, 2)) / var).mean(-1)  # per frame
        res[name] = {"d2_mean": round(float(d2.mean()), 3), "d2_median": round(float(d2.median()), 3),
                     "spread": round(float((x.var(1).mean(dim=(0, 1)) / var).sqrt().mean()), 3)}
        print(f"{name:40s} {res[name]}  {time.time() - t0:.0f} s", flush=True)
        pathlib.Path(args.out).write_text(json.dumps({"frames": args.frames, "samples": args.samples, "arms": res}, indent=1))
        return res[name]["d2_median"]

    if args.full:
        for spec in args.full.split(";"):
            keep = {int(x) for x in spec.split(".")}
            score(f"full {spec}", skip=0, kv_only=frozenset(range(m.L - 1)) - keep)
        return
    for n in (2, 3, 4, 6):
        score(f"skip:{n}", skip=n)
    one = {i: score(f"kv only {i}", kv_only=frozenset([i])) for i in range(16)}
    order = sorted(one, key=one.get)
    print("least harmful first:", order, flush=True)
    for n in (2, 4, 6, 8, 10):
        s = sorted(order[:n])
        score(f"kv only {s}", kv_only=frozenset(s))
    score("kv only every other, 1-15", kv_only=frozenset(range(1, 16, 2)))


if __name__ == "__main__":
    main()
