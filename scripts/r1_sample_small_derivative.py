#!/usr/bin/env python
"""R1 samples of the derivative policy with a small model's derivative (train_diff.py --derivative K), PyTorch bf16, 2026-12-17.

  between calls   the original model, 10 steps, on the frame 1/15 s earlier (predicted state in the prompt); the small model's derivative there
  on a call       SigLIP's first K layers of the small model on the newest frame, the derivative's product, and with --extra the state's parts
Only those K layers see the newest frame. The derivative comes from forward-mode differentiation, the same product as the stored one.
Writes the parts that bench/derivative_score.py puts together (caps, fallback to H2): base, lin1 (everything added to it), state1 = 0.

  python scripts/r1_sample_small_derivative.py --student checkpoints/i6 --out results/r1_dev_i6 --arms bridge,news [--shard 0/2]
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--shard", default=os.environ.get("SHARD", "0/1"))
    p.add_argument("--out", required=True, help="writes <out>_<arm>_s<shard>.npz")
    args = p.parse_args()
    from pi05_train.model import Pi05Torch
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_diff import DiffStudent, finished
    from pi05_vllm.change import change, sharpness
    from scripts.r1_sample import SEEDS

    si, sn = (int(x) for x in args.shard.split("/"))
    teacher = Pi05Torch(args.model)
    st = DiffStudent(args.student, "pool2", 0.7, dstep=0.0)
    if not st.cut or st.rows != "same":
        raise SystemExit(f"{args.student}: not a --derivative checkpoint with --rows same")
    first = args.arms.split(",")[0]
    for arm in args.arms.split(","):
        items = eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news", predict=True)
        todo = [f for f in range(si, len(items), sn) if arm == first or items[f]["kind"] != "clean"]
        base, moved, t0 = [], [], time.time()
        for i in range(0, len(todo), args.batch):
            at = todo[i: i + args.batch]
            b = to_device(collate([items[f] for f in at]), teacher.device)
            eps = torch.from_numpy(np.stack([np.random.default_rng((SEEDS["B"], f)).standard_normal(
                (args.samples, teacher.horizon, teacher.action_dim), dtype=np.float32) for f in at])).to(teacher.device)
            x_old = finished(teacher, b["old"], b["ids"], eps)
            x = st.correct(x_old, eps, b["new"], b["ids_new"], b["old"], b["ids"], states=b)
            d = (x - st.start(x_old))[..., :8].float()
            base.append(x_old[..., :8].float().cpu().numpy())
            moved.append(torch.cat([d, d[:, :, -1:]], dim=2).cpu().numpy())  # the last row, which no call returns, as the one before
            if i // args.batch % 16 == 0:
                print(f"{arm} {i + len(at)}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
        base, moved = np.concatenate(base), np.concatenate(moved)
        np.savez(f"{args.out}_{arm}_s{si}.npz", index=np.asarray(todo), kind=np.asarray([items[f]["kind"] for f in todo]), cut=st.cut,
                 episode=np.asarray([items[f]["episode"] for f in todo]), lags=np.asarray([1]), frames=len(items), data=args.data, base=base,
                 lin1=moved, state1=np.zeros_like(moved), grip1=np.zeros_like(moved),
                 change=np.asarray([change(sharpness(items[f]["new"]), sharpness(items[f]["old"])) for f in todo]))


if __name__ == "__main__":
    main()
