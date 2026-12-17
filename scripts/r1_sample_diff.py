#!/usr/bin/env python
"""R1 arms of the difference policy (bench/diff_probe.py), PyTorch bf16, 2026-12-17. Frames, noises and file layout are
scripts/r1_sample_bridge.py's.

  between calls   the original model, 10 steps, on the frame 1/15 s earlier (predicted state in the prompt): x_old, read one step late;
                  S, one expert pass at time t on the same frame: S(old)
  on a call       S on the newest frame, whole:  x = x_old + g (S(new) - S(old)),  S(f) = x_t - t v_S(x_t, t, f),  x_t = (1-t) x_old + t noise
  --arms bridge (a perturbation that lasts), news (it starts with the newest frame)

  python scripts/r1_sample_diff.py --student checkpoints/a1_pool --tokens pool2 --time 0.7 --out-dir results/r1_dev_diff_pool
"""

from __future__ import annotations

import argparse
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
    p.add_argument("--tokens", default="pool2", choices=("pool2", "all"))
    p.add_argument("--time", type=float, default=0.7)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--mean", default=None, choices=("", "avg", "input"), help="train_diff.py --mean (default: the checkpoint's)")
    p.add_argument("--group", type=int, default=0, help="samples per correction with --mean (default: the checkpoint's, or 8)")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    from pi05_train import reuse as reuse_lib
    from pi05_train.model import Pi05Torch, assemble, pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_distill import pool2_rows
    from pi05_vllm.change import change, sharpness
    from pi05_vllm.openpi_compat import load_norm_stats
    from scripts.r1_sample import SEEDS

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m, s = (Pi05Torch(d, device="cuda", dtype=torch.bfloat16) for d in (args.model, args.student))
    note, t = s.cfg.get("distilled") or {}, args.time
    skip = int(note.get("skip", 0))
    mean, group = note.get("mean", "") if args.mean is None else args.mean, args.group or int(note.get("group", 8))
    sets = reuse_lib.parse(note["reuse"], s.VL, s.L - 1 - skip) if note.get("reuse") else None  # pi05_train/reuse.py
    if sets and args.tokens != "pool2":
        raise SystemExit("a checkpoint with layer reuse is sampled with --tokens pool2")
    stats = load_norm_stats(pathlib.Path(args.model) / m.cfg.get("norm_stats_file", "norm_stats.json"))["actions"]

    def student(imgs, ids):
        if args.tokens == "all":
            h, pos, valid, pos0 = pack_prefix(s, imgs, ids)
        else:
            rows = pool2_rows(s.vision(imgs.flatten(0, 1)).view(len(ids), 512, -1), 2)
            h, pos, valid, _, pos0 = assemble(s, rows[0], rows[1], None, ids)
        return s.prefix(h, pos, valid, skip=skip), valid, pos0

    for arm in args.arms.split(","):
        t0, items = time.time(), eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news", predict=True)
        acts = np.empty((len(items), args.samples, m.horizon, 8), np.float32)
        for i in range(0, len(items), args.batch):
            b = to_device(collate(items[i: i + args.batch]), m.device)
            eps = torch.from_numpy(np.stack([np.random.default_rng((SEEDS["B"], f)).standard_normal(
                (args.samples, m.horizon, m.action_dim), dtype=np.float32) for f in range(i, i + len(b["ids"]))])).to(m.device)
            e = torch.roll(eps, 1, dims=2)
            h, pos, valid, pos0 = pack_prefix(m, b["old"], b["ids"])
            x = m.sample(m.prefix(h, pos, valid), valid, pos0, e, "euler10")
            xt = (1 - t) * x + t * e
            if mean == "input":  # one pass per group, on its mean finished actions
                xt = (1 - t) * x.unflatten(1, (-1, group)).mean(2)
            tt = torch.full(xt.shape[:2], t, device=m.device)
            if sets:
                new, old = reuse_lib.passes(s, skip, sets, lambda tok: pool2_rows(tok, 2), b["new"], b["ids_new"], b["old"], b["ids"])
            else:
                old, new = student(b["old"], b["ids"]), student(b["new"], b["ids_new"])
            v_old, v_new = s.velocity(*old, xt, tt), s.velocity(*new, torch.roll(xt, -1, dims=2), tt)
            d = v_new[:, :, :-1] - v_old[:, :, 1:]
            if mean:
                d = (d if mean == "input" else d.unflatten(1, (-1, group)).mean(2)).repeat_interleave(group, dim=1)
            y = (x[:, :, 1:] - args.gain * t * d).float().cpu().numpy()
            y = np.concatenate([y, np.repeat(y[:, :, -1:], m.horizon - y.shape[2], axis=2)], axis=2)  # 15 steps, as stored
            acts[i: i + len(y)] = stats.unnormalize(y)[..., :8]
        label = f"diff_{arm}+t={t:g}+gain={args.gain:g}" + (f"+{mean}{group}" if mean else "")
        path = out_dir / f"cand__{label}__000000000000.npz"
        np.savez(path.with_suffix(".tmp.npz"), robot=acts, episode=np.asarray([it["episode"] for it in items]),
                 kind=np.asarray([it["kind"] for it in items]), frame=np.asarray([it["frame"] for it in items]),
                 label=label, digest="000000000000", seeds="B", samples=args.samples, data=args.data,
                 change=np.asarray([change(sharpness(it["new"]), sharpness(it["old"])) for it in items]))
        path.with_suffix(".tmp.npz").replace(path)
        print(f"{path.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
