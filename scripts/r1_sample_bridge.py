#!/usr/bin/env python
"""R1 arms of the prepared track (pi05_train/bridge.py), sampled with the PyTorch model (bf16), 2026-12-16. Frames, noises and
file layout are scripts/r1_sample.py's, so bench/score_r1_dir.sh scores them against the serving engine's lossless arms.

  --arms bridge      the trained policy; a perturbed frame's predecessor has the same perturbation (a lasting change)
         news        the same, but the perturbation starts with the newest frame: the earlier frame is clean
         stale1      no network: the earlier frame's K/V, the one-pass expert of --adapter, read late
         stale10     no network: the original model on the earlier frame, 10 steps, read late
         now1        the one-pass expert of --adapter on the newest frame (a check against the engine's arm)

  python scripts/r1_sample_bridge.py --bridge results/train/b1/bridge.pt --arms bridge,news --out-dir results/r1_b1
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
    p.add_argument("--bridge", default="", help="train_bridge.py's bridge.pt (arms bridge, news)")
    p.add_argument("--adapter", default="", help="a one-pass expert adapter.pt (arms stale1, now1)")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_test.npz"))
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--noise", type=float, default=1.0, help="scale of the starting noise (the gripper's stays 1)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    from pi05_train.bridge import load_bridge
    from pi05_train.distill import LoRA
    from pi05_train.model import Pi05Torch, pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, plain, to_device
    from pi05_vllm.openpi_compat import load_norm_stats
    from scripts.r1_sample import SEEDS

    arms = args.arms.split(",")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    br = load_bridge(args.bridge, args.model) if {"bridge", "news"} & set(arms) else None
    m = br.m if br else Pi05Torch(args.model)
    if args.adapter:
        st = torch.load(args.adapter, map_location="cpu", weights_only=False)["lora"]
        one_pass = LoRA.from_state(m, st)
    stats = load_norm_stats(pathlib.Path(args.model) / m.cfg.get("norm_stats_file", "norm_stats.json"))["actions"]
    robot, lora_br = int(m.cfg.get("robot_action_dim", 8)), m.lora
    for arm in arms:
        t0, items = time.time(), eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news",
                                             predict=br is not None and br.cfg.predict)
        if arm in ("stale1", "now1"):
            one_pass.install(m)
        elif arm in ("bridge", "news"):
            m.lora = lora_br
        acts = np.empty((len(items), args.samples, m.horizon, robot), np.float32)
        for i in range(0, len(items), args.batch):
            b = to_device(collate(items[i: i + args.batch]), m.device)
            eps = np.stack([np.random.default_rng((SEEDS["B"], f)).standard_normal(
                (args.samples, m.horizon, m.action_dim), dtype=np.float32) for f in range(i, i + len(b["ids"]))])
            if args.noise != 1.0:
                keep = eps[..., 7].copy()
                eps *= args.noise
                eps[..., 7] = keep
            eps = torch.from_numpy(eps).to(m.device)
            if arm in ("bridge", "news"):
                prep = br.prepare(b["old"], b["ids"])
                kv, cond = br.correct(prep, b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"])
                x = br.act(kv, prep, eps, cond)
            else:
                late, new = int(arm != "now1"), arm == "now1"
                h, pos, valid, pos0 = pack_prefix(m, b["new" if new else "old"], b["ids_new" if new else "ids"])
                kv = m.prefix(h, pos, valid, skip=0 if arm == "stale10" else 1)
                e = torch.roll(eps, late, dims=2)
                if arm == "stale10":
                    with plain(m) as t:
                        x = t.sample(kv, valid, pos0, e, "euler10")[:, :, late:]
                else:
                    x = (e - m.velocity(kv, valid, pos0, e, torch.ones(e.shape[:2], device=m.device)))[:, :, late:]
            x = x.float().cpu().numpy()
            x = np.concatenate([x, np.repeat(x[:, :, -1:], m.horizon - x.shape[2], axis=2)], axis=2)  # 15 steps, as stored
            acts[i: i + len(x)] = stats.unnormalize(x)[..., :robot]
        label = f"prepared_{arm}" + (f"+noise={args.noise}" if args.noise != 1.0 else "")
        path = out_dir / f"cand__{label}__000000000000.npz"
        np.savez(path.with_suffix(".tmp.npz"), robot=acts, episode=np.asarray([it["episode"] for it in items]),
                 kind=np.asarray([it["kind"] for it in items]), frame=np.asarray([it["frame"] for it in items]),
                 label=label, digest="000000000000", seeds="B", samples=args.samples, data=args.data)
        path.with_suffix(".tmp.npz").replace(path)
        print(f"{path.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
