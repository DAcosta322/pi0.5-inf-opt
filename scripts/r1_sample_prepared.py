#!/usr/bin/env python
"""R1 arms of the prepared policy as the engine serves it (pi05_vllm/prepared.py beside a full lane such as H2), 2026-12-17.
Frames, noises and file layout are scripts/r1_sample_bridge.py's, whose PyTorch arms leave out the engine's FP8 and kernels.

  prepared_<arm>                 call() on every frame; arm: bridge (a change that lasts) or news (it starts with the newest frame)
  prepared_<arm>+full@<limit>    frames whose images changed by more than <limit> (pi05_vllm/change.py) take the full lane, as
                                 call_or_full() does; "to_full" in the file says which
  full                           the full lane on every frame (to score other limits later)

  python scripts/r1_sample_prepared.py --bridge checkpoints/b3/bridge.pt --data data/droid101_dev.npz --out-dir results/r1_dev_b3e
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
H2 = "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bridge", required=True, help="written by pi05_train/bridge.py export(), with the expert")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--lane", default=H2, help="the full model's configuration")
    p.add_argument("--data", required=True)
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--limits", default="0.08", help="comma list of change limits")
    p.add_argument("--noise", type=float, default=1.0, help="PreparedLane's noise scale (the full lane keeps its own)")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    from pi05_train.train_bridge import eval_pairs
    from pi05_vllm.change import change, sharpness
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath
    from pi05_vllm.openpi_compat import load_norm_stats
    from pi05_vllm.prepared import PreparedLane
    from scripts.r1_sample import SEEDS

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm(args.model)
    lane = Pi05FastPath.from_llm(llm, lossy=args.lane)
    fast = PreparedLane(lane, args.bridge, noise=args.noise)
    stats = load_norm_stats(pathlib.Path(args.model) / "norm_stats.json")["actions"]
    noise = lambda f: np.random.default_rng((SEEDS["B"], f)).standard_normal(  # noqa: E731
        (args.samples, lane.horizon, lane.action_dim), dtype=np.float32)

    def save(label: str, robot: np.ndarray, items: list, **extra) -> None:
        if args.noise != 1.0 and label != "full":
            label += f"+noise={args.noise:g}"
        path = out_dir / f"cand__{label}__000000000000.npz"
        np.savez(path.with_suffix(".tmp.npz"), robot=robot, episode=np.asarray([it["episode"] for it in items]),
                 kind=np.asarray([it["kind"] for it in items]), frame=np.asarray([it["frame"] for it in items]),
                 label=label, digest="000000000000", seeds="B", samples=args.samples, data=args.data, **extra)
        path.with_suffix(".tmp.npz").replace(path)

    full = None
    for arm in args.arms.split(","):
        items = eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news",
                           predict=fast.cfg["predict"])
        if full is None:  # the newest frames are the same in every arm
            t0, full = time.time(), np.empty((len(items), args.samples, lane.horizon, 8), np.float32)
            for f, it in enumerate(items):
                full[f] = stats.unnormalize(lane.infer_many(it["new"], it["ids_new"], noise(f)))[..., :8]
            save("full", full, items, lane=args.lane)
            print(f"full: {time.time() - t0:.0f} s", flush=True)
        t0, robot, moved = time.time(), np.empty_like(full), np.empty(len(items))
        for f, it in enumerate(items):
            fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"] if fast.cfg["predict"] else None)
            moved[f] = change(sharpness(it["new"], fast.rows), fast.sharp_old)
            x = np.stack([fast.call(it["new"], it["s_new"], nz) for nz in noise(f)])
            x = np.concatenate([x, np.repeat(x[:, -1:], lane.horizon - x.shape[1], axis=1)], axis=1)  # 15 steps, as stored
            robot[f] = stats.unnormalize(x)[..., :8]
        save(f"prepared_{arm}", robot, items, change=moved)
        kind = np.asarray([it["kind"] for it in items])
        print(f"{arm}: {time.time() - t0:.0f} s", flush=True)
        for limit in map(float, args.limits.split(",")):
            use = moved > limit
            save(f"prepared_{arm}+full@{limit:g}", np.where(use[:, None, None, None], full, robot), items, change=moved,
                 to_full=use)
            print(f"  limit {limit:g}: to the full lane", {str(k): round(float(use[kind == k].mean()), 3)
                                                           for k in dict.fromkeys(kind)}, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
