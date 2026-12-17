#!/usr/bin/env python
"""R1 arms of the difference policy as the engine serves it (pi05_vllm/difference.py), with the fallback to H2, 2026-12-17. Frames,
noises and file layout are scripts/r1_sample_diff.py's, whose PyTorch arms leave out the engine's FP8 and kernels.

  diffe_<arm>                 call() on every frame; arm: bridge (a change that lasts) or news (it starts with the newest frame)
  diffe_<arm>+full@<limit>    frames whose images changed by more than <limit> (pi05_vllm/change.py) take the strict lane, as
                              call_or_full() does; "to_full" in the file says which
  full                        the strict lane on every frame

  python scripts/r1_sample_diff_engine.py --small checkpoints/f3 --levers weights=q1v_f3,kernels=best,tokens=pool2,depth=skip:1 \\
      --data data/droid101_dev.npz --out-dir results/r1_dev_f3_engine
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
H2 = "weights=q1v,kernels=best,depth=skip:1,head=t1c_k2"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--small", required=True, help="the trained small model (pi05_train/train_diff.py --export)")
    p.add_argument("--levers", required=True, help="the small lane's, without its schedule")
    p.add_argument("--time", type=float, default=0.7)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--full-levers", default="schedule=euler10", help="the original model between calls")
    p.add_argument("--strict", default=H2, help="the fallback's configuration")
    p.add_argument("--data", required=True)
    p.add_argument("--arms", default="bridge,news")
    p.add_argument("--limits", default="0.08", help="comma list of change limits")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    from pi05_train.train_bridge import eval_pairs
    from pi05_vllm.change import change, sharpness
    from pi05_vllm.difference import DifferenceLane, make_lanes
    from pi05_vllm.openpi_compat import load_norm_stats
    from scripts.r1_sample import SEEDS

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full, small, strict = make_lanes(args.model, args.full_levers, args.small, f"schedule=once{round(100 * args.time):03d},{args.levers}",
                                     args.strict)
    note = json.loads((pathlib.Path(args.small) / "config.json").read_text()).get("distilled") or {}
    mean, group = note.get("mean", ""), int(note.get("group", 8))  # train_diff.py --mean
    fast = DifferenceLane(full, small, args.time, mean)
    stats = load_norm_stats(pathlib.Path(args.model) / "norm_stats.json")["actions"]
    noise = lambda f: np.random.default_rng((SEEDS["B"], f)).standard_normal(  # noqa: E731
        (args.samples, full.horizon, full.action_dim), dtype=np.float32)

    def save(label: str, robot: np.ndarray, items: list, **extra) -> None:
        path = out_dir / f"cand__{label}__000000000000.npz"
        np.savez(path.with_suffix(".tmp.npz"), robot=robot, episode=np.asarray([it["episode"] for it in items]),
                 kind=np.asarray([it["kind"] for it in items]), frame=np.asarray([it["frame"] for it in items]), label=label,
                 digest="000000000000", seeds="B", samples=args.samples, data=args.data, small=args.small, levers=args.levers,
                 strict=args.strict, **extra)
        path.with_suffix(".tmp.npz").replace(path)

    h2 = None
    for arm in args.arms.split(","):
        items = eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news", predict=True)
        if h2 is None:  # the newest frames are the same in every arm
            t0, h2 = time.time(), np.empty((len(items), args.samples, full.horizon, 8), np.float32)
            for f, it in enumerate(items):
                h2[f] = stats.unnormalize(strict.infer_many(it["new"], it["ids_new"], noise(f)))[..., :8]
            save("full", h2, items)
            print(f"full: {time.time() - t0:.0f} s", flush=True)
        t0, robot, moved = time.time(), np.empty_like(h2), np.empty(len(items))
        for f, it in enumerate(items):
            nz = noise(f)
            x = fast.sample_many(it["old"], it["ids"], it["new"], it["ids_new"], nz, group)
            if f < 3:  # one noise at a time, as a robot calls it
                fast.prepare(it["old"], it["ids"], nz[:group] if mean else nz[0])
                y = fast.call(it["new"], it["ids_new"])
                print(f"  frame {f}: sample_many against prepare() and call(), largest difference {np.abs(y - x[0]).max():.2e}", flush=True)
            moved[f] = change(sharpness(it["new"]), sharpness(it["old"]))
            x = np.concatenate([x, np.repeat(x[:, -1:], full.horizon - x.shape[1], axis=1)], axis=1)  # 15 steps, as stored
            robot[f] = stats.unnormalize(x)[..., :8]
        save(f"diffe_{arm}", robot, items, change=moved)
        kind = np.asarray([it["kind"] for it in items])
        print(f"{arm}: {time.time() - t0:.0f} s", flush=True)
        for limit in map(float, args.limits.split(",")):
            use = moved > limit
            save(f"diffe_{arm}+full@{limit:g}", np.where(use[:, None, None, None], h2, robot), items, change=moved, to_full=use)
            print(f"  limit {limit:g}: to the strict lane", {str(k): round(float(use[kind == k].mean()), 3)
                                                             for k in dict.fromkeys(kind)}, flush=True)


if __name__ == "__main__":
    main()
