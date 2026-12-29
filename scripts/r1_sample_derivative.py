#!/usr/bin/env python
"""Samples of the derivative policy (pi05_train/derivative.py) on R1's frames, in parts, 2026-12-17. Frames, noises and order are
scripts/r1_sample_diff.py's, so bench/derivative_score.py can put arms together (any lag, any cap) and score them on the CPU.

  --lags 1,4,7   the frames to differentiate on, in steps before the newest; 1: the earlier frame itself with the predicted state
  --arms bridge (a change that lasts), news (it starts with the newest frame); clean frames are sampled once, with the first arm
  --shard i/n    every n-th frame
  python scripts/r1_sample_derivative.py --lags 1,4,7 --clean 192 --per-kind 0 --out results/deriv_lags
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
import zlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--cut", type=int, default=14)
    p.add_argument("--lags", default="1")
    p.add_argument("--schedule", default="euler10", help="the derivative's sampler, e.g. warp4s070 (4 steps)")
    p.add_argument("--arms", default="bridge")
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--shard", default=os.environ.get("SHARD", "0/1"))
    p.add_argument("--out", required=True, help="writes <out>_<arm>_s<shard>.npz")
    args = p.parse_args()
    from pi05_train.data import PromptIds, _jpeg
    from pi05_train.derivative import Derivative
    from pi05_train.train_bridge import eval_pairs
    from pi05_vllm.change import change, sharpness
    from pi05_vllm.openpi_compat import discretize_state, resize_with_pad
    from pi05_vllm.perturb import perturb_observation
    from scripts.r1_sample import SEEDS

    D, ids = Derivative(args.model, args.cut, schedule=args.schedule), PromptIds(args.model)
    lags, (si, sn) = [int(x) for x in args.lags.split(",")], (int(x) for x in args.shard.split("/"))
    path, comp, older = pathlib.Path(args.data), ids.tok, {}
    for lag in lags:
        if lag > 1:
            with np.load(path.with_name(f"{path.stem}_prev{lag}.npz")) as z:
                older[lag] = {k: z[k] for k in z.files}
            with np.load(path) as z:
                if list(z["source"]) != list(older[lag]["source"]):
                    raise ValueError(f"lag {lag}: other rows")
    bins = lambda raw: discretize_state(np.asarray(ids.stats["state"].normalize(np.asarray(raw, np.float64)))[:8]).tolist()  # noqa: E731
    put = lambda x: torch.from_numpy(np.stack(x) if isinstance(x, list) else x).cuda()  # noqa: E731
    for arm in args.arms.split(","):
        items = eval_pairs(args.data, args.model, args.clean, args.per_kind, perturb_old=arm != "news", predict=True)
        todo = [f for f in range(si, len(items), sn) if arm == args.arms.split(",")[0] or items[f]["kind"] != "clean"]
        rec, t0 = {}, time.time()
        for n, f in enumerate(todo):
            it = items[f]
            v_new, v_pred = (discretize_state(np.asarray(it[k], np.float64)).tolist() for k in ("s_new", "s_pred"))
            chunks = [comp.value_tokens[v] for v in v_pred]
            head = list(it["ids"])[: len(it["ids"]) - len(comp.tail) - sum(map(len, chunks))]
            prompt = lambda vals, head=head: head + [t for v in vals for t in comp.value_tokens[v]] + comp.tail  # noqa: E731
            if prompt(v_pred) != list(it["ids"]) or prompt(v_new) != list(it["ids_new"]):
                raise ValueError(f"frame {f}: the prompt does not split into head, 8 values and tail")
            frames, vals = [it["new"], it["old"]], []
            for lag in lags:
                if lag == 1:
                    continue
                z, i = older[lag], it["frame"]
                obs = {"observation/exterior_image_1_left": _jpeg(z["ext_jpeg"], z["ext_off"], i),
                       "observation/wrist_image_left": _jpeg(z["wrist_jpeg"], z["wrist_off"], i)}
                if it["kind"] != "clean" and arm != "news":
                    obs = perturb_observation(obs, it["kind"], zlib.crc32(f"{it['kind']}:{i}".encode()))
                frames.append(np.stack([resize_with_pad(np.asarray(obs["observation/exterior_image_1_left"])),
                                        resize_with_pad(np.asarray(obs["observation/wrist_image_left"]))]))
                vals.append(bins(np.concatenate([z["joint"][i], z["gripper"][i]])))
            with torch.no_grad():
                h = D.hidden(put(frames))
            rest = iter(zip(h[2:], vals))
            refs = [(h[1], v_pred) if lag == 1 else next(rest) for lag in lags]
            eps = put(np.random.default_rng((SEEDS["B"], f)).standard_normal((args.samples, 15, 32), dtype=np.float32))[None]
            base, parts = D.parts((h[1], v_pred), refs, h[0] - h[1], np.asarray(v_new) - np.asarray(v_pred), prompt, eps, args.batch)
            row = {"base": base, **{f"{k}{lag}": v for lag, two in zip(lags, parts) for k, v in zip(("lin", "state", "grip"), two)}}
            for k, v in row.items():
                rec.setdefault(k, []).append(v.cpu().numpy())
            rec.setdefault("hidden_change", []).append(float((h[0] - h[1]).norm() / h[1].norm()))
            rec.setdefault("change", []).append(change(sharpness(it["new"]), sharpness(it["old"])))
            if n % 32 == 0:
                print(f"{arm} {n + 1}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
        np.savez(f"{args.out}_{arm}_s{si}.npz", index=np.asarray(todo), kind=np.asarray([items[f]["kind"] for f in todo]), cut=args.cut,
                 episode=np.asarray([items[f]["episode"] for f in todo]), lags=np.asarray(lags), frames=len(items), data=args.data,
                 **{k: np.stack(v).astype(np.float32) if isinstance(v[0], np.ndarray) else np.asarray(v) for k, v in rec.items()})


if __name__ == "__main__":
    main()
