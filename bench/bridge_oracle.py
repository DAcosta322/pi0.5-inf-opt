#!/usr/bin/env python
"""What the prepared track's network could reach at best, 2026-12-16: parts of the earlier frame's K/V replaced by the true
K/V of the newest frame, then the expert. Energy coefficient against the original model on the newest frame (10 steps).

  rows      image rows, prompt rows or both from the newest frame; "state": the earlier images with the newest state's prompt
  alpha A   image rows moved only a part A of the way (a network that explains 1 - (1 - A)^2 of the change)
  other E   image rows exact plus the change of another frame, scaled to a share E of this change's variance (a wrong answer
            of the same size as an imperfect network's, but with real K/V structure)
  layers    image rows of some Gemma layers only
Each arm is read on time and one step late with a one-pass adapter, the main ones (MANY) also with the original expert.
  python bench/bridge_oracle.py --adapter results/train/a8_k1/adapter.pt --out results/bridge_oracle.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

MANY = ("stale", "image rows", "state's prompt, old images", "state's prompt + image rows", "alpha 0.7")  # 10-step arms too
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--adapter", default=str(ROOT / "results/train/a8_k1/adapter.pt"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--out", default=str(ROOT / "results/bridge_oracle.json"))
    args = p.parse_args()
    from pi05_train.distill import LoRA
    from pi05_train.model import Pi05Torch, pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, plain, to_device
    from pi05_train.train_distill import energy_coefficient

    m = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    LoRA.from_state(m, torch.load(args.adapter, map_location="cpu", weights_only=False)["lora"]).install(m)
    items = eval_pairs(args.data, args.model, args.frames)
    gen = torch.Generator(device="cuda").manual_seed(4321)
    out, ref, prev_change = {}, [], None
    ni = 512

    def prefix(imgs, ids):
        h, pos, valid, pos0 = pack_prefix(m, imgs, ids)
        return {"kv": m.prefix(h, pos, valid, skip=1), "valid": valid, "pos0": pos0}

    def mix(a, f):  # f(layer, old image rows, new image rows) with a's prompt rows
        return {**a, "kv": [tuple(torch.cat([f(i, x[:, :ni].float(), y[:, :ni].float()).to(x.dtype), x[:, ni:]], dim=1)
                                  for x, y in zip(o, n)) for i, (o, n) in enumerate(zip(a["kv"], new_img["kv"]))]}

    for it in items:
        b = to_device(collate([it]), "cuda")
        eps = torch.randn(1, args.samples, m.horizon, m.action_dim, device="cuda", generator=gen)
        with plain(m):  # the prefix has no adapter either way
            old, new_img, full = prefix(b["old"], b["ids"]), prefix(b["new"], b["ids"]), prefix(b["new"], b["ids_new"])
            state = prefix(b["old"], b["ids_new"])
            ref.append(m.sample(full["kv"], full["valid"], full["pos0"], eps, "euler10")[:, :, :8, :8].float().cpu())
        change = [tuple((n - o)[:, :ni].float() for o, n in zip(*x)) for x in zip(old["kv"], new_img["kv"])]
        arms = {"stale": old, "image rows": mix(old, lambda i, o, n: n), "image rows, old state's prompt": new_img,
                "state's prompt, old images": state, "state's prompt + image rows": mix(state, lambda i, o, n: n), "all new": full}
        for a in (0.3, 0.5, 0.7, 0.9):
            arms[f"alpha {a}"] = mix(old, lambda i, o, n, a=a: o + a * (n - o))
        if prev_change is not None:
            for e in (0.1, 0.3):
                def wrong(i, o, n, e=e):
                    k = 0 if torch.equal(n, new_img["kv"][i][0][:, :ni].float()) else 1
                    d = prev_change[i][k]
                    return n + d * (e * change[i][k].pow(2).mean() / d.pow(2).mean().clamp_min(1e-12)).sqrt()
                arms[f"other {e}"] = mix(old, wrong)
        for name, (lo, hi) in {"0-5": (0, 6), "6-11": (6, 12), "12-17": (12, 18)}.items():
            arms[f"layers {name}"] = mix(old, lambda i, o, n, lo=lo, hi=hi: n if lo <= i < hi else o)
        prev_change = change
        for name, g in arms.items():
            for late in (0, 1):
                x = torch.roll(eps, late, dims=2)
                if name in MANY:
                    with plain(m):
                        y = m.sample(g["kv"], g["valid"], g["pos0"], x, "euler10")
                    out.setdefault(f"10 steps, late {late}: {name}", []).append(y[:, :, late: late + 8, :8].float().cpu())
                v = m.velocity(g["kv"], g["valid"], g["pos0"], x, torch.ones(x.shape[:2], device="cuda"))
                out.setdefault(f"1 pass, late {late}: {name}", []).append((x - v)[:, :, late: late + 8, :8].float().cpu())
    r, res = torch.cat(ref), {}
    for name, xs in out.items():  # the "other" arms miss the first frame
        e = energy_coefficient(torch.cat(xs), r[-len(xs):])
        res[name] = {"mean": round(float(e.mean()), 4), "median": round(float(e.median()), 4), "p95": round(float(e.quantile(0.95)), 4)}
    for name in sorted(res):
        print(f"ORACLE {name:60s}", res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"frames": len(items), "arms": res}, indent=1))


if __name__ == "__main__":
    main()
