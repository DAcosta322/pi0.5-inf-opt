#!/usr/bin/env python
"""Prepared track: finish the earlier frame's actions between calls and only correct them on the call (2026-12-17). Untrained.

Between calls there is time for all 10 steps of the original expert on the earlier frame (its prompt holds the predicted state), from
noise drawn in advance: x_old. A call would then run one expert pass that moves x_old to the newest frame:
  x_t = (1 - t) x_old + t noise;  x = x_old - t (v(x_t, t, newest K/V) - v(x_t, t, earlier K/V)),  the second v also between calls.
With unchanged K/V this is x_old exactly. Arms: which K/V the one pass reads, and t. Energy coefficient against the original model on the
newest frame, and the paired error (same noise) as a share of x_old's.
  python bench/warm_probe.py --bridge results/train/b2/bridge.pt --out results/warm_probe.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bridge", default=str(ROOT / "results/train/b2/bridge.pt"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--per-kind", type=int, default=12)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--times", default="0.2,0.4,0.6,0.8,1.0")
    p.add_argument("--out", default=str(ROOT / "results/warm_probe.json"))
    args = p.parse_args()
    from pi05_train.bridge import load_bridge
    from pi05_train.model import pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, plain, to_device
    from pi05_train.train_distill import energy_coefficient

    br = load_bridge(args.bridge)
    m, ni, times = br.m, 512, [float(t) for t in args.times.split(",")]
    items = eval_pairs(args.data, m.dir, args.frames, args.per_kind, perturb_old=False, predict=br.cfg.predict)
    gen = torch.Generator(device="cuda").manual_seed(4321)
    out, ref, clean = {}, [], torch.tensor([it["kind"] == "clean" for it in items])

    def prefix(imgs, ids):
        h, pos, valid, pos0 = pack_prefix(m, imgs, ids)
        return {"kv": m.prefix(h, pos, valid, skip=1), "valid": valid, "pos0": pos0}

    def rows(a, b, lo=0, hi=18):  # a's K/V with b's image rows in layers lo..hi-1
        return {**a, "kv": [tuple(torch.cat([y[:, :ni], x[:, ni:]], dim=1) for x, y in zip(o, n)) if lo <= i < hi else o
                            for i, (o, n) in enumerate(zip(a["kv"], b["kv"]))]}

    def put(name, x):
        out.setdefault(name, []).append(x[..., :8].float().cpu())

    for it in items:
        b = to_device(collate([it]), "cuda")
        eps = torch.randn(1, args.samples, m.horizon, m.action_dim, device="cuda", generator=gen)
        e = torch.roll(eps, 1, dims=2)
        prep = br.prepare(b["old"], b["ids"])
        kv, cond = br.correct(prep, b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"])
        put("trained network (two passes from noise)", br.act(kv, prep, eps, cond)[:, :, :8])
        with plain(m):
            old, img = prefix(b["old"], b["ids"]), prefix(b["new"], b["ids"])
            full = prefix(b["new"], b["ids_new"])
            ref.append(m.sample(full["kv"], full["valid"], full["pos0"], eps, "euler10")[:, :, :8, :8].float().cpu())
            x = m.sample(old["kv"], old["valid"], old["pos0"], e, "euler10")
            put("x_old", x[:, :, 1:9])
            late = {"image rows exact": rows(old, img), "image rows exact, layers 12-17": rows(old, img, 12, 18),
                    "the trained network's K/V": {**old, "kv": kv}}
            for t in times:
                xt, tt = (1 - t) * x + t * e, torch.full(x.shape[:2], t, device="cuda")
                v0 = m.velocity(old["kv"], old["valid"], old["pos0"], xt, tt)
                for name, g in late.items():
                    v = m.velocity(g["kv"], g["valid"], g["pos0"], xt, tt)
                    put(f"t {t}: {name}", (x - t * (v - v0))[:, :, 1:9])
                v = m.velocity(full["kv"], full["valid"], full["pos0"], torch.roll(xt, -1, dims=2), tt)
                put(f"t {t}: everything exact, on time", x[:, :, 1:9] - t * (v[:, :, :8] - v0[:, :, 1:9]))
    r, res = torch.cat(ref), {}
    sd = r[clean].var(1).mean(dim=(0, 1)).sqrt()
    err = {k: (((torch.cat(xs) - r) / sd) ** 2).mean(dim=(1, 2, 3)) for k, xs in out.items()}
    for name, xs in out.items():
        x, res[name] = torch.cat(xs), {}
        for sub, s in (("clean", clean), ("news", ~clean)):
            c = energy_coefficient(x[s], r[s])
            shift = ((x[s] - r[s]).mean(dim=(1, 2)) / sd)  # [F, 8]
            res[name][sub] = {"energy": round(float(c.mean()), 4), "p95": round(float(c.quantile(0.95)), 4),
                              "paired": round(float(err[name][s].mean() / err["x_old"][s].mean()), 3),
                              "paired_median": round(float((err[name][s] / err["x_old"][s]).median()), 3),
                              "shift_rms": round(float(shift.pow(2).mean().sqrt()), 4),
                              "spread": round(float((x[s].var(1).mean(dim=(0, 1)).sqrt() / r[s].var(1).mean(dim=(0, 1)).sqrt()).mean()), 3)}
        print(f"WARM {name:48s}", res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"frames": len(items), "arms": res}, indent=1))


if __name__ == "__main__":
    main()
