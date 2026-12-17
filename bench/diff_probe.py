#!/usr/bin/env python
"""Prepared track: a small model as a difference estimator (2026-12-17). Untrained combination of existing checkpoints.

Between calls the original model finishes all 10 steps on the earlier frame, from noise drawn in advance: x_old (read one step late, with
the predicted state in its prompt). On a call a cheaper model S runs on the newest frame, whole: SigLIP, Gemma and one expert pass at time t.
Its pass on the earlier frame was done between calls, and only the difference counts, so errors S makes on both frames cancel:
  x_t = (1 - t) x_old + t noise;  x = x_old - g t (v_S(x_t, t, newest frame) - v_S(x_t, t, earlier frame))
Unlike pi05_vllm/prepared.py, every input of the newest frame goes through a complete (small) policy on every call.
Energy coefficient against the original model on the newest frame, clean dev frames and frames where only the newest is perturbed.
  python bench/diff_probe.py --models s1=checkpoints/s1:pool2,full=checkpoints/pi05_droid_vllm:all --out results/diff_probe.json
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
    p.add_argument("--models", default="s1=checkpoints/s1:pool2,pooled=checkpoints/a1_pool:pool2,"
                                       "untrained pool2=checkpoints/pi05_droid_vllm:pool2,full=checkpoints/pi05_droid_vllm:all")
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--per-kind", type=int, default=12)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--times", default="0.3,0.5,0.7,0.85,1.0")
    p.add_argument("--gains", default="0.6,0.8,1.0")
    p.add_argument("--out", default=str(ROOT / "results/diff_probe.json"))
    args = p.parse_args()
    from pi05_train.model import Pi05Torch, assemble, pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_distill import energy_coefficient, pool2_rows

    teacher_dir = str(ROOT / "checkpoints/pi05_droid_vllm")
    loaded, students = {}, {}
    for spec in args.models.split(","):
        name, rest = spec.split("=")
        d, tokens = rest.rsplit(":", 1)
        d = str(ROOT / d)
        loaded.setdefault(d, Pi05Torch(d, device="cuda", dtype=torch.bfloat16))
        students[name] = (loaded[d], tokens, int((loaded[d].cfg.get("distilled") or {}).get("skip", 0)))
    m = loaded.get(teacher_dir) or Pi05Torch(teacher_dir, device="cuda", dtype=torch.bfloat16)
    times, gains = ([float(t) for t in s.split(",")] for s in (args.times, args.gains))
    items = eval_pairs(args.data, teacher_dir, args.frames, args.per_kind, perturb_old=False, predict=True)
    gen = torch.Generator(device="cuda").manual_seed(4321)
    out, ref, clean = {}, [], torch.tensor([it["kind"] == "clean" for it in items])

    def prefix(model, imgs, ids, tokens="all", skip=0):
        if tokens == "all":
            h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        else:
            rows = pool2_rows(model.vision(imgs.flatten(0, 1)).view(len(ids), 512, -1), 2)
            h, pos, valid, _, pos0 = assemble(model, rows[0], rows[1], None, ids)
        return model.prefix(h, pos, valid, skip=skip), valid, pos0

    def put(name, x):
        out.setdefault(name, []).append(x[..., :8].float().cpu())

    for it in items:
        b = to_device(collate([it]), "cuda")
        eps = torch.randn(1, args.samples, m.horizon, m.action_dim, device="cuda", generator=gen)
        e = torch.roll(eps, 1, dims=2)
        ref.append(m.sample(*prefix(m, b["new"], b["ids_new"]), eps, "euler10")[:, :, :8, :8].float().cpu())
        x = m.sample(*prefix(m, b["old"], b["ids"]), e, "euler10")
        put("x_old", x[:, :, 1:9])
        for name, (s, tokens, skip) in students.items():
            new, old = prefix(s, b["new"], b["ids_new"], tokens, skip), prefix(s, b["old"], b["ids"], tokens, skip)
            put(f"{name}: alone, one pass", (eps - s.velocity(*new, eps, torch.ones(eps.shape[:2], device="cuda")))[:, :, :8])
            put(f"{name}: alone, 10 steps", s.sample(*new, eps, "euler10")[:, :, :8])
            for t in times:
                xt, tt = (1 - t) * x + t * e, torch.full(x.shape[:2], t, device="cuda")
                d = s.velocity(*new, torch.roll(xt, -1, dims=2), tt)[:, :, :8] - s.velocity(*old, xt, tt)[:, :, 1:9]
                for g in gains:
                    put(f"{name}: difference, t {t}, gain {g}", x[:, :, 1:9] - g * t * d)
    r, res = torch.cat(ref), {}
    sd = r[clean].var(1).mean(dim=(0, 1)).sqrt()
    err = {k: (((torch.cat(xs) - r) / sd) ** 2).mean(dim=(1, 2, 3)) for k, xs in out.items()}
    for name, xs in out.items():
        x, res[name] = torch.cat(xs), {}
        for sub, s in (("clean", clean), ("news", ~clean)):
            c = energy_coefficient(x[s], r[s])
            shift = (x[s] - r[s]).mean(dim=(1, 2)) / sd  # [F, 8]
            res[name][sub] = {"energy": round(float(c.mean()), 4), "p95": round(float(c.quantile(0.95)), 4),
                              "paired": round(float(err[name][s].mean() / err["x_old"][s].mean()), 3),
                              "shift_rms": round(float(shift.pow(2).mean().sqrt()), 4),
                              "spread": round(float((x[s].var(1).mean(dim=(0, 1)).sqrt() / r[s].var(1).mean(dim=(0, 1)).sqrt()).mean()), 3)}
        print(f"DIFF {name:46s}", res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"frames": len(items), "arms": res}, indent=1))


if __name__ == "__main__":
    main()
