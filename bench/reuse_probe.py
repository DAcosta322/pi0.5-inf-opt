#!/usr/bin/env python
"""Difference policy (pi05_train/train_diff.py) with a cheaper call: S skips layers and reuses what they added on the earlier frame
(2026-12-17). Untrained.

S ran in full on the earlier frame between calls. On a call only the layers in `run` are computed; for every other layer
  h <- h + (its output - its input on the earlier frame)
so an unchanged frame gives exactly S's own prefix. Skipped Gemma layers still project K/V from h (as depth=kv does), which the expert
reads. Prompt rows are matched by token, since the state's digits can change the prompt's length. "removed": the same layers
skipped without reuse, on the newest frame alone (the reuse's control).
ms: estimated from measured stages (REPORT.md, "Fewer full Gemma layers"), not timed: 85 us per SigLIP layer, 154 us per Gemma layer.
  python bench/reuse_probe.py --student checkpoints/a1_pool --out results/reuse_probe.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def every(n: int, k: int, start: int = 0) -> frozenset:
    return frozenset(range(start, n, k))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", default="checkpoints/a1_pool")
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--per-kind", type=int, default=12)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--time", type=float, default=0.7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(ROOT / "results/reuse_probe.json"))
    args = p.parse_args()
    from pi05_train import reuse as R
    from pi05_train.model import Pi05Torch, assemble, pack_prefix
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_distill import energy_coefficient, pool2_rows

    dev, t = args.device, args.time
    teacher_dir = str(ROOT / "checkpoints/pi05_droid_vllm")
    m, s = (Pi05Torch(d, device=dev, dtype=torch.bfloat16) for d in (teacher_dir, str(ROOT / args.student)))
    skip = int((s.cfg.get("distilled") or {}).get("skip", 0))
    nv, ng = s.VL, s.L - 1 - skip
    vits = {"all": None, "every 2nd": every(nv, 2), "every 3rd": every(nv, 3), "first 14": frozenset(range(14)),
            "last 14": frozenset(range(nv - 14, nv)), "first 9": frozenset(range(9)), "last 9": frozenset(range(nv - 9, nv)),
            "none": frozenset()}
    gems = {"all": None, "every 2nd": every(ng, 2), "every 3rd": every(ng, 3), "first 8": frozenset(range(8)),
            "last 8": frozenset(range(ng - 8, ng)), "every 4th": every(ng, 4), "none": frozenset()}
    arms = [("all", g) for g in gems] + [(v, "all") for v in vits if v != "all"]
    arms += [("every 2nd", "every 2nd"), ("every 3rd", "every 3rd"), ("first 14", "every 2nd"), ("every 2nd", "every 3rd"),
             ("every 3rd", "every 2nd"), ("first 9", "every 3rd"), ("last 9", "every 3rd")]
    removed = [("every 2nd", "all"), ("all", "every 2nd"), ("every 2nd", "every 2nd")]
    items = eval_pairs(args.data, teacher_dir, args.frames, args.per_kind, perturb_old=False, predict=True)
    gen = torch.Generator(device=dev).manual_seed(4321)
    out, ref, clean = {}, [], torch.tensor([it["kind"] == "clean" for it in items])
    other_length = sum(len(it["ids"]) != len(it["ids_new"]) for it in items)

    def put(name, x):
        out.setdefault(name, []).append(x[..., :8].float().cpu())

    for it in items:
        b = to_device(collate([it]), dev)
        eps = torch.randn(1, args.samples, m.horizon, m.action_dim, device=dev, generator=gen)
        e = torch.roll(eps, 1, dims=2)
        h, pos, valid, pos0 = pack_prefix(m, b["new"], b["ids_new"])
        ref.append(m.sample(m.prefix(h, pos, valid), valid, pos0, eps, "euler10")[:, :, :8, :8].float().cpu())
        h, pos, valid, pos0 = pack_prefix(m, b["old"], b["ids"])
        x = m.sample(m.prefix(h, pos, valid), valid, pos0, e, "euler10").float()
        put("x_old", x[:, :, 1:9])
        xt, tt = (1 - t) * x + t * e, torch.full(x.shape[:2], t, device=dev)

        def embed(tok, ids):
            img, at = pool2_rows(tok.view(1, 512, -1), 2)
            h, pos, valid, _, pos0 = assemble(s, img, at, None, ids)
            return h, pos, valid, pos0, img.shape[1]

        cv, cg = [], []
        h, pos, valid, pos0, n_img = embed(R.vision(s, b["old"].flatten(0, 1), record=cv), b["ids"])
        rows_old = h.shape[1]
        s_old = s.velocity(R.gemma(s, h, pos, valid, skip, record=cg), valid, pos0, xt, tt)[:, :, 1:9].float()
        toks = {}
        for reuse, todo in ((True, arms), (False, removed)):
            for v, g in todo:
                if (v, reuse) not in toks:
                    toks[v, reuse] = R.vision(s, b["new"].flatten(0, 1), vits[v], cv, reuse=reuse)
                h, pos, valid, pos0, _ = embed(toks[v, reuse], b["ids_new"])
                rows = torch.tensor([R.row_map(list(b["ids"][0]), list(b["ids_new"][0]), n_img, h.shape[1], rows_old)], device=dev)
                kv = R.gemma(s, h, pos, valid, skip, gems[g], cg, rows, reuse=reuse)
                d = s.velocity(kv, valid, pos0, torch.roll(xt, -1, dims=2), tt)[:, :, :8].float() - s_old
                put(f"SigLIP {v}, Gemma {g}{'' if reuse else ', removed'}", x[:, :, 1:9] - t * d)
    ref_, res = torch.cat(ref), {}
    for name, xs in out.items():
        x, res[name] = torch.cat(xs), {}
        for sub, q in (("clean", clean), ("news", ~clean)):
            c = energy_coefficient(x[q], ref_[q])
            res[name][sub] = {"energy": round(float(c.mean()), 4), "p95": round(float(c.quantile(0.95)), 4), "spread": round(float(
                (x[q].var(1).mean(dim=(0, 1)).sqrt() / ref_[q].var(1).mean(dim=(0, 1)).sqrt()).mean()), 3)}
        if name.startswith("SigLIP"):
            v, g = name.removeprefix("SigLIP ").removesuffix(", removed").split(", Gemma ")
            res[name]["ms"] = round(5.78 - 0.085 * (nv - len(range(nv) if vits[v] is None else vits[v]))
                                    - 0.154 * (ng - len(range(ng) if gems[g] is None else gems[g])), 2)
        print(f"REUSE {name:44s}", res[name], flush=True)
    print("frames", len(items), "with another prompt length", other_length)
    pathlib.Path(args.out).write_text(json.dumps({"student": args.student, "time": t, "frames": len(items), "other_length": other_length,
                                                  "arms": res}, indent=1))


if __name__ == "__main__":
    main()
