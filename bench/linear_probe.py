#!/usr/bin/env python
"""Difference policy with a linearised tail (2026-12-17): could a call run only the first layers of S on the newest frame?

Between calls there is time to differentiate S on the earlier frame: J = d(its actions) / d(its hidden state after the first layers). A call
would then run only those first layers on the newest frame and add  J (state_new - state_old)  to the finished actions: one matrix
product instead of the remaining layers. The prompt is the one prepared between calls (predicted state). This probe measures how good
that is before anything is built: the directional derivative by central differences in fp32, no J. Cuts: "vit k", the input of SigLIP
layer k (27: the image tokens); "gemma g", every K/V below layer g and its input. Untrained for this use.
Writes every arm's actions for the analysis (bench/linear_probe.py --analyse on the CPU).
  python bench/linear_probe.py --student checkpoints/f3 --out results/linear_probe.npz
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
def collect(args) -> None:
    import torch.nn.functional as F

    from pi05_train.model import NEG, Pi05Torch, assemble, pack_prefix, rms_norm
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_distill import pool2_rows

    dev, t, h_ = "cuda", args.time, args.step
    teacher_dir = str(ROOT / "checkpoints/pi05_droid_vllm")
    m, s = Pi05Torch(teacher_dir, device=dev, dtype=torch.bfloat16), Pi05Torch(str(ROOT / args.student), device=dev, dtype=torch.float32)
    skip = int((s.cfg.get("distilled") or {}).get("skip", 0))
    W, last = s.w, s.L - 1 - skip
    vits, gems = [int(x) for x in args.vit.split(",")], [int(x) for x in args.gemma.split(",") if x]

    def vit(x, a, b):
        for i in range(a, b):
            x = s._vision_layer(i, x)
        return x

    def embed0(img):
        p = "vision_tower.vision_model.embeddings."
        x = F.conv2d(img.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0, W[p + "patch_embedding.weight"], W[p + "patch_embedding.bias"], stride=14)
        return x.flatten(2).transpose(1, 2) + W[p + "position_embedding.weight"]

    def tokens(x, ids):
        p = "vision_tower.vision_model.post_layernorm."
        tok = s.lin(F.layer_norm(x, (x.shape[-1],), W[p + "weight"], W[p + "bias"], 1e-6), "multi_modal_projector", True)
        img, at = pool2_rows(tok.view(1, 512, -1), 2)
        h, pos, valid, _, pos0 = assemble(s, img, at, None, ids)
        return h, pos, torch.where(valid, 0.0, NEG).to(h.dtype)[:, None, None, :], valid, pos0

    def gemma(h, pos, mask, a, b, kv):
        kv = list(kv)
        for i in range(a, b):
            k, v, y = s._prefix_layer(i, h, rms_norm(h, W[f"prefix_lm.layers.{i}.input_layernorm.weight"]), pos, mask, i < last)
            kv.append((k, v))
            h = y if i < last else h
        return h, kv

    def v_of(kv, valid, pos0, x_t):
        return s.velocity(kv, valid, pos0, x_t, torch.full(x_t.shape[:2], t, device=dev))[..., :8].float()

    items = eval_pairs(args.data, teacher_dir, args.frames, args.per_kind, perturb_old=False, predict=True)
    gen, gen2 = (torch.Generator(device=dev).manual_seed(k) for k in (4321, 8765))
    out, t0 = {}, time.time()

    def put(name, x):
        out.setdefault(name, []).append(x[0, :, :8].float().cpu().numpy())

    def mix(a, b, w):  # a + w (b - a) on a tensor or a list of (K, V)
        return a + w * (b - a) if torch.is_tensor(a) else [tuple(p + w * (q - p) for p, q in zip(x, y)) for x, y in zip(a, b)]

    for n, it in enumerate(items):
        b = to_device(collate([it]), dev)
        eps, other = (torch.randn(1, args.samples, m.horizon, m.action_dim, device=dev, generator=g) for g in (gen, gen2))
        e = torch.roll(eps, 1, dims=2)
        h, pos, valid, pos0 = pack_prefix(m, b["new"], b["ids_new"])
        kv = m.prefix(h, pos, valid)
        put("ref_same_noise", m.sample(kv, valid, pos0, eps, "euler10")[..., :8])
        put("ref", m.sample(kv, valid, pos0, other, "euler10")[..., :8])
        h, pos, valid, pos0 = pack_prefix(m, b["old"], b["ids"])
        x = m.sample(m.prefix(h, pos, valid), valid, pos0, e, "euler10").float()
        base = x[:, :, 1:, :8]
        put("old", base)
        xt = (1 - t) * x + t * e
        xr = torch.roll(xt, -1, dims=2)
        # S on the earlier frame: its state before every cut, and both passes that a call's difference needs
        so, sn = {0: embed0(b["old"][0])}, {0: embed0(b["new"][0])}
        for k0, k1 in zip(vits, vits[1:]):
            so[k1], sn[k1] = vit(so[k0], k0, k1), vit(sn[k0], k0, k1)

        def rest(x_vit, k, ids, upto=None):
            h, pos, mask, valid, pos0 = tokens(vit(x_vit, k, s.VL), ids)
            h, kv = gemma(h, pos, mask, 0, s.L if upto is None else upto, [])
            return (kv, valid, pos0) if upto is None else (h, kv, pos, mask, valid, pos0)

        p_old = rest(so[s.VL], s.VL, b["ids"])
        v_row, v_roll = v_of(*p_old, xt)[:, :, 1:], v_of(*p_old, xr)[:, :, :-1]
        full = lambda v: base - t * (v[:, :, :14] - v_row)  # noqa: E731
        put("S, all layers", full(v_of(*rest(sn[s.VL], s.VL, b["ids_new"]), xr)))
        put("S, all layers, prepared prompt", full(v_of(*rest(sn[s.VL], s.VL, b["ids"]), xr)))
        put("S, earlier frame again", full(v_roll))
        for k in vits:
            for hh in (h_, h_ / 2) if k == s.VL else (h_,):
                d = (v_of(*rest(mix(so[k], sn[k], hh), k, b["ids"]), xr) - v_of(*rest(mix(so[k], sn[k], -hh), k, b["ids"]), xr)) / (2 * hh)
                put(f"linear from vit {k}" + (", half step" if hh != h_ else ""), full(v_roll + d[:, :, :14]))
        for g in gems:
            a, z = rest(so[s.VL], s.VL, b["ids"], g), rest(sn[s.VL], s.VL, b["ids"], g)
            vs = []
            for w in (h_, -h_):
                _, kv = gemma(mix(a[0], z[0], w), a[2], a[3], g, s.L, mix(a[1], z[1], w))
                vs.append(v_of(kv, a[4], a[5], xr))
            put(f"linear from gemma {g}", full(v_roll + (vs[0] - vs[1])[:, :, :14] / (2 * h_)))
        if n % 32 == 0:
            print(f"{n + 1}/{len(items)} {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(args.out, kind=np.asarray([it["kind"] for it in items]), episode=np.asarray([it["episode"] for it in items]),
                        **{"arm: " + k: np.stack(v).astype(np.float32) for k, v in out.items()})
    analyse(args.out)


def analyse(path: str) -> None:
    from pi05_train.train_diff import out_of_cloud
    from pi05_train.train_distill import energy_coefficient

    z = np.load(path)
    arms, clean = {k[5:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("arm: ")}, torch.from_numpy(z["kind"].astype(str) == "clean")
    same, ref, old = arms["ref_same_noise"], arms["ref"], arms["old"]
    sd = ref.var(1).mean(dim=(0, 1)).sqrt()

    def line(name, x):
        o = []
        for sub, q in (("clean", clean), ("news", ~clean)):
            if not q.any():
                continue
            e = energy_coefficient(x[q], same[q])
            left = ((x[q] - same[q]).mean(1) / sd).pow(2).mean() / ((old[q] - same[q]).mean(1) / sd).pow(2).mean()
            o.append(f"{sub} energy {e.mean():.4f}/{e.quantile(0.95):.3f} ooc {out_of_cloud(x[q], ref[q], same[q]).mean():+.2f} left {left:.2f}")
        print(f"{name:36s} " + " | ".join(o), flush=True)

    for name, x in arms.items():
        if not name.startswith("ref"):
            line(name, x)
    # how many directions of the 8 x 8 actions the linear part needs: a basis from the other half of the episodes
    again = next(v for k, v in arms.items() if "earlier frame again" in k or "same rows" in k)
    for name in [k for k in arms if k.startswith("linear from vit") and "half" not in k and "+" not in k]:
        ep, flat = torch.from_numpy(np.unique(z["episode"], return_inverse=True)[1]) % 2, lambda v: (v / sd).flatten(2)  # noqa: E731
        d = flat(arms[name]) - flat(again)
        for r in (4, 8, 16):
            x = again.clone()
            for half in (0, 1):
                fit = d[(ep != half) & clean].flatten(0, 1)
                basis = torch.linalg.svd(fit.T @ fit)[0][:, :r]
                q = ep == half
                x[q] += ((d[q] @ basis) @ basis.T).view_as(x[q]) * sd
            line(f"  {name[12:]}, {r} directions", x)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", default="checkpoints/f3")
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=160)
    p.add_argument("--per-kind", type=int, default=8)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--time", type=float, default=0.7)
    p.add_argument("--step", type=float, default=0.1, help="h of the central difference")
    p.add_argument("--vit", default="0,4,9,14,18,22,27")
    p.add_argument("--gemma", default="3,6,10")
    p.add_argument("--analyse", action="store_true", help="only print the tables of --out")
    p.add_argument("--out", default=str(ROOT / "results/linear_probe.npz"))
    args = p.parse_args()
    analyse(args.out) if args.analyse else collect(args)


if __name__ == "__main__":
    main()
