#!/usr/bin/env python
"""How far is a policy whose Gemma ran on an earlier frame from the real one (2026-12-16, for the "prepared" track)?
Original weights, all 512 image tokens, euler10, the same noises for every arm; reference: everything on the newest
frame. Scored with the trainer's dev metric (train_distill.energy_coefficient; R1 caps its mean at 0.03).

  stale       prefix K/V, prompt and all, from the frame `lag` steps (of 1/15 s) earlier
  image old   image rows' K/V from the earlier frame, the prompt's rows run on the newest state
  delta N     Gemma layers 0..N-1 run on the newest frame; every later layer only projects K/V, from its stored input on
              the earlier frame plus the change of layer N's input: h_i = old_i + (new_N - old_N). No training.
  fitted N    the same with the change scaled per layer (image and prompt rows apart), fitted on other episodes
  linear      K/V of image rows: old + a linear map of the change in image tokens per layer, fitted by ridge regression on
              other episodes; prompt rows as fitted 0
  vit3 ...    the newest frame's image tokens from SigLIP layers in threes started from the earlier frame's layer inputs
  ... late    (--late) the arm's actions lag..lag+7 instead of 0..7, with its noise moved along: a chunk planned `lag`
              steps ago has already spent its first `lag` actions
  extrap A    (--late) K/V inputs extrapolated from the two earlier frames: h(lag) + A (h(lag) - h(2 lag))

Prompt rows are aligned to the earlier prompt by common prefix, then by common suffix (the state digits change).
  python bench/stale_probe.py --data data/droid100_lagged.npz --out results/stale_probe.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NI = 512


def align(new: list[int], old: list[int]) -> list[int]:
    """For every new prompt token the old token it continues: by common prefix, then by common suffix."""
    a = 0
    while a < min(len(new), len(old)) and new[a] == old[a]:
        a += 1
    b = 0
    while b < min(len(new), len(old)) - a and new[-1 - b] == old[-1 - b]:
        b += 1
    return [j if j < a else (len(old) - len(new) + j if j >= len(new) - b else min(j, len(old) - b - 1, len(old) - 1))
            for j in range(len(new))]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data/droid100_lagged.npz"))
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--fit-episodes", type=int, default=9)
    p.add_argument("--ridge", type=float, default=1e-2, help="relative to the mean of the Gram matrix's diagonal")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--late", action="store_true", help="only the arms that use earlier frames alone, on time and late")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(ROOT / "results/stale_probe.json"))
    args = p.parse_args()
    from pi05_train.data import PromptIds, resize_with_pad
    from pi05_train.model import Pi05Torch, assemble, rms_norm, rope
    from pi05_train.train_distill import energy_coefficient

    dev = args.device
    m = Pi05Torch(args.model, device=dev, dtype=torch.float32)
    z = np.load(args.data)
    lags, prompts = [int(x) for x in z["lags"]], PromptIds(args.model)
    ext, wrist, joint, grip = (z[k] for k in ("exterior", "wrist", "joint_position", "gripper_position"))
    episodes = [str(s).split("@")[0] for s in z["source"]]
    fit_eps = set(sorted(set(episodes))[: args.fit_episodes])
    n = len(episodes) if not args.limit else args.limit
    ipos = torch.arange(float(NI), device=dev)

    def encode(i: int, l: int, prev=None):
        imgs = torch.from_numpy(np.stack([resize_with_pad(ext[i, l]), resize_with_pad(wrist[i, l])])).to(dev)
        rec = []
        tok = m.vision(imgs, record=rec) if prev is None else m.vision(imgs, par=(0, 3), prev=prev)
        ids = prompts(str(z["prompt"][i]), np.concatenate([joint[i, l], grip[i, l]]))
        return tok.view(1, NI, -1), ids, rec

    def gemma(tok, ids, stop: int | None = None) -> dict:
        """Layer inputs h[0..], K/V, and the rows' geometry; stop=N: only layers before N run (h has N + 1 entries)."""
        h, pos, valid, _, pos0 = assemble(m, tok, ipos, None, [ids])
        mask = torch.zeros(1, 1, 1, h.shape[1], device=dev)
        hs, kv = [h], []
        for i in range(m.L if stop is None else stop):
            x = rms_norm(h, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"])
            k, v, h = m._prefix_layer(i, h, x, pos, mask, i < m.L - 1)
            kv.append((k, v))
            if i < m.L - 1:
                hs.append(h)
        return {"h": hs, "kv": kv, "pos": pos, "valid": valid, "pos0": pos0, "ids": ids}

    def project(i: int, h, pos):
        return m._prefix_layer(i, None, rms_norm(h, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"]), pos, None, False)[:2]

    def idx(new: dict, old: dict) -> torch.Tensor:
        return torch.tensor(list(range(NI)) + [NI + j for j in align(new["ids"], old["ids"])], device=dev)

    def delta(new: dict, old: dict, start: int, alpha=None, maps=None) -> list:
        """K/V from the earlier frame's stored inputs plus the newest frame's change at layer `start`'s input."""
        ix = idx(new, old)
        d = new["h"][start] - old["h"][start][:, ix]
        kv = list(new["kv"][:start])
        for i in range(start, m.L):
            di = d
            if alpha is not None:
                di = torch.cat([d[:, :NI] * alpha[start][0][i], d[:, NI:] * alpha[start][1][i]], dim=1)
            k, v = project(i, old["h"][i][:, ix] + di, new["pos"])
            if maps is not None:
                ko, vo = project_raw(i, old["h"][i][:, :NI])
                y = d[0, :NI] @ maps[i]
                k = torch.cat([rope(ko + y[None, :, :256], new["pos"][:, :NI]), k[:, NI:]], dim=1)
                v = torch.cat([vo + y[None, :, 256:], v[:, NI:]], dim=1)
            kv.append((k, v))
        return kv

    def project_raw(i: int, h):  # K before its rotation, V
        x, q = rms_norm(h, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"]), f"prefix_lm.layers.{i}.self_attn."
        return m.lin(x, q + "k_proj"), m.lin(x, q + "v_proj")

    def image_old(new: dict, old: dict) -> list:
        """The prompt's rows run through every layer on the newest state, over the earlier frame's image K/V."""
        h, pos, kv = new["h"][0], new["pos"], []
        ht = h[:, NI:]
        for i in range(m.L):
            full = torch.cat([old["h"][i][:, :NI], ht], dim=1)
            x = rms_norm(full, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"])
            k, v, h2 = m._prefix_layer(i, full, x, pos, torch.zeros(1, 1, 1, full.shape[1], device=dev), i < m.L - 1)
            ht = h2[:, NI:] if h2 is not None else ht
            kv.append((k, v))
        return kv

    starts, t0 = (0, 2, 4, 6, 9), time.time()
    # Fit: per-layer scales of the change, and the linear maps, on lag 1 of the fit episodes.
    num = {s: torch.zeros(2, m.L, dtype=torch.float64, device=dev) for s in starts}
    den = {s: torch.zeros(2, 1, dtype=torch.float64, device=dev) for s in starts}
    gram = torch.zeros(2048, 2048, dtype=torch.float64, device=dev)
    cross = [torch.zeros(2048, 512, dtype=torch.float64, device=dev) for _ in range(m.L)]
    nfit = 0
    for i in [i for i in range(n) if episodes[i] in fit_eps]:
        new, old = (gemma(*encode(i, l)[:2]) for l in (0, 1))
        ix = idx(new, old)
        ds = [(a - b[:, ix])[0] for a, b in zip(new["h"], old["h"])]
        for s in starts:
            for r, part in enumerate((slice(0, NI), slice(NI, None))):
                den[s][r] += ds[s][part].double().pow(2).sum()
                for j in range(s, m.L):
                    num[s][r, j] += (ds[s][part].double() * ds[j][part].double()).sum()
        x = ds[0][:NI].double()
        gram += x.T @ x
        for j in range(m.L):
            (ka, va), (kb, vb) = project_raw(j, new["h"][j][:, :NI]), project_raw(j, old["h"][j][:, :NI])
            cross[j] += x.T @ torch.cat([ka - kb, va - vb], dim=-1)[0].double()
        nfit += 1
    alpha = {s: (num[s] / den[s]).float() for s in starts}
    reg = gram + args.ridge * gram.diagonal().mean() * torch.eye(2048, dtype=torch.float64, device=dev)
    maps = [torch.linalg.solve(reg, c).float() for c in cross]
    print(f"fitted on {nfit} frames of {len(fit_eps)} episodes, {time.time() - t0:.0f} s", flush=True)
    for s in starts:
        print(f"  scales from layer {s}: image {[round(float(a), 2) for a in alpha[s][0]]}", flush=True)

    out: dict[str, list] = {}
    ref, gen = [], torch.Generator(device=dev).manual_seed(4321)
    test = [i for i in range(n) if episodes[i] not in fit_eps]
    for i in test:
        eps = torch.randn(1, args.samples, m.horizon, m.action_dim, device=dev, generator=gen)

        def act(kv, g, late: int = 0) -> torch.Tensor:
            e = torch.roll(eps, late, dims=2)  # action late + j starts from the reference's noise of action j
            return m.sample(kv, g["valid"], g["pos0"], e, "euler10")[:, :, late: late + 8, :8].float().cpu()

        tok, ids, _ = encode(i, 0)
        new = gemma(tok, ids)
        ref.append(act(new["kv"], new))
        for l, lag in enumerate(lags):
            if lag == 0:
                continue
            told, iold, rec = encode(i, l)
            old = gemma(told, iold)
            if args.late:
                for name, kv, g in (("stale", old["kv"], old), ("image old", image_old(new, old), new)):
                    out.setdefault(f"lag {lag}: {name}", []).append(act(kv, g))
                    if 8 + lag <= m.horizon:
                        out.setdefault(f"lag {lag}: {name}, late", []).append(act(kv, g, lag))
                if 2 * lag in lags:
                    older = gemma(*encode(i, lags.index(2 * lag))[:2])
                    ix = idx(old, older)
                    for a in (0.25, 0.5, 1.0):
                        kv = [project(j, h + a * (h - h2[:, ix]), old["pos"]) for j, (h, h2) in enumerate(zip(old["h"], older["h"]))]
                        out.setdefault(f"lag {lag}: extrap {a}", []).append(act(kv, old))
                continue
            arms = {"stale": (old["kv"], old), "image old": (image_old(new, old), new), "linear": (delta(new, old, 0, alpha, maps), new)}
            for s in starts:
                arms[f"delta {s}"] = (delta(new, old, s), new)
                arms[f"fitted {s}"] = (delta(new, old, s, alpha), new)
            v3 = gemma(encode(i, 0, prev=rec)[0], ids)
            arms["vit3, Gemma new"] = (v3["kv"], v3)
            arms["vit3, fitted 4"] = (delta(v3, old, 4, alpha), v3)
            arms["vit3, linear"] = (delta(v3, old, 0, alpha, maps), v3)
            for name, (kv, g) in arms.items():
                out.setdefault(f"lag {lag}: {name}", []).append(act(kv, g))
    ref = torch.cat(ref)
    sd = ref.var(1).mean(dim=(0, 1)).sqrt()
    res = {}
    for name, xs in out.items():
        x = torch.cat(xs)
        e = energy_coefficient(x, ref)
        res[name] = {"e_coef": round(float(e.mean()), 4), "e_median": round(float(e.median()), 4),
                     "e_p95": round(float(e.quantile(0.95)), 4),
                     "shift_max": round(float(((x - ref).mean(dim=(0, 1, 2)) / sd).abs().max()), 3),
                     "spread": round(float((x.var(1).mean(dim=(0, 1)).sqrt() / sd).mean()), 3)}
        print(f"{name:28s} {res[name]}", flush=True)
    print(f"{len(test)} frames x {args.samples} samples, {time.time() - t0:.0f} s", flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"frames": len(test), "samples": args.samples, "arms": res,
                                                  "scales": {s: alpha[s].tolist() for s in starts}}, indent=1))


if __name__ == "__main__":
    main()
