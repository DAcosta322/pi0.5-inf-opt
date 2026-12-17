#!/usr/bin/env python
"""The original model's derivative between calls, by hand (pi05_train/fast_vjp.py): how good with R directions, and how long.

Per frame (clean dev pairs, the earlier frame with the predicted state, one noise per sample):
  forward            the rest of SigLIP from layer `cut`, Gemma, the expert's steps, keeping what the backward pass needs
  expert_backward    d(the 64 actions) / d(K/V), all 64 at once
  choose             the R of them that depend most on the K/V (eigenvectors of a 64 x 64 matrix)
  prefix_backward    those R through Gemma and SigLIP's last layers: J_R
Accuracy: J_R applied to the real change h(newest) - h(earlier), against central differences in fp32 (step 0.1); energy coefficient of the
earlier frame's actions plus that correction, against the original model on the newest frame with the same noise. Both at the same rows:
the derivative is the model's own at that noise, so adding it to the actions read one step late would count the motion twice.
Time: eager and as CUDA graphs, bf16.
--cheap: the backward pass through fewer MLP units and without the rows of black padding (16 directions, and the first 8 of them), with a cap of
5 noise stds, and the state's part from the prompt rows' gradients: d(actions) / d(embeddings) times the change of the prompt's embeddings.
  python bench/fast_vjp_bench.py --out results/fast_vjp_bench.json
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cut", type=int, default=14)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--ranks", default="2,4,8,16,32")
    p.add_argument("--schedules", default="euler10,warp4s070")
    p.add_argument("--cheap", action="store_true")
    p.add_argument("--units", default="1,0.5,0.25,0.125,0.0625")
    p.add_argument("--out", default=str(ROOT / "results/fast_vjp_bench.json"))
    args = p.parse_args()
    from pi05_train.derivative import Derivative
    from pi05_train.fast_vjp import FastVJP, content_rows
    from pi05_train.model import Pi05Torch
    from pi05_train.train_bridge import collate, eval_pairs, teach, to_device
    from pi05_train.train_diff import capped, finished
    from pi05_train.train_distill import energy_coefficient

    dev, model, res = "cuda", str(ROOT / "checkpoints/pi05_droid_vllm"), {}
    ranks = [int(x) for x in args.ranks.split(",")]
    m = Pi05Torch(model, device=dev, dtype=torch.bfloat16)
    exact = Derivative(model, args.cut)  # fp32
    V = {s: FastVJP(m, args.cut, s) for s in args.schedules.split(",")}
    items, gen = eval_pairs(ROOT / "data/droid101_dev.npz", model, args.frames, predict=True), torch.Generator(dev).manual_seed(0)
    many = torch.cat([teach(m, (b := to_device(collate([it]), dev))["new"], b["ids_new"], torch.randn(1, 32, 15, 32, device=dev, generator=gen))
                      [0, None, :, :8, :8] for it in items[::8]])
    sd = many.var(1).mean(dim=(0, 1)).sqrt().clamp_min(1e-3)
    C = torch.zeros(64, 15, 32, device=dev)
    for i in range(64):
        C[i, i // 8, i % 8] = 1.0 / sd[i % 8]  # the first 8 actions in units of the noise

    units = [float(u) for u in args.units.split(",")]
    table = m.w["prefix_lm.embed_tokens.weight"].float() * 2048**0.5
    refs, start, true, est, st_true, st_est, kept_rows = [], [], [], {}, [], [], []
    for n, it in enumerate(items):
        b = to_device(collate([it]), dev)
        eps = torch.randn(1, args.samples, 15, 32, device=dev, generator=gen)
        e = eps
        refs.append(teach(m, b["new"], b["ids_new"], eps)[0, :, :8, :8].float().cpu())
        with torch.no_grad():
            h0, h1 = exact.hidden(b["new"])[0], exact.hidden(b["old"])[0]
            d, ids = h0 - h1, b["ids"][0]
            x = exact.actions(torch.stack([h1 + 0.1 * d, h1 - 0.1 * d, h1, h1]), [ids] * 3 + [b["ids_new"][0]], e)
            st_true.append((x[3] - x[2])[:, :8].cpu() / sd.cpu())
            start.append(finished(m, b["old"], b["ids"], e)[0, :, :8, :8].float().cpu())
            true.append(((x[0] - x[1]) / 0.2)[:, :8].cpu() / sd.cpu())  # [S, 8, 8]
        for s_name, v in V.items():
            for s in range(args.samples):
                f = v.forward(h1.to(m.dtype), ids, e[0, s])
                kv = v.expert_backward(f, C)
                if args.cheap:
                    U, rows = v.choose(kv, 16), content_rows(it["old"], len(ids)).to(dev)
                    kept_rows.append(len(rows))
                    few = [tuple(torch.einsum("or,o...->r...", U.to(t.dtype), t) for t in pair) for pair in kv]
                    new = b["ids_new"][0]
                    de = table[torch.as_tensor(new, device=dev)] - table[torch.as_tensor(ids, device=dev)] if len(new) == len(ids) else None
                    for frac in units:
                        for where in ("all rows", "content rows"):
                            J, Jt = v.prefix_backward(f, few, units=frac, rows=None if where == "all rows" else rows, text=True)
                            c = torch.einsum("rjkl,jkl->r", J.float(), d)
                            for r in (16, 8, 4):
                                est.setdefault((s_name, f"{r} directions, {frac:g} of the units, {where}"), []).append((U[:, :r] @ c[:r]).cpu())
                            if frac == 0.25 and where == "content rows":
                                c = torch.zeros(16, device=dev) if de is None else torch.einsum("rtd,td->r", Jt.float(), de)
                                st_est.append((U @ c).cpu() if de is not None else torch.full((64,), float("nan")))
                    continue
                J = v.prefix_backward(f, kv).float()
                full = torch.einsum("ojkl,jkl->o", J, d)
                est.setdefault((s_name, 64), []).append(full.cpu())
                U = v.choose(kv, 64)
                for r in ranks:
                    u = U[:, :r]
                    est.setdefault((s_name, r), []).append((u @ (u.T @ full)).cpu())
        if n % 8 == 0:
            print(f"{n + 1}/{len(items)}", flush=True)
    F, S = len(items), args.samples
    ref, st, tr = torch.stack(refs), torch.stack(start), torch.stack(true).reshape(F, S, 64)
    unit = sd.cpu()
    state = torch.stack(st_true).reshape(F, S, 64)

    def score(name, c, tr=tr, use=slice(None)):
        err = (c - tr).norm(dim=2) / tr.norm(dim=2).clamp_min(1e-6)
        e_of = lambda z: round(float(energy_coefficient(capped(st + z.view(F, S, 8, 8) * unit, st, unit, 5.0)[use], ref[use]).mean()), 4)  # noqa: E731
        res[name] = {"error_median": round(float(err[use].median()), 3), "error_p90": round(float(err[use].quantile(0.9)), 3),
                     "energy, cap 5": e_of(c), "and the exact state part": e_of(c + state)}
        print(name, res[name], flush=True)

    score("no correction", torch.zeros_like(tr))
    score("central differences, fp32", tr)
    for (s_name, r), c in est.items():
        score(f"{s_name}, {r} directions" if isinstance(r, int) else f"{s_name}, {r}", torch.stack(c).view(F, S, 64))
    if args.cheap:
        res["content rows of 512 + prompt"] = kept_rows[:: S * len(V)]
        got = torch.stack(st_est).view(F, len(V), S, 64)[:, 0]
        same = torch.isfinite(got[:, 0, 0]) & (state.flatten(1).norm(dim=1) > 0)
        print(f"state part: {int(same.sum())} of {F} frames have prompts of equal length that differ", flush=True)
        ratio = (got - state)[same].flatten(1).norm(dim=1) / state[same].flatten(1).norm(dim=1)
        cos = (got * state)[same].flatten(1).sum(1) / (got[same].flatten(1).norm(dim=1) * state[same].flatten(1).norm(dim=1))
        res["state part from the prompt's gradients"] = {"frames": int(same.sum()), "error_median": round(float(ratio.median()), 3),
                                                         "cosine_median": round(float(cos.median()), 3)}
        print("state part from the prompt's gradients", res["state part from the prompt's gradients"], flush=True)

    def timed(fn, n=14):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            a = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - a) * 1e3)
        return round(float(np.median(ts[4:])), 2)

    h1b, e1, Cr = h1.to(m.dtype), e[0, 0].clone(), C
    for s_name, v in V.items():
        f = v.forward(h1b, ids, e1)
        kv = v.expert_backward(f, Cr)
        out = {"forward": timed(lambda: v.forward(h1b, ids, e1)), "expert_backward, 64": timed(lambda: v.expert_backward(f, Cr)),
               "choose": timed(lambda: v.choose(kv, 8))}
        sizes = [(r, 1.0, None) for r in ranks] if not args.cheap else [(r, u, w) for r in (8, 16) for u in units for w in (None, rows)]
        label = lambda r, u, w: f"prefix_backward, {r}" + ("" if not args.cheap else f", {u:g} units, {'all' if w is None else len(w)} rows")  # noqa: E731
        for r, u, w in sizes:
            few = [tuple(t[:r].clone() for t in pair) for pair in kv]
            out[label(r, u, w)] = timed(lambda: v.prefix_backward(f, few, units=u, rows=w))
        res[f"ms, eager, {s_name}"] = out
        print(s_name, "eager", out, flush=True)
        pool, out, ids_t = torch.cuda.graph_pool_handle(), {}, torch.as_tensor(ids, device=dev)
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                fg = v.forward(h1b, ids_t, e1)
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2, pool=pool):
                v.expert_backward(fg, Cr)
            out.update({"forward": timed(g.replay), "expert_backward, 64": timed(g2.replay)})
            for r, u, w in sizes:
                few = [tuple(t[:r].clone() for t in pair) for pair in kv]
                g3 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g3, pool=pool):
                    v.prefix_backward(fg, few, units=u, rows=w)
                out[label(r, u, w)] = timed(g3.replay)
        except Exception as ex:  # noqa: BLE001
            out["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        res[f"ms, CUDA graphs, {s_name}"] = out
        print(s_name, "CUDA graphs", out, flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
