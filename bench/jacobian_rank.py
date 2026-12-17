#!/usr/bin/env python
"""The small model's derivative between calls, cheaply (2026-12-17; pi05_train/derivative.py's idea with train_diff.py --derivative's S).

  step 1  S's prefix and one expert pass on the earlier frame; d(the 64 actions) / d(K/V) for all 64 at once (the expert is small)
  step 2  the R directions of the 64 that depend most on the K/V, for this frame and this noise (eigenvectors of a 64 x 64 matrix, on the CPU)
  step 3  only those R back through Gemma and the last SigLIP layers: J_R [R, 2 * 256 * 1152];  a call: U (J_R change)
Accuracy: the correction for the real next frame with R directions against all 64, per sample, and the energy coefficient of the resulting
actions; "fixed": the R directions that were best over the first half of the frames. Time: eager, and as CUDA graphs.
  python bench/jacobian_rank.py --small checkpoints/f3 --out results/jacobian_rank.json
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
    p.add_argument("--small", default="checkpoints/f3")
    p.add_argument("--cut", type=int, default=14)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--ranks", default="4,8,16,32")
    p.add_argument("--out", default=str(ROOT / "results/jacobian_rank.json"))
    args = p.parse_args()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from pi05_train.model import Pi05Torch
    from pi05_train.train_bridge import collate, eval_pairs, teach, to_device
    from pi05_train.train_diff import DiffStudent, finished
    from pi05_train.train_distill import energy_coefficient

    dev, model, res = "cuda", str(ROOT / "checkpoints/pi05_droid_vllm"), {}
    ranks = [int(x) for x in args.ranks.split(",")]
    teacher = Pi05Torch(model, device=dev, dtype=torch.bfloat16)
    st = DiffStudent(str(ROOT / args.small), "pool2", 0.7, cut=args.cut)
    for v in st.m.w.values():
        v.requires_grad_(False)
    items, gen = eval_pairs(ROOT / "data/droid101_dev.npz", model, args.frames, predict=True), torch.Generator(dev).manual_seed(0)
    sd, eye = None, torch.eye(64, device=dev)

    def step1(h1, ids, x_row):
        """x_row [1, 1, 15, 32], the newest frame's rows. Returns (K/V with their graph back to h1, cotangents per K/V tensor, Gram matrix)."""
        kv, valid, pos0 = st.rest(h1, ids)
        leaf = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in kv]
        y = -0.7 * st.m.velocity(leaf, valid, pos0, x_row, torch.full((1, 1), 0.7, device=dev)).float()[0, 0, :8, :8] / sd
        cot = torch.autograd.grad(y.reshape(64), [t for pair in leaf for t in pair], eye, is_grads_batched=True, allow_unused=True)
        used = [(t, c) for t, c in zip([t for pair in kv for t in pair], cot) if c is not None]
        gram = sum((f := c.flatten(1).float()) @ f.T for _, c in used)
        return used, gram

    def step3(used, u, h1):
        mixed = [torch.einsum("or,o...->r...", u.to(c.dtype), c) for _, c in used]
        return torch.autograd.grad([t for t, _ in used], h1, mixed, is_grads_batched=True, retain_graph=True)[0]

    got, refs, full_d, kept = {}, [], [], {r: [] for r in ranks}
    with sdpa_kernel(SDPBackend.MATH):
        for n, it in enumerate(items):
            b = to_device(collate([it]), dev)
            eps = torch.randn(1, args.samples, 15, 32, device=dev, generator=gen)
            e = torch.roll(eps, 1, dims=2)
            with torch.no_grad():
                y, x_old = teach(teacher, b["new"], b["ids_new"], eps)[0, :, :8, :8], finished(teacher, b["old"], b["ids"], e)
                if sd is None:
                    sd = torch.tensor([0.0] * 8, device=dev) + 1
                    many = teach(teacher, b["new"], b["ids_new"], torch.randn(1, 64, 15, 32, device=dev, generator=gen))[0, :, :8, :8]
                    sd = many.var(0).mean(0).sqrt().clamp_min(1e-3)
                h = st.hidden(torch.cat([b["new"], b["old"]]).flatten(0, 1)).float()
                x_t = 0.3 * x_old + 0.7 * e
                ahead = torch.roll(x_t, -1, dims=2)
                kv, valid, pos0 = st.rest(h[2:], b["ids"])
                tt = torch.full(x_t.shape[:2], 0.7, device=dev)
                start = x_old[0, :, 1:9, :8] - 0.7 * (st.m.velocity(kv, valid, pos0, ahead, tt)[:, :, :-1] - st.m.velocity(kv, valid, pos0, x_t, tt)
                                                      [:, :, 1:]).float()[0, :, :8, :8]
            d = (h[:2] - h[2:]).flatten()
            refs.append(y.cpu())
            got.setdefault("start", []).append(start.cpu())
            for s in range(args.samples):
                h1 = h[2:].detach().clone().requires_grad_(True)
                used, gram = step1(h1, b["ids"], ahead[:, s: s + 1])
                J = step3(used, eye, h1).float().flatten(1)
                full = J @ d  # [64], in units of sd
                vecs = torch.linalg.eigh(gram.double().cpu())[1].flip(1).float().to(dev)
                full_d.append(full.cpu())
                for r in ranks:
                    kept[r].append((vecs[:, :r] @ (vecs[:, :r].T @ full)).cpu())
                del used, J
            if n % 16 == 0:
                print(f"{n + 1}/{len(items)}", flush=True)
        F, S, ref = len(items), args.samples, torch.stack(refs)
        full_, start = torch.stack(full_d).view(F, S, 64), torch.stack(got["start"])
        unit = sd.cpu()
        fit = full_[: F // 2].flatten(0, 1)
        basis = torch.linalg.eigh((fit.T @ fit).double())[1].flip(1).float()

        def score(name, c):
            x = start + c.view(F, S, 8, 8) * unit
            err = ((c - full_).norm(dim=2) / full_.norm(dim=2).clamp_min(1e-6))[F // 2:]
            ec = energy_coefficient(x[F // 2:], ref[F // 2:])
            res[name] = {"relative_error_median": round(float(err.median()), 3), "relative_error_p90": round(float(err.quantile(0.9)), 3),
                         "energy": round(float(ec.mean()), 4)}
            print(name, res[name], flush=True)

        score("no correction", torch.zeros_like(full_))
        score("all 64", full_)
        for r in ranks:
            score(f"{r} chosen per frame and noise", torch.stack(kept[r]).view(F, S, 64))
            score(f"{r} fixed", full_ @ basis[:, :r] @ basis[:, :r].T)

        # ---- time
        h1 = h[2:].detach().clone().requires_grad_(True)
        for r in ranks[:3]:
            u = vecs[:, :r].contiguous()
            for how in ("eager", "CUDA graphs"):
                try:
                    if how == "eager":
                        def one():
                            used, gram = step1(h1, b["ids"], ahead[:, :1])
                            t1 = time.perf_counter()
                            v = torch.linalg.eigh(gram.double().cpu())[1].flip(1)[:, :r].float().to(dev)
                            return step3(used, v, h1), t1
                    else:
                        u_in, pool = u.clone(), torch.cuda.graph_pool_handle()
                        for _ in range(2):
                            used, gram = step1(h1, b["ids"], ahead[:, :1])
                            step3(used, u_in, h1)
                        torch.cuda.synchronize()
                        g1, g3 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g1, pool=pool):
                            used, gram = step1(h1, b["ids"], ahead[:, :1])
                        with torch.cuda.graph(g3, pool=pool):
                            J3 = step3(used, u_in, h1)

                        def one():
                            g1.replay()
                            v = torch.linalg.eigh(gram.double().cpu())[1].flip(1)[:, :r].float()
                            t1 = time.perf_counter()
                            u_in.copy_(v)
                            g3.replay()
                            return J3, t1
                    ts, t1s = [], []
                    for _ in range(12):
                        torch.cuda.synchronize()
                        a = time.perf_counter()
                        _, t1 = one()
                        torch.cuda.synchronize()
                        ts.append((time.perf_counter() - a) * 1e3)
                        t1s.append((t1 - a) * 1e3)
                    res[f"time, {r} directions, {how}"] = {"ms": round(float(np.median(ts[2:])), 1), "until the directions are chosen": round(float(np.median(t1s[2:])), 1)}
                except Exception as ex:  # noqa: BLE001
                    res[f"time, {r} directions, {how}"] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
                print(f"time, {r} directions, {how}", res[f"time, {r} directions, {how}"], flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
