#!/usr/bin/env python
"""The small model's derivative between calls, by hand (pi05_train/fast_vjp.py), 2026-12-17: time of each part, bf16, eager and as CUDA
graphs, and what R directions lose (the correction for the real next frame, per sample, against all 64). Also how far the differences that
train_diff.py --derivative trains with (S at h1 +- step d) are from the derivative.
  python bench/small_vjp_bench.py --small checkpoints/f3 --out results/small_vjp_bench.json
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


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--small", default="checkpoints/f3")
    p.add_argument("--cut", type=int, default=14)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--ranks", default="4,8,12,16,24,64")
    p.add_argument("--compile", action="store_true", help="with --fp8: the elementwise parts fused by torch.compile")
    p.add_argument("--profile", action="store_true", help="also list the backward pass's GPU time per operation")
    p.add_argument("--fp8", action="store_true", help="the backward pass's large products on the engine's FP8 kernels (derivative_lane.py)")
    p.add_argument("--out", default=str(ROOT / "results/small_vjp_bench.json"))
    args = p.parse_args()
    from pi05_train.fast_vjp import FastVJP
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_diff import DiffStudent

    dev, model, res = "cuda", str(ROOT / "checkpoints/pi05_droid_vllm"), {"small": args.small}
    st = DiffStudent(str(ROOT / args.small), "pool2", 0.7, cut=args.cut)
    V = FastVJP(st.m, args.cut, time=0.7, skip=st.skip, pool=True)
    plain = V
    if args.fp8:
        from pi05_vllm.derivative_lane import _small_vjp

        V = _small_vjp()(st.m, args.cut, time=0.7, skip=st.skip, pool=True, compiled=args.compile)
    ranks, gen = [int(x) for x in args.ranks.split(",")], torch.Generator(dev).manual_seed(0)
    items = eval_pairs(ROOT / "data/droid101_dev.npz", model, args.frames, predict=True)
    sd = torch.tensor([0.142, 0.144, 0.137, 0.137, 0.155, 0.153, 0.15, 0.205], device=dev)  # the original model's on dev
    C = torch.zeros(64, 15, 32, device=dev)
    for i in range(64):
        C[i, i // 8, i % 8] = 1.0 / sd[i % 8]
    fp8, lost, steps = [], {r: [] for r in ranks}, {s: [] for s in (0.5, 0.25, 0.0)}
    for it in items:
        b = to_device(collate([it]), dev)
        h = st.hidden(torch.cat([b["new"], b["old"]]).flatten(0, 1))
        h1, d = h[2:], (h[:2].float() - h[2:].float()).flatten()
        for _ in range(args.samples):
            x_t = torch.randn(15, 32, device=dev, generator=gen)
            f = plain.forward(h1, b["ids"][0], x_t)
            kv = plain.expert_backward(f, C)
            full, u = plain.prefix_backward(f, kv).float().flatten(1) @ d, V.choose(kv, 64)
            if args.fp8:
                fp8.append(float((V.prefix_backward(f, kv).float().flatten(1) @ d - full).norm() / full.norm().clamp_min(1e-9)))
            for s in steps:
                st.dstep, st.rows = s, "same"
                v = st._change_by_derivative(x_t[None, None], b["new"], b["old"], b["ids"], False)[0, 0, :8, :8]
                steps[s].append(float(((-0.7 * v / sd).flatten() - full).norm() / full.norm().clamp_min(1e-9)))
            for r in ranks:
                lost[r].append(float((full - u[:, :r] @ (u[:, :r].T @ full)).norm() / full.norm().clamp_min(1e-9)))
    res["error of R directions"] = {r: {"median": round(float(np.median(v)), 3), "p90": round(float(np.quantile(v, 0.9)), 3)} for r, v in lost.items()}
    res["differences against the derivative"] = {s: {"median": round(float(np.median(v)), 3), "p90": round(float(np.quantile(v, 0.9)), 3)} for s, v in steps.items()}
    if fp8:
        res["FP8 against bf16, 64 directions"] = {"median": round(float(np.median(fp8)), 3), "p90": round(float(np.quantile(fp8, 0.9)), 3)}
        print("FP8 against bf16", res["FP8 against bf16, 64 directions"], flush=True)
    print(res["error of R directions"], res["differences against the derivative"], flush=True)

    def timed(fn, n=24):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            a = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - a) * 1e3)
        return round(float(np.median(ts[6:])), 2)

    ids = torch.as_tensor(b["ids"][0], device=dev)
    if args.profile:  # GPU time per kernel of the backward pass, 8 directions
        from torch.profiler import ProfilerActivity, profile

        f = V.forward(h1, ids, x_t)
        few = [tuple(t[:8].clone() for t in pair) for pair in V.expert_backward(f, C)]
        for _ in range(3):
            V.prefix_backward(f, few)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(4):
                V.prefix_backward(f, few)
            torch.cuda.synchronize()
        table = lambda shapes: prof.key_averages(group_by_input_shape=shapes).table(  # noqa: E731
            sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=44, max_shapes_column_width=70)
        print(table(False), table(True), sep="\n", flush=True)
    for graphs in (False, True):
        pool, out, holder = torch.cuda.graph_pool_handle(), {}, {}

        def part(name, fn):
            fn()
            if not graphs:
                out[name] = timed(fn)
                return fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                r = fn()
            out[name], holder[name] = timed(g.replay), g
            return r

        f = part("forward", lambda: V.forward(h1, ids, x_t))
        kv, _ = part("expert_backward, 64", lambda: V.expert_backward(f, C, cond=True))
        out["choose (CPU)"] = timed(lambda: V.choose(kv, 8))
        for r in ranks:
            few = [tuple(t[:r].clone() for t in pair) for pair in kv]
            part(f"prefix_backward, {r}", lambda: V.prefix_backward(f, few))
        res["ms, CUDA graphs" if graphs else "ms, eager"] = out
        print("CUDA graphs" if graphs else "eager", out, flush=True)
    res["prompt tokens"] = len(ids)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
