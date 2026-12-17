#!/usr/bin/env python
"""The derivative policy in the engine (pi05_vllm/derivative_lane.py), 2026-12-17: its actions against PyTorch, then the latency of call().

  check     call() with all 64 directions and with --ranks, against train_diff.DiffStudent (exact derivative, bf16) on the lane's own x_old;
            "the correction's size" is the scale to compare with
  latency   call() after a prepare() (not timed, its time is listed), back to back and at 15 Hz, with the change check, and a call that falls back
  python bench/derivative_lane_bench.py --small checkpoints/f3 [--cut 14] --out results/derivative_bench.json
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
    p.add_argument("--full", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--full-levers", default="schedule=euler10")
    p.add_argument("--strict", default="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h", help="the fallback's levers (A17)")
    p.add_argument("--strict-model", default=str(ROOT / "checkpoints/a14_s2"))
    p.add_argument("--small", default="checkpoints/f3")
    p.add_argument("--cut", type=int, default=None, help="for a checkpoint that was not trained with --derivative")
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--pace-iters", type=int, default=200)
    p.add_argument("--out", default=str(ROOT / "results/derivative_bench.json"))
    args = p.parse_args()
    import os

    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_diff import DiffStudent
    from pi05_vllm.derivative_lane import DerivativeLane
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath

    items = eval_pairs(ROOT / "data/droid101_dev.npz", args.full, args.frames, predict=True)
    noise = [np.random.default_rng(i).standard_normal((15, 32), dtype=np.float32) for i in range(len(items))]
    full = Pi05FastPath.from_llm(make_llm(args.full, gpu_memory_utilization=0.2), lossy=args.full_levers)
    os.environ["PI05_STASH_KEY"] = "pi05/strict"
    strict = Pi05FastPath.from_llm(make_llm(args.strict_model, gpu_memory_utilization=0.2, eager=True), lossy=args.strict)
    os.environ.pop("PI05_STASH_KEY")
    sd = None if args.cut is None else [0.142, 0.144, 0.137, 0.137, 0.155, 0.153, 0.15, 0.205]
    res = {"small": args.small, "ranks": args.ranks}
    st = DiffStudent(str(ROOT / args.small), "pool2", 0.7, dstep=0.0, cut=args.cut, rows="same")
    want, size = [], []
    with torch.no_grad():
        for it, nz in zip(items, noise):
            b, x_old = to_device(collate([it]), "cuda"), full.infer(it["old"], it["ids"], noise=nz)
            y = st.correct(torch.from_numpy(x_old).cuda()[None, None], torch.from_numpy(nz).cuda()[None, None], b["new"], b["ids_new"], b["old"],
                           b["ids"], states=b)[0, 0, :8, :8].float().cpu().numpy()
            want.append(y)
            size.append(float(np.linalg.norm(y - x_old[:8, :8])))
    del st
    torch.cuda.empty_cache()
    res["the correction's size"] = round(float(np.mean(size)), 4)
    for r in (64, args.ranks):
        fast, err = DerivativeLane(full, str(ROOT / args.small), ranks=r, cap=0.0, cut=args.cut, sd=sd), []
        for it, nz, w in zip(items, noise, want):
            fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], nz)  # captures this prompt length's graphs the first time
            err.append(float(np.linalg.norm(fast.call(it["new"], it["s_new"]) - w)))
        res[f"distance to PyTorch, {r} directions"] = round(float(np.mean(err)), 4)
        print(f"{r} directions: mean distance to PyTorch {np.mean(err):.4f}; the correction's size {np.mean(size):.4f}", flush=True)
    for it, nz in zip(items, noise):
        strict.infer(it["new"], it["ids_new"], noise=nz)
    ids0, one, two = fast.warm(len(items[0]["ids"]))
    parts = {"the original, 10 steps": lambda: full.infer(items[0]["old"], items[0]["ids"], noise=noise[0]), "S, first layers": fast.g_hidden.replay,
             "S forward, expert backward": one.replay, "eigenvectors (CPU)": lambda: np.linalg.eigh(fast.gram.double().cpu().numpy()),
             "prefix backward": two.replay}
    res["prepare's parts, ms"] = {}
    for k, fn in parts.items():
        ts = []
        for _ in range(40):
            torch.cuda.synchronize()
            a = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - a) * 1e3)
        res["prepare's parts, ms"][k] = round(float(np.median(ts[10:])), 2)
    print("prepare's parts", res["prepare's parts, ms"], flush=True)
    inf = float("inf")
    for name, iters, hz, limit in (("back_to_back", args.iters, 0.0, None), ("paced_15hz", args.pace_iters, 15.0, None),
                                   ("checked", args.iters, 0.0, (inf, inf)), ("checked_15hz", args.pace_iters, 15.0, (inf, inf)),
                                   ("to_strict_15hz", args.pace_iters, 15.0, (-1.0, inf)), ("to_strict_by_size_15hz", args.pace_iters, 15.0, (inf, -1.0))):
        ts, pre, t_next = [], [], time.perf_counter()
        for i in range(iters + 20):
            it, nz = items[i % len(items)], noise[i % len(items)]
            a = time.perf_counter()
            fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], nz)
            pre.append((time.perf_counter() - a) * 1e3)
            if hz:  # late by however much prepare() overruns the frame period
                t_next = max(t_next + 1.0 / hz, time.perf_counter())
                while time.perf_counter() < t_next:
                    time.sleep(0.0005) if t_next - time.perf_counter() > 0.002 else None
            a = time.perf_counter()
            if limit is None:
                fast.call(it["new"], it["s_new"])
            else:
                why = fast.call_or_full(it["new"], it["s_new"], it["ids_new"], nz, strict, *limit, max_age=1.0)[1]
                assert why == ("change" if limit[0] < 0 else "size" if limit[1] < 0 else "")
            ts.append((time.perf_counter() - a) * 1e3)
        q = lambda x, a: round(float(np.percentile(x[20:], a)), 4)  # noqa: E731
        res[name] = {"call_p50": q(ts, 50), "call_p90": q(ts, 90), "call_p99": q(ts, 99), "prepare_p50": q(pre, 50), "prepare_p99": q(pre, 99)}
        print(name, res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
