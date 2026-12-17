#!/usr/bin/env python
"""The difference policy in the engine (pi05_vllm/difference.py), 2026-12-17: checks, then the latency of call().

  check 1   the full lane's 10 steps on the earlier frame against PyTorch's, relative
  check 2   against PyTorch (pi05_train/train_diff.DiffStudent on the original model's 10 steps)
  latency   call() with a prepare() before every call (not timed), back to back and at 15 Hz; with --strict, call_or_full() on the same
            frames (the change check runs during the call) and on frames that it sends to the strict lane
  python bench/diff_bench.py --small checkpoints/s1 --levers weights=q1v_s1,kernels=best,tokens=pool2 --out results/diff_bench_s1.json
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
    p.add_argument("--small", default=str(ROOT / "checkpoints/s1"))
    p.add_argument("--levers", default="weights=q1v_s1,kernels=best,tokens=pool2", help="the small lane's, without its schedule")
    p.add_argument("--strict", default="", help="the fallback's levers on --full, e.g. H2's; empty: no fallback timed")
    p.add_argument("--tokens", default="pool2")
    p.add_argument("--time", type=float, default=0.7)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--pace-iters", type=int, default=200)
    p.add_argument("--out", default=str(ROOT / "results/diff_bench.json"))
    args = p.parse_args()
    from pi05_train.model import Pi05Torch
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_diff import DiffStudent, finished
    from pi05_vllm.difference import DifferenceLane, make_lanes

    items = eval_pairs(ROOT / "data/droid101_dev.npz", args.full, args.frames, predict=True)
    note = json.loads((pathlib.Path(args.small) / "config.json").read_text()).get("distilled") or {}
    mean, group = note.get("mean", ""), int(note.get("group", 8))  # train_diff.py --mean: prepare() takes a group of noises
    noise = [np.random.default_rng(i).standard_normal((group, 15, 32) if mean else (15, 32), dtype=np.float32) for i in range(len(items))]
    want, old = [], []
    with torch.no_grad():
        teacher, st = Pi05Torch(args.full), DiffStudent(args.small, args.tokens, args.time)
        st.refresh()
        for it, nz in zip(items, noise):
            b = to_device(collate([it]), "cuda")
            e = torch.roll(torch.from_numpy(nz).cuda().view(1, -1, 15, 32), 1, dims=2)
            x_old = finished(teacher, b["old"], b["ids"], e)
            want.append(st.correct(x_old, e, b["new"], b["ids_new"], b["old"], b["ids"])[0, 0].float().cpu().numpy())
            old.append(x_old[0, 0, 1:].cpu().numpy())  # what the actions would be without the small model
        del teacher, st, x_old
    torch.cuda.empty_cache()
    full, small, *strict = make_lanes(args.full, args.full_levers, args.small, f"schedule=once{round(100 * args.time):03d},{args.levers}",
                                      args.strict or None)
    fast, res = DifferenceLane(full, small, args.time, mean), {"mean": mean, "small": args.small, "levers": args.levers, "full_levers": args.full_levers}
    rel = lambda a, b: float(np.linalg.norm(a[:, :8] - b[:, :8]) / np.linalg.norm(b[:, :8]))  # noqa: E731
    same, err, eff = [], [], []
    for it, nz, w, o in zip(items, noise, want, old):
        fast.prepare(it["old"], it["ids"], nz)
        nz = nz[0] if mean else nz  # the call's own noise
        same.append(rel(full.infer(it["old"], it["ids"], noise=np.roll(nz, 1, 0))[1:], o))
        got = fast.call(it["new"], it["ids_new"])
        err.append(rel(got, w))
        eff.append(rel(o, w))
    res |= {"full_lane_rel_error": [round(x, 4) for x in same], "torch_rel_error": [round(x, 4) for x in err],
            "small_model_rel_effect": [round(x, 4) for x in eff]}
    print(f"check 1: the full lane against PyTorch, mean {np.mean(same):.4f}, max {max(same):.4f}\ncheck 2: call() against PyTorch, mean "
          f"{np.mean(err):.4f}, max {max(err):.4f}; the small model changes the actions by {np.mean(eff):.4f}", flush=True)
    t = len(items[0]["ids_new"])
    res["stages_ms"] = small.profile_stages(t)
    print("small lane's stages", res["stages_ms"], flush=True)
    runs = [("back_to_back", args.iters, 0.0, "call"), ("paced_15hz", args.pace_iters, 15.0, "call")]
    if strict:
        runs += [("checked", args.iters, 0.0, "checked"), ("checked_15hz", args.pace_iters, 15.0, "checked"),
                 ("to_strict_15hz", args.pace_iters, 15.0, "strict")]
        for it, nz in zip(items, noise):
            strict[0].infer(it["new"], it["ids_new"], noise=nz.reshape(-1, 15, 32)[0])  # captures its graphs
    for name, iters, hz, how in runs:
        ts, pre, whys, t_next = [], [], [], time.perf_counter()
        for i in range(iters + 20):
            it, nz = items[i % len(items)], noise[i % len(items)]
            a = time.perf_counter()
            fast.prepare(it["old"], it["ids"], nz)
            pre.append((time.perf_counter() - a) * 1e3)
            if hz:
                t_next = max(t_next + 1.0 / hz, time.perf_counter())
                while time.perf_counter() < t_next:
                    time.sleep(0.0005) if t_next - time.perf_counter() > 0.002 else None
            a = time.perf_counter()
            if how == "call":
                fast.call(it["new"], it["ids_new"])
            else:  # the limit decides nothing here: every frame stays fast, or every frame goes to the strict lane
                whys.append(fast.call_or_full(it["new"], it["ids_new"], nz.reshape(-1, 15, 32)[0], strict[0], max_age=1.0,
                                              max_change=1e9 if how == "checked" else -1.0)[1])
            ts.append((time.perf_counter() - a) * 1e3)
        q = lambda x, a: round(float(np.percentile(x[20:], a)), 4)  # noqa: E731
        res[name] = {"call_p50": q(ts, 50), "call_p90": q(ts, 90), "call_p99": q(ts, 99), "prepare_p50": q(pre, 50)}
        if set(whys) - {"" if how == "checked" else "change"}:
            raise RuntimeError(f"{name}: the fallback took other calls than meant, {sorted(set(whys))}")
        print(name, res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
