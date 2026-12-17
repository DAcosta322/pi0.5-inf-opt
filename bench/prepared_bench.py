#!/usr/bin/env python
"""The prepared track in the engine (pi05_vllm/prepared.py): checks against the normal lane and the PyTorch model, then the
latency of call(), 2026-12-16. Without --bridge the network has random weights (latency does not depend on them).

  check 1   a network whose outputs are zero: call() on any newest frame = the lane's own infer() on the earlier frame with
            the noise moved one step, bit for bit
  check 2   random (or the trained) outputs: call() against pi05_train/bridge.py on the same frames and noises
  latency   call() with a prepare() before every call (not timed, it runs between calls), back to back and at 15 Hz
With --lane, the lane is the full model on the original checkpoint (e.g. H2) and --bridge an export() file that holds the
trained expert: check 1 is then that building and using the prepared policy leaves that lane's actions bit-identical, and
the latency of call_or_full() is measured too, on normal frames and on frames sent to the full model.

  python bench/prepared_bench.py --lane weights=q1v,kernels=best,depth=skip:1,head=t1c_k2 --bridge checkpoints/b3/bridge.pt
  python bench/prepared_bench.py [--model checkpoints/b1 --bridge checkpoints/b1/bridge.pt] --out results/prepared_bench.json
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
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--bridge", default="")
    p.add_argument("--vit-layers", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--no-state-token", action="store_true")
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--predict", action="store_true")
    p.add_argument("--kv-from", type=int, default=0)
    p.add_argument("--vit-bf16", action="store_true", help="the SigLIP copy in bf16 instead of FP8")
    p.add_argument("--weights", default="bf16", help="the lane's weights, e.g. q1v (with kernels=best)")
    p.add_argument("--lane", default="", help="the full model's configuration (LossyConfig), beside the prepared policy")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--pace-iters", type=int, default=200)
    p.add_argument("--out", default=str(ROOT / "results/prepared_bench.json"))
    args = p.parse_args()
    from pi05_train.bridge import Bridge, BridgeConfig
    from pi05_train.model import Pi05Torch
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath
    from pi05_vllm.prepared import PreparedLane

    res = {"model": args.model, "bridge": args.bridge or "random", "weights": args.weights}
    if args.bridge:
        args.predict = bool(torch.load(args.bridge, map_location="cpu", weights_only=False)["cfg"].get("predict"))
    items = eval_pairs(ROOT / "data/droid101_dev.npz", args.model, args.frames, predict=args.predict)
    noise = [np.random.default_rng(i).standard_normal((15, 32), dtype=np.float32) for i in range(len(items))]
    # the PyTorch model's actions first, then its memory goes to the engine
    m = Pi05Torch(args.model)
    if args.bridge:
        st = torch.load(args.bridge, map_location="cpu", weights_only=False)
        if args.lane:
            m.w.update({k: v.to(m.device, m.w[k].dtype) for k, v in st["expert"].items()})
        br = Bridge(m, BridgeConfig(**{**st["cfg"], "stale_layers": tuple(st["cfg"]["stale_layers"])}))
        br.load_state_dict(st)
    else:
        br = Bridge(m, BridgeConfig(vit_layers=args.vit_layers, depth=args.depth, passes=args.passes,
                                    state_token=not args.no_state_token, predict=args.predict, kv_from=args.kv_from))
        with torch.no_grad():
            g = torch.Generator(device="cuda").manual_seed(0)
            br.net.kv_unit.fill_(0.3)
            for q, s in ((br.net.out_kv, 0.02), (br.net.out_cond, 0.01)):
                q.weight.normal_(0, s, generator=g)
                q.bias.normal_(0, s, generator=g)
    state = {**br.state_dict(), **({"expert": st["expert"]} if args.lane else {})}
    want, base = [], []
    with torch.no_grad():
        for it, nz in zip(items, noise):
            b = to_device(collate([it]), "cuda")
            e = torch.from_numpy(nz).cuda()[None, None]
            prep = br.prepare(b["old"], b["ids"])
            kv, cond = br.correct(prep, b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"])
            want.append(br.act(kv, prep, e, cond)[0, 0].float().cpu().numpy())
            base.append(br.act(prep["kv"], prep, e, None)[0, 0].float().cpu().numpy())
    del m, br, prep, kv, cond
    torch.cuda.empty_cache()

    llm = make_llm(args.model)
    lane = Pi05FastPath.from_llm(llm, lossy=args.lane or f"schedule=euler{state['cfg']['passes']},depth=skip:1" + (
        "" if args.weights == "bf16" else f",weights={args.weights},kernels=best"))
    full = lambda it, nz: lane.infer(it["new"], it["ids_new"], noise=nz)  # noqa: E731
    if args.lane:
        res["lane"], alone = args.lane, [full(it, nz) for it, nz in zip(items, noise)]
    zero = {**state, "net": {k: torch.zeros_like(v) if k.startswith(("out_kv", "out_cond")) else v
                             for k, v in state["net"].items()}}
    fast, same = PreparedLane(lane, zero, fp8=not args.vit_bf16), []
    if args.lane:
        for it, nz, a in zip(items, noise, alone):
            fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"] if args.predict else None)
            fast.call(it["new"], it["s_new"], nz)
            same.append(np.array_equal(full(it, nz), a))
        res["full_lane_bit_identical"] = f"{sum(same)}/{len(same)}"
        print("check 1 (the full lane is unchanged):", res["full_lane_bit_identical"], flush=True)
    for it, nz in zip(items, noise) if not args.lane else ():
        fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"] if args.predict else None)
        got = fast.call(it["new"], it["s_new"], nz)
        same.append(np.array_equal(got, lane.infer(it["old"], it["ids"], noise=np.roll(nz, 1, axis=0))[1:]))
    if not args.lane:
        res["zero_network_bit_identical"] = f"{sum(same)}/{len(same)}"
        print("check 1:", res["zero_network_bit_identical"], flush=True)
    fast = PreparedLane(lane, state, fp8=not args.vit_bf16)
    err, eff = [], []
    for it, nz, w, b in zip(items, noise, want, base):
        fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"] if args.predict else None)
        got = fast.call(it["new"], it["s_new"], nz)
        err.append(float(np.linalg.norm(got[:, :8] - w[:, :8]) / np.linalg.norm(w[:, :8])))
        eff.append(float(np.linalg.norm(b[:, :8] - w[:, :8]) / np.linalg.norm(w[:, :8])))
    res["torch_rel_error"], res["network_rel_effect"] = [round(x, 4) for x in err], [round(x, 4) for x in eff]
    print(f"check 2: relative error against PyTorch mean {np.mean(err):.4f}, max {max(err):.4f}; "
          f"the network changes the actions by {np.mean(eff):.4f}", flush=True)
    res["stages_ms"] = fast.profile_stages()
    print("stages", res["stages_ms"], flush=True)
    runs = [("back_to_back", args.iters, 0.0, None), ("paced_15hz", args.pace_iters, 15.0, None)]
    if args.lane:  # call_or_full(): nothing sent to the full model, then everything
        runs += [("checked", args.iters, 0.0, float("inf")), ("checked_15hz", args.pace_iters, 15.0, float("inf")),
                 ("sent_to_full", args.iters, 0.0, -1.0), ("sent_to_full_15hz", args.pace_iters, 15.0, -1.0)]
    for name, iters, hz, limit in runs:
        ts, pre, t_next = [], [], time.perf_counter()
        for i in range(iters + 20):
            it, nz = items[i % len(items)], noise[i % len(items)]
            t = time.perf_counter()
            fast.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"] if args.predict else None)
            torch.cuda.synchronize()
            pre.append((time.perf_counter() - t) * 1e3)
            if hz:
                t_next = max(t_next + 1.0 / hz, time.perf_counter())
                while time.perf_counter() < t_next:
                    time.sleep(0.0005) if t_next - time.perf_counter() > 0.002 else None
            t = time.perf_counter()
            if limit is None:
                fast.call(it["new"], it["s_new"], nz)
            else:
                why = fast.call_or_full(it["new"], it["s_new"], nz, lambda: full(it, nz), limit, max_age=1.0)[1]
                assert why == ("change" if limit < 0 else "")
            ts.append((time.perf_counter() - t) * 1e3)
        q = lambda x, a: round(float(np.percentile(x[20:], a)), 4)  # noqa: E731
        res[name] = {"call_p50": q(ts, 50), "call_p90": q(ts, 90), "call_p99": q(ts, 99), "prepare_p50": q(pre, 50)}
        print(name, res[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
