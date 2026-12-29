#!/usr/bin/env python
"""Latency of the prepared track's network on the GPU, untuned (2026-12-16): BridgeNet (pi05_train/bridge.py) with random
weights, batch 1, bf16, as one CUDA graph of PyTorch kernels: the newest frame's features in, every layer's corrected K/V and
the expert's extra vector out. Features and tokens of the earlier frame are inputs (computed between calls).
SigLIP's first N layers are timed in the real lane: vitdrop=N:27 (the vision stage; it includes the projector, which the
bridge does not need), the expert as that rung's denoise stage.
  python bench/bridge_bench.py --out results/bridge_bench.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nets", default="1024x4,1024x2,1024x6,768x4,512x4", help="width x depth")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--out", default=str(ROOT / "results/bridge_bench.json"))
    args = p.parse_args()
    from pi05_train.bridge import BridgeConfig, BridgeNet
    from pi05_train.model import rope

    res = {}
    for spec in args.nets.split(","):
        w, d = map(int, spec.split("x"))
        cfg = BridgeConfig(width=w, depth=d, heads=w // 64)
        net = BridgeNet(cfg).to("cuda", torch.bfloat16)
        r = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)  # noqa: E731
        f_new, f_old, stale = r(1, 512, 1152), r(1, 512, 1152), net.stale_tokens(r(1, 128, 3 * 2048))
        s_new, s_old, pos = r(1, 8), r(1, 8), torch.arange(512.0, device="cuda")[None]
        k, v = r(18, 1, 560, 256), r(18, 1, 560, 256)
        k_out, v_out = k.clone(), v.clone()

        def step():
            dk, dv, cond = net(f_new, f_old, stale, s_new, s_old)
            k_out[:, :, :512] = k[:, :, :512] + rope(dk.flatten(0, 1), pos.expand(18, -1)).view_as(dk).to(k.dtype)
            v_out[:, :, :512] = v[:, :, :512] + dv.to(v.dtype)
            return cond

        for _ in range(3):
            step()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        ts = []
        for _ in range(args.iters):
            torch.cuda.synchronize()
            t = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        ts.sort()
        res[spec] = {"p50_ms": round(ts[len(ts) // 2], 4), "p99_ms": round(ts[int(len(ts) * 0.99)], 4),
                     "params_m": round(sum(x.numel() for x in net.parameters()) / 1e6, 1)}
        print(spec, res[spec], flush=True)
        net = None
        del g
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
