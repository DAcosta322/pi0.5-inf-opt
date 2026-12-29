#!/usr/bin/env python
"""Tiles of ops/vit_kernels' GEMM for the prepared track's network (pi05_vllm/prepared.py) at 128 rows, 2026-12-16. Per shape
every vit_configs(m=128) candidate in a CUDA graph of 16 calls with a distinct weight each, best of --reps; checked against
the default tile (relative L2 < 1e-2). Also the attention of one 128-token sequence: ops/vit_kernels' against FlashAttention 2.
  python bench/bridge_tune.py --out results/tuned_bridge.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHAPES = {"qkv": (3072, 1024), "o": (1024, 1024), "up": (4096, 1024), "down": (1024, 4096), "in_new": (1024, 4608),
          "out_kv": (36864, 1024)}


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--out", default=str(ROOT / "results/tuned_bridge.json"))
    args = p.parse_args()
    from pi05_vllm.ops import vit_kernels as vk

    def timed(body) -> float:
        for _ in range(2):
            body()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        best = 1e9
        for _ in range(args.reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            best = min(best, a.elapsed_time(b) / 50 / args.calls * 1e3)
        return best

    out = {"gemm": {}, "us": {}}
    for name, (n, k) in SHAPES.items():
        ws = torch.randn(args.calls, n, k, device="cuda", dtype=torch.bfloat16) * 0.03
        x, y = torch.randn(128, k, device="cuda", dtype=torch.bfloat16), torch.empty(128, n, device="cuda", dtype=torch.bfloat16)
        want = vk.vit_gemm(x, ws[0], cfg=vk.VitGemmConfig(64, 64, 64, 8, 4, 3)).float()
        res = {}
        for cfg in vk.vit_configs(n, k, False, m=128):
            try:
                got = vk.vit_gemm(x, ws[0], cfg=cfg).float()
                if (got - want).norm() / want.norm() > 1e-2:
                    continue
                res[cfg] = timed(lambda: [vk.vit_gemm(x, w, out=y, cfg=cfg, gelu=name == "up") for w in ws])
            except Exception as e:  # noqa: BLE001  a tile that does not compile is not a candidate
                print(name, tuple(cfg), "failed:", str(e)[:100], flush=True)
        best = min(res, key=res.get)
        default = timed(lambda: [vk.vit_gemm(x, w, out=y, cfg=vk.VitGemmConfig(64, 64, 64, 8, 4, 3), gelu=name == "up") for w in ws])
        out["gemm"][f"{n},{k},0"] = list(best)
        out["us"][name] = {"default": round(default, 2), "best": round(res[best], 2), "candidates": len(res)}
        print(name, (n, k), tuple(best), out["us"][name], flush=True)
        ws = None
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
