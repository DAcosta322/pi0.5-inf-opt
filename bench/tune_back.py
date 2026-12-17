#!/usr/bin/env python
"""Tiles of the FP8 products in the derivative's backward pass (pi05_vllm/derivative_lane.py), 2026-12-17: vk.vit_gemm's tuned ones are for a
forward pass of 512 rows; these have R directions times the rows. Sweeps real-size random operands and writes the winners.

  python bench/tune_back.py --ranks 8 --prefix 183 --out results/tuned_back.json      {"N,K": [block_m, block_n, block_k, group_m, warps, stages]}
Every tile's result is compared with the default tile's (the order of the sum along K depends on block_k, so equal only to rounding).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--prefix", type=int, default=183, help="rows of the small model's prefix")
    p.add_argument("--out", default=str(ROOT / "results/tuned_back.json"))
    args = p.parse_args()
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.prepared import _fp8

    g, s = args.ranks * args.prefix, args.ranks * 512
    shapes = {"gemma down": (g, 16384, 2048), "gemma gate, up": (g, 2048, 16384), "gemma qkv": (g, 2048, 2560), "gemma o": (g, 2048, 2048),
              "siglip down": (s, 4304, 1152), "siglip up": (s, 1152, 4304), "siglip qkv": (s, 1152, 3456), "siglip o": (s, 1152, 1152)}
    best, table = {}, {}

    def timed(fn, n: int) -> float:
        fn()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / n * 1e6

    for name, (m, n, k) in shapes.items():
        torch.manual_seed(0)
        a, w = torch.randn(m, k, device="cuda", dtype=torch.bfloat16), torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
        (q, qs), (wq, ws) = vk.token_quant(a), _fp8((w, None))[:2]
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        run = lambda cfg: vk.vit_gemm(q, wq, a_scale=qs, w_scale=ws, out=out, cfg=cfg)  # noqa: E731
        default = vk.vit_config(n, k, True)
        base = timed(lambda: run(default), 100)
        want, bf16 = run(default).clone(), timed(lambda: a @ w.t(), 60)
        seen = []
        for bm, bn, bk, nw, ns in itertools.product((64, 128, 256), (64, 128, 256), (64, 128), (4, 8), (2, 3, 4, 5)):
            if (bm + bn) * bk * ns > 120 * 1024 or bm * bn // (nw * 32) > 256:
                continue
            cfg = vk.VitGemmConfig(bm, bn, bk, 8, nw, ns)
            try:
                t = timed(lambda: run(cfg), 30)  # noqa: B023
            except Exception as e:  # noqa: BLE001 - a tile that does not compile is not a candidate
                print(f"{name} {tuple(cfg)}: {type(e).__name__}", flush=True)
                continue
            seen.append((t, cfg))
        t, cfg = min((timed(lambda: run(c), 200), c) for _, c in sorted(seen)[:4])  # noqa: B023
        err = float((run(cfg).float() - want.float()).norm() / want.float().norm())
        best[f"{n},{k}"] = list(cfg)
        table[name] = {"shape": [m, n, k], "default": list(default), "default_us": round(base, 1), "best": list(cfg), "best_us": round(t, 1),
                       "best_tflops": round(2 * m * n * k / t / 1e6), "bf16_us": round(bf16, 1), "quant_us": round(timed(lambda: vk.token_quant(a), 100), 1),
                       "relative difference": err}
        print(name, table[name], flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"tiles": best, "measured": table}, indent=1))


if __name__ == "__main__":
    main()
