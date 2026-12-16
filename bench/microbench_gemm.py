#!/usr/bin/env python
"""Skinny-GEMM microbenchmark for the action expert (M = 15 action tokens, weight-bandwidth bound).

Each candidate streams distinct weight copies totalling >= 3x the 128 MB L2 (in the model, the 18 layers x 4
linears = 623 MB per step, so no weight is L2-resident), captured in a CUDA graph to exclude launch overhead.
Reports us/call and achieved weight GB/s. Triton configs: coarse sweep, then num_warps/num_stages refinement.

  scripts/gpu_run.sh python bench/microbench_gemm.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHAPES = {  # name: (N, K) of the weight [N, K]
    "qkv": (2560, 1024),
    "o": (1024, 2048),
    "gate_up": (8192, 1024),
    "down": (1024, 4096),
}


def graph_time_us(fn, weights, iters: int = 30) -> float:
    """Mean us per call of fn(w) over all weights, from a CUDA graph of one pass over the weights."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            for w in weights:
                fn(w)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for w in weights:
            fn(w)
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * len(weights))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=15)
    p.add_argument("--stream-mb", type=float, default=400.0, help="distinct weight bytes per shape (> L2)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    from pi05_vllm.ops.skinny_gemm import skinny_gemm, skinny_gemm_configs

    dev = torch.device("cuda")
    torch.manual_seed(0)
    results = {}
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)  # noqa: F841 (keeps allocator honest)
    for name, (n, k) in SHAPES.items():
        copies = max(18, int(args.stream_mb / (n * k * 2 / 1e6)) + 1)
        ws = [torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
        x = torch.randn(args.m, k, device=dev, dtype=torch.bfloat16)
        x16 = torch.zeros(16, k, device=dev, dtype=torch.bfloat16)
        x16[: args.m] = x
        gb = n * k * 2 / 1e9
        row = {}
        row["cublas"] = graph_time_us(lambda w: F.linear(x, w), ws)
        row["cublas_m16"] = graph_time_us(lambda w: F.linear(x16, w), ws)
        ref = F.linear(x, ws[0]).float()
        timed: list[tuple[float, object]] = []

        def try_cfg(cfg):
            try:
                out = skinny_gemm(x, ws[0], cfg).float()
            except Exception:  # out of resources etc.
                return None
            err = (out - ref).abs().max().item() / ref.abs().max().item()
            if err > 1e-2:
                print("WRONG", name, cfg, err, flush=True)
                return None
            t = graph_time_us(lambda w, c=cfg: skinny_gemm(x, w, c), ws, iters=10)
            timed.append((t, cfg))
            return t

        for cfg in skinny_gemm_configs(n, k, coarse=True):
            try_cfg(cfg)
        timed.sort(key=lambda r: r[0])
        for _, top in list(timed[:6]):
            for cfg in skinny_gemm_configs(n, k, around=top):
                try_cfg(cfg)
        timed.sort(key=lambda r: r[0])
        best = (timed[0][1], graph_time_us(lambda w, c=timed[0][1]: skinny_gemm(x, w, c), ws)) if timed else None
        row["triton_top3"] = [f"{t:.2f}us {c}" for t, c in timed[:3]]
        if best is not None:
            row["triton_best"] = best[1]
            row["triton_best_cfg"] = str(best[0])
        results[name] = {
            "N": n,
            "K": k,
            "weight_MB": gb * 1e3,
            "copies": copies,
            **{kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in row.items()},
            **{
                f"{kk}_GBps": round(gb / (v * 1e-6), 0)
                for kk, v in row.items()
                if isinstance(v, float)
            },
        }
        print(name, json.dumps(results[name]), flush=True)
    per_layer = {
        impl: sum(results[s][impl] for s in SHAPES if isinstance(results[s].get(impl), float))
        for impl in ("cublas", "cublas_m16", "triton_best")
    }
    floor = sum(results[s]["weight_MB"] for s in SHAPES) / 1.792e3 * 1e3  # us at 1792 GB/s spec bandwidth
    print("per-layer us:", {k: round(v, 2) for k, v in per_layer.items()}, "spec-bandwidth floor:", round(floor, 2))
    print("per-inference ms (180 layer-steps):", {k: round(v * 180 / 1e3, 2) for k, v in per_layer.items()})
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({"shapes": results, "per_layer_us": per_layer}, indent=1))


if __name__ == "__main__":
    main()
