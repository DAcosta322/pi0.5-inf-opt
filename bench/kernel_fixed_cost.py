#!/usr/bin/env python
"""Phase 0: fixed cost per kernel inside a replayed CUDA graph, per kernel provider, and graph launch cost.

A chain of N dependent kernels (each reads the previous kernel's output) is captured in one graph; the
per-kernel cost is the slope of graph time over N. Variants:
  triton            tiny Triton kernel, 1 CTA
  triton_pdl        same with programmatic dependent launch (griddepcontrol wait / launch_dependents)
  triton_188cta     one CTA per SM (real kernels launch ~100-200 CTAs)
  triton_188cta_pdl
  torch_add         torch elementwise op on a 4 KB tensor
  cublas_tiny       16x64x64 bf16 GEMM
  quack_tiny        QuACK bf16 GEMM 128x128x128
  vllm_rmsnorm      vLLM rms_norm custom op on [16, 1024]
Also: host-side cost of graph.replay() against node count (the call that remains on the critical path).

  scripts/gpu_run.sh python bench/kernel_fixed_cost.py --out results/phase0_kernel_cost.json
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import Results, guarded  # noqa: E402


@triton.jit
def _chain_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, PDL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, v + 1.0, mask=mask)


def _graph_us(build_chain, n_kernels: int, iters: int = 50) -> float:
    """GPU us for one replay of a graph holding n_kernels kernels."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        build_chain(n_kernels)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        build_chain(n_kernels)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def slope(build_chain, ns=(8, 64, 256, 1024)) -> dict:
    times = {n: _graph_us(build_chain, n) for n in ns}
    xs, ys = list(times), list(times.values())
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return {"us_per_kernel": round(sl, 3), "graph_us": {str(n): round(t, 1) for n, t in times.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase0_kernel_cost.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    res = Results(args.out)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    def triton_chain(ctas, pdl):
        n_el = ctas * 256
        bufs = [torch.zeros(n_el, device=dev), torch.zeros(n_el, device=dev)]

        def build(n):
            for i in range(n):
                _chain_kernel[(ctas,)](bufs[i % 2], bufs[(i + 1) % 2], n_el, BLOCK=256, PDL=pdl, launch_pdl=pdl)

        return build

    for name, ctas, pdl in (("triton", 1, False), ("triton_pdl", 1, True),
                            (f"triton_{sms}cta", sms, False), (f"triton_{sms}cta_pdl", sms, True)):
        guarded(res, ("per_kernel", name), lambda c=ctas, p=pdl: slope(triton_chain(c, p)))
        print(name, res.data["per_kernel"].get(name), flush=True)

    x = torch.zeros(1024, device=dev)
    guarded(res, ("per_kernel", "torch_add"), lambda: slope(lambda n: [x.add_(1.0) for _ in range(n)]))

    a16 = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
    w64 = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)

    def cublas_chain(n):
        h = a16
        for _ in range(n):
            h = torch.nn.functional.linear(h, w64)

    guarded(res, ("per_kernel", "cublas_tiny"), lambda: slope(cublas_chain))

    def quack_chain_builder():
        from quack.gemm_interface import gemm

        a = torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.05
        w = torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.05

        def build(n):
            h = a
            for _ in range(n):
                h = gemm(h, w, tuned=False)

        return build

    guarded(res, ("per_kernel", "quack_tiny"), lambda: slope(quack_chain_builder(), ns=(8, 64, 256)))

    def rms_builder():
        from vllm import _custom_ops as ops

        xin = torch.randn(16, 1024, device=dev, dtype=torch.bfloat16)
        out = torch.empty_like(xin)
        wt = torch.ones(1024, device=dev, dtype=torch.bfloat16)

        def build(n):
            src, dst = xin, out
            for _ in range(n):
                ops.rms_norm(dst, src, wt, 1e-6)
                src, dst = dst, src

        return build

    guarded(res, ("per_kernel", "vllm_rmsnorm"), lambda: slope(rms_builder()))
    for k, v in res.data["per_kernel"].items():
        print(f"{k:22s} {v}", flush=True)

    # Host cost of replay() vs node count (CPU time of the call itself, GPU work queued asynchronously).
    def host_replay(nodes):
        build = triton_chain(1, False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            build(nodes)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            build(nodes)
        g.replay()
        torch.cuda.synchronize()
        host = []
        for _ in range(50):
            t0 = time.perf_counter()
            g.replay()
            host.append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
        host.sort()
        return {"host_us_p50": round(host[len(host) // 2], 1), "host_us_p90": round(host[int(len(host) * 0.9)], 1)}

    for nodes in (10, 100, 500, 1000, 2000):
        guarded(res, ("graph_replay_host", str(nodes)), lambda nn=nodes: host_replay(nn))
    print("replay host cost:", res.data.get("graph_replay_host"), flush=True)


if __name__ == "__main__":
    main()
