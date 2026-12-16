#!/usr/bin/env python
"""Phase 0: streaming-read ceiling and L2 size.

A Triton kernel reads a buffer once (grid-stride, wide vector loads, tiny output) for buffer sizes from 1 MB
to 2 GB. Two regimes:
  repeat   the same buffer read back-to-back: sizes that fit in L2 report L2 bandwidth; the knee is L2 size
  rotate   distinct buffers totalling >= 3x L2 per pass: the DRAM streaming ceiling every weight read sees
Also a copy kernel (read + write) and torch.sum as cross-checks.

  scripts/gpu_run.sh python bench/stream_l2.py --out results/phase0_stream.json
"""

from __future__ import annotations

import argparse
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import L2_BYTES, Results, graph_time_us, guarded  # noqa: E402


@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for it in range(ITERS):
        offs = (it * nprog + pid).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs, mask=offs < n, other=0.0, cache_modifier=".cg").to(tl.float32)
    tl.store(out_ptr + pid, tl.sum(acc))


@triton.jit
def _copy_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for it in range(ITERS):
        offs = (it * nprog + pid).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0.0), mask=m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase0_stream.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    res = Results(args.out)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.empty(sms * 8, device=dev)
    block = 4096

    def read_fn(buf, ctas):
        n = buf.numel()
        iters = triton.cdiv(n, ctas * block)
        return lambda: _read_kernel[(ctas,)](buf, out, n, BLOCK=block, ITERS=iters, num_warps=8)

    sizes_mb = [1, 4, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 256, 512, 1024, 2048]
    for mb in sizes_mb:
        nbytes = mb * 2**20
        for ctas in (sms, 2 * sms, 4 * sms):
            def rep(nb=nbytes, c=ctas):
                buf = torch.ones(nb // 2, device=dev, dtype=torch.bfloat16)
                f = read_fn(buf, c)
                us = graph_time_us(lambda i: f(), 8, iters=20)
                return round(nb / us / 1e3, 1)

            guarded(res, ("repeat_GBps", f"{mb}MB", f"{ctas}cta"), rep)

            def rot(nb=nbytes, c=ctas):
                copies = max(2, int(3 * L2_BYTES // nb) + 1)
                if copies * nb > 12 * 2**30:
                    copies = max(2, int(12 * 2**30 // nb))
                bufs = [torch.ones(nb // 2, device=dev, dtype=torch.bfloat16) for _ in range(copies)]
                fs = [read_fn(b, c) for b in bufs]
                us = graph_time_us(lambda i: fs[i](), copies, iters=10)
                del bufs
                return round(nb / us / 1e3, 1)

            guarded(res, ("rotate_GBps", f"{mb}MB", f"{ctas}cta"), rot)
        print(f"{mb:5d} MB repeat {res.data['repeat_GBps'].get(f'{mb}MB')} rotate {res.data['rotate_GBps'].get(f'{mb}MB')}",
              flush=True)

    def copy_bw():
        nb = 1024 * 2**20
        x = torch.ones(nb // 2, device=dev, dtype=torch.bfloat16)
        y = torch.empty_like(x)
        n = x.numel()
        iters = triton.cdiv(n, 2 * sms * block)
        us = graph_time_us(lambda i: _copy_kernel[(2 * sms,)](x, y, n, BLOCK=block, ITERS=iters, num_warps=8), 4)
        return round(2 * nb / us / 1e3, 1)

    guarded(res, ("copy_1GB_GBps",), copy_bw)

    def torch_sum():
        nb = 1024 * 2**20
        x = torch.ones(nb // 2, device=dev, dtype=torch.bfloat16)
        us = graph_time_us(lambda i: x.sum(), 4)
        return round(nb / us / 1e3, 1)

    guarded(res, ("torch_sum_1GB_GBps",), torch_sum)
    print("copy", res.data.get("copy_1GB_GBps"), "torch.sum", res.data.get("torch_sum_1GB_GBps"), flush=True)


if __name__ == "__main__":
    main()
