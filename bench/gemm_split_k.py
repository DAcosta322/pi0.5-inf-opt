#!/usr/bin/env python
"""Wide-K GEMMs (prefix `down`, SigLIP `fc2`) with split-K, and the expert's GEMMs at many rows.

Phase 0 (results/phase0_gemm.json) found two gaps this closes:
  * 128-row/column MMA tiles leave `down` [2048 x 16384] and `fc2` [1152 x 4304] with 16-64 output tiles on 188 SMs, so
    the GPU is mostly idle. QuACK can split K over several CTAs per output tile (SERIAL: partial sums are added in a
    fixed order, so replays are bitwise repeatable; PARALLEL: arrival order, not repeatable, here for comparison only).
  * the expert's GEMMs were only timed at 16 and 64 rows. A parallel-in-time flow sampler (bench/sampler_study.py)
    evaluates up to 10 timesteps of 15 rows in one pass.

  scripts/gpu_submit.sh python bench/gemm_split_k.py --out results/gemm_split_k.json

Timing as in bench/calib_gemm.py: inside a CUDA graph, over weight copies that stream at least 3x L2 per pass.
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import Results, graph_time_us, guarded, n_copies, rel_err  # noqa: E402
from bench.calib_gemm import EXPERT, PROVIDERS, _w  # noqa: E402

# group -> {shape: (N, K)}, rows. fc2's K is padded to a multiple of 32 (NVFP4: 16 packed bytes), as QuackNvfp4Op does.
WIDE = {"prefix_down": ((2048, 16384), (192, 256, 384, 576)), "siglip_fc2": ((1152, 4320), (320, 512)),
        "prefix_o": ((2048, 2048), (256, 576)), "prefix_qkv": ((2560, 2048), (256, 576)),
        "siglip_o": ((1152, 1152), (512,)), "siglip_qkv": ((3456, 1152), (512,))}
EXPERT_ROWS = (16, 48, 80, 160)
FORMATS = {"quack_bf16": None, "quack_mxfp8": "mxfp8_e4m3", "quack_nvfp4": "nvfp4"}
CUBLAS = ("torch_bf16", "torch_fp8", "torch_fp8_rowwise", "vllm_fp8")


def quack_split(x, ws, fmt, split, mode):
    from quack.gemm_config import SplitKMode
    from quack.gemm_interface import gemm

    kw = dict(tuned=False, split_k=split, split_k_mode=getattr(SplitKMode, mode))
    if fmt is None:
        a, bs = x, [w.t() for w in ws]
    else:
        from quack.blockscaled.operand import BlockScaledOperand as BSO

        a, bs = BSO.quantize(x, fmt), [BSO.quantize(w, fmt).mT for w in ws]
    return lambda i: gemm(a, bs[i], **kw)


def measure(res, keys, build, m, n, k, dev, iters):
    def run():
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        copies = n_copies(int(n * k * 2 * 0.6))
        ws = _w(n, k, copies, dev)
        fn = build(x, ws)
        first = fn(0).clone()
        out = {"rel_err": round(rel_err(first, F.linear(x, ws[0])), 5), "repeatable": bool(torch.equal(first, fn(0)))}
        us = graph_time_us(fn, len(ws), iters=iters)
        out.update({"us": round(us, 2), "TFLOPS": round(2 * m * n * k / us / 1e6, 1), "copies": copies})
        del ws
        torch.cuda.empty_cache()
        return out

    r = guarded(res, keys, run)
    if r and "us" in r:
        print(f"{'/'.join(keys):60s} {r['us']:8.2f} us {r['TFLOPS']:7.1f} TF  err {r['rel_err']}  "
              f"repeatable {r['repeatable']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/gemm_split_k.json")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--skip-expert", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    res = Results(args.out)
    for name, ((n, k), rows) in WIDE.items():
        for m in rows:
            for p in CUBLAS:
                measure(res, (name, f"M{m}", p), lambda x, ws, p=p: PROVIDERS[p](x, ws)[0], m, n, k, dev, args.iters)
            for p, fmt in FORMATS.items():
                for split in (1, 2, 4, 8, 16):
                    if split > 1 and 2 * split > -(-k // 128):  # at least two 128-wide K tiles per split
                        continue
                    for mode in ("SERIAL",) if split == 1 else ("SERIAL", "PARALLEL"):
                        measure(res, (name, f"M{m}", f"{p}/k{split}{'' if split == 1 else '/' + mode.lower()}"),
                                lambda x, ws, f=fmt, s=split, o=mode: quack_split(x, ws, f, s, o), m, n, k, dev, args.iters)
    if not args.skip_expert:
        for name, (n, k) in EXPERT.items():
            for m in EXPERT_ROWS:
                for p in CUBLAS:
                    measure(res, (f"expert_{name}", f"M{m}", p), lambda x, ws, p=p: PROVIDERS[p](x, ws)[0], m, n, k, dev,
                            args.iters)
    best = {}
    for name in [*WIDE, *(f"expert_{s}" for s in EXPERT)]:
        for m, provs in res.data.get(name, {}).items():
            for cls, pred in {"bf16": lambda p: "bf16" in p, "8bit": lambda p: "fp8" in p, "4bit": lambda p: "fp4" in p}.items():
                ok = {p: r["us"] for p, r in provs.items()
                      if isinstance(r, dict) and "us" in r and r["repeatable"] and pred(p)}
                if ok:
                    p = min(ok, key=ok.get)
                    best.setdefault(name, {}).setdefault(m, {})[cls] = [p, ok[p]]
    res.put(("best_repeatable",), best)
    for name, ms in best.items():
        for m, c in ms.items():
            print(f"best {name:14s} {m:5s} " + "   ".join(f"{k}: {v[1]:.1f} us ({v[0]})" for k, v in c.items()), flush=True)


if __name__ == "__main__":
    main()
