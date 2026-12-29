#!/usr/bin/env python
"""4-bit weights with 8-bit activations (ops/w4a8.py) against the FP8 kernels of the prefix, at the prefix's row counts:
a tile sweep per shape, timed inside a CUDA graph over weight copies that stream at least 3x L2 (bench/_phase0_common.py).
Activations are already quantised in every arm, as the lane's producer kernels hand them over (ops/act_quant.py).
Every lin4 configuration is checked against the FP8 GEMM on the decoded codes, and for repeatability.
  python bench/w4a8_bench.py --out results/w4a8_bench.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench._phase0_common import graph_time_us, n_copies, rel_err  # noqa: E402

SHAPES = {"gate_up": (32768, 2048), "down": (2048, 16384), "qkv": (2560, 2048), "o": (2048, 2048)}


def configs(n: int, k: int, rows: int):
    from pi05_vllm.ops.w4a8 import W4Config

    for bm in (64, 128, 256):
        if bm >= 2 * rows:
            continue
        for bn in (32, 64, 128, 256):
            for bk in (64, 128):
                for split in (1, 2, 4, 8):
                    if k % (bk * split) or k // split < 1024:
                        continue
                    ctas = -(-rows // bm) * -(-n // bn) * split
                    if ctas < 48 or (ctas > 1600 and bn < 128):
                        continue
                    for nw in (4, 8):
                        if bm * bn < 4096 and nw == 8 or bm * bn >= 32768 and nw == 4:
                            continue
                        yield W4Config(bm, bn, bk, split, nw, 3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results/w4a8_bench.json"))
    p.add_argument("--rows", default="192,256")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--weights", default="lin4", choices=("lin4", "fp8"), help="fp8: plain E4M3 weights on the same kernel")
    p.add_argument("--shapes", default="gate_up,down,qkv,o")
    args = p.parse_args()
    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.ops.vit_kernels import vit_gemm
    from pi05_vllm.ops.w4a8 import fp8_gemm, lin4_codes, lin4_gemm, lin4_pack, lin4_quantize

    dev = torch.device("cuda")
    torch.manual_seed(0)
    res: dict = {}
    for name in args.shapes.split(","):
        n, k = SHAPES[name]
        w = torch.randn(n, k, device=dev) * 0.01
        nib, base, ws = lin4_quantize(w)
        codes, words = lin4_codes(nib, base), lin4_pack(nib)
        del nib, w
        fp8_n, w4_n = n_copies(n * k), n_copies(n * k * 9 // 16)
        for m in (int(r) for r in args.rows.split(",")):
            x = torch.randn(m, k, device=dev)
            xs = (x.abs().amax(1) / 448.0).float()
            xq = (x / xs[:, None]).to(torch.float8_e4m3fn)
            r = res.setdefault(name, {}).setdefault(f"M{m}", {})
            ops = [ql.BestFp8Op(codes.view(torch.uint8).clone(), ws.clone(), dev) for _ in range(fp8_n)]
            ref = vit_gemm(xq, codes, a_scale=xs, w_scale=ws)
            for arm, fn in (("fp8_best", lambda i: ops[i].gemm_q(xq, xs[:, None])),
                            ("fp8_cutlass", lambda i: ql.VllmFp8Op.gemm_q(ops[i], xq, xs[:, None])),
                            ("fp8_cublas", lambda i: ql.CublasFp8Op.gemm_q(ops[i], xq, xs[:, None])),
                            ("fp8_triton", lambda i: vit_gemm(xq, ops[i].w_t.t(), a_scale=xs, w_scale=ops[i].ws.view(-1)))):
                try:
                    r[arm] = {"us": round(graph_time_us(fn, fp8_n, iters=args.iters), 2), "rel": round(rel_err(fn(0), ref), 5)}
                except Exception as e:  # noqa: BLE001
                    r[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                print(name, m, arm, r[arm], flush=True)
            ops = []
            torch.cuda.empty_cache()
            fp8 = args.weights == "fp8"
            count = fp8_n if fp8 else w4_n
            copies = [(codes.clone(), ws.clone()) if fp8 else (words.clone(), base.clone(), ws.clone())
                      for _ in range(count)]
            sweep = []
            for c in configs(n, k, m):
                fn = lambda i, c=c: (fp8_gemm if fp8 else lin4_gemm)(xq, xs, *copies[i], cfg=c)  # noqa: E731
                try:
                    out = fn(0).clone()
                    rec = {"cfg": list(c), "us": round(graph_time_us(fn, count, iters=args.iters), 2),
                           "rel": round(rel_err(out, ref), 5), "repeatable": bool(torch.equal(out, fn(0)))}
                except Exception as e:  # noqa: BLE001
                    rec = {"cfg": list(c), "error": f"{type(e).__name__}: {str(e)[:200]}"}
                sweep.append(rec)
            ok = sorted((s for s in sweep if "us" in s), key=lambda s: s["us"])
            r[args.weights] = {"top": ok[:6], "measured": len(ok), "failed": [s for s in sweep if "error" in s][:3],
                         "rel_max": max((s["rel"] for s in ok), default=None),
                         "all_repeatable": all(s["repeatable"] for s in ok)}
            print(name, m, args.weights, json.dumps(r[args.weights])[:900], flush=True)
            copies = []
            torch.cuda.empty_cache()
            pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
