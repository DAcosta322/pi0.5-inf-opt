#!/usr/bin/env python
"""Stage 0 of the strict 5 ms plan (2026-12-17): kernel measurements at the prefix's real row counts (512 image tokens
plus a 48- or 64-row text bucket: 560 or 576 rows; vLLM's FP8 CUTLASS config above 256 rows uses 128-row tiles, so
both pad to 640). Timed inside CUDA graphs (bench/_phase0_common.graph_time_us); GEMM weights stream from DRAM
(enough copies to exceed L2 three times), as in the lane, where each layer has its own weights.

  gemm   FP8 gate_up (2048 -> 32768) and down (16384 -> 2048), per row count: vLLM cutlass_scaled_mm (the lane's
         gate_up), torch._scaled_mm (the lane's down), the Triton SigLIP GEMM, a small sweep of the Triton
         ops/w4a8.fp8_gemm (64- and 128-row tiles, split-K), cutlass split into 512 rows + the rest, and bf16 cuBLAS
         for scale. Run once more with VLLM_BATCH_INVARIANT=1 (vLLM then uses its 64-row SM120 config): --arms cutlass.
  attn   the prefix attention (8 query heads, 1 K/V head, head dim 256, bidirectional) at 560 / 576 rows: the lane's
         FlashAttention-2 (varlen, key length on the device), FA4's SM120 CuTe kernel (64x64 tiles; also with
         seqused_k), FlashInfer's single prefill, torch SDPA; error against an fp32 reference.

  python bench/a12_probe.py gemm --out results/a12_gemm.json
  VLLM_BATCH_INVARIANT=1 python bench/a12_probe.py gemm --arms cutlass --out results/a12_gemm_bi.json
  python bench/a12_probe.py attn --out results/a12_attn.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import traceback

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench._phase0_common import graph_time_us, n_copies, rel_err  # noqa: E402

SHAPES = {"gate_up": (32768, 2048), "down": (2048, 16384),
          # SigLIP at 512 rows (a12b): fc2's K = 4304 = 16 x 269 allows no split of 128-wide K blocks; vfc2p pads it
          # to 4352 = 34 x 128 with zero columns (fc1 would write them), so split-K can be timed.
          "vqkv": (3456, 1152), "vo": (1152, 1152), "vfc1": (4304, 1152), "vfc2": (1152, 4304), "vfc2p": (1152, 4352)}
DEV = torch.device("cuda")


def _guard(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:240]}"}


def triton_configs(k: int, rows: int):
    from pi05_vllm.ops.w4a8 import W4Config

    for bm in (64, 128):
        for bn in ((64, 128, 256) if rows <= 512 else (128, 256)):
            for split in ((1, 2, 4) if k >= 8192 else (1, 2, 4) if k >= 4096 else (1, 2)):
                if k % (128 * split):
                    continue
                for nw in (4, 8):
                    if bm * bn >= 32768 and nw == 4:
                        continue
                    yield W4Config(bm, bn, 128, split, nw, 3)


def gemm(args) -> dict:
    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.ops.vit_kernels import vit_gemm
    from pi05_vllm.ops.w4a8 import fp8_gemm

    arms = set(args.arms.split(","))
    torch.manual_seed(0)
    res: dict = {"batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT", "")}
    for name in args.shapes.split(","):
        n, k = SHAPES[name]
        w = torch.randn(n, k, device=DEV) * 0.02
        ws = (w.abs().amax(1) / 448.0).float()
        codes = (w / ws[:, None]).to(torch.float8_e4m3fn)
        wb = w.to(torch.bfloat16)
        del w
        cn = n_copies(n * k)
        ops = [ql.CublasFp8Op(codes.view(torch.uint8).clone(), ws.clone(), DEV) for _ in range(cn)]
        bf = [wb.clone() for _ in range(n_copies(2 * n * k))] if "bf16" in arms else []
        for m in (int(r) for r in args.rows.split(",")):
            x = torch.randn(m, k, device=DEV)
            xs = (x.abs().amax(1, keepdim=True) / 448.0).float()
            xq = (x / xs).to(torch.float8_e4m3fn)
            ref = ql.VllmFp8Op.gemm_q(ops[0], xq, xs).float()
            r = res.setdefault(name, {}).setdefault(f"M{m}", {})

            def run(arm, fn, count=cn):
                out = _guard(lambda: fn(0))
                if isinstance(out, dict):
                    r[arm] = out
                else:
                    r[arm] = _guard(lambda: {"us": round(graph_time_us(fn, count, iters=args.iters), 2),
                                             "rel": round(rel_err(out, ref), 5)})
                print(name, m, arm, r[arm], flush=True)

            if "cutlass" in arms:
                run("cutlass", lambda i: ql.VllmFp8Op.gemm_q(ops[i], xq, xs))
                if m > 512:
                    run("cutlass_512_plus_rest", lambda i: torch.cat(
                        [ql.VllmFp8Op.gemm_q(ops[i], xq[:512], xs[:512]),
                         ql.VllmFp8Op.gemm_q(ops[i], xq[512:], xs[512:])]))
            if "scaled_mm" in arms:
                run("scaled_mm", lambda i: ql.CublasFp8Op.gemm_q(ops[i], xq, xs))
            if "triton_vit" in arms:
                run("triton_vit", lambda i: vit_gemm(xq, ops[i].w_t.t(), a_scale=xs.view(-1), w_scale=ops[i].ws.view(-1)))
            if "bf16" in arms:
                xb = x.to(torch.bfloat16)
                run("bf16_cublas", lambda i: F.linear(xb, bf[i]), count=len(bf))
            if "triton_sweep" in arms:
                best = []
                for c in triton_configs(k, m):
                    fn = lambda i, c=c: fp8_gemm(xq, xs.view(-1), ops[i].w_t.t(), ops[i].ws.view(-1), cfg=c)  # noqa: E731
                    out = _guard(lambda: fn(0))
                    if isinstance(out, dict):
                        continue
                    t = _guard(lambda: graph_time_us(fn, cn, iters=args.iters))
                    if not isinstance(t, dict):
                        best.append({"cfg": list(c), "us": round(t, 2), "rel": round(rel_err(out, ref), 5)})
                best.sort(key=lambda s: s["us"])
                r["triton_sweep"] = {"top": best[:4], "measured": len(best)}
                print(name, m, "triton_sweep", best[:2], flush=True)
            pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
        ops = []
        bf = []
        torch.cuda.empty_cache()
    return res


def attn(args) -> dict:
    hq, hkv, d = 8, 1, 256
    scale = d ** -0.5
    res: dict = {}
    for t in (int(r) for r in args.rows.split(",")):
        torch.manual_seed(t)
        sets = [(torch.randn(t, hq, d, device=DEV, dtype=torch.bfloat16),
                 torch.randn(t, hkv, d, device=DEV, dtype=torch.bfloat16),
                 torch.randn(t, hkv, d, device=DEV, dtype=torch.bfloat16)) for _ in range(4)]
        q0, k0, v0 = (a.float() for a in sets[0])
        ref = F.scaled_dot_product_attention(q0.transpose(0, 1), k0.expand(t, hq, d).transpose(0, 1),
                                             v0.expand(t, hq, d).transpose(0, 1), scale=scale).transpose(0, 1)
        cu = torch.tensor([0, t], dtype=torch.int32, device=DEV)
        used = torch.tensor([t], dtype=torch.int32, device=DEV)
        r = res.setdefault(f"T{t}", {})

        def run(arm, fn):
            out = _guard(lambda: fn(0))
            if isinstance(out, dict):
                r[arm] = out
            else:
                r[arm] = _guard(lambda: {"us": round(graph_time_us(fn, len(sets), iters=args.iters), 2),
                                         "rel": round(rel_err(out.reshape(t, hq, d), ref), 5)})
            print(t, arm, r[arm], flush=True)

        def fa2(i):
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            q, k, v = sets[i]
            return flash_attn_varlen_func(q=q, k=k, v=v, max_seqlen_q=t, cu_seqlens_q=cu, max_seqlen_k=t,
                                          cu_seqlens_k=cu, softmax_scale=scale, causal=False, fa_version=2)

        run("fa2", fa2)
        for tile in ((64, 64), (64, 128), (128, 64), (128, 32)):
            def fa4(i, tile=tile, varlen=False):
                from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

                q, k, v = sets[i]
                if varlen:
                    return _flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=t, max_seqlen_k=t,
                                           softmax_scale=scale, causal=False, tile_mn=tile)[0]
                return _flash_attn_fwd(q[None], k[None], v[None], seqused_k=used, softmax_scale=scale, causal=False,
                                       tile_mn=tile)[0]

            run(f"fa4_{tile[0]}x{tile[1]}", fa4)
            run(f"fa4_{tile[0]}x{tile[1]}_varlen", lambda i, f=fa4: f(i, varlen=True))

        def fi(i):
            import flashinfer

            q, k, v = sets[i]
            return flashinfer.single_prefill_with_kv_cache(q, k, v, causal=False, kv_layout="NHD", sm_scale=scale)

        run("flashinfer", fi)

        def sdpa(i):
            q, k, v = sets[i]
            return F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                                  v.transpose(0, 1)[None], scale=scale, enable_gqa=True)[0].transpose(0, 1)

        run("sdpa_gqa", sdpa)
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("gemm", "attn"))
    p.add_argument("--rows", default=None)
    p.add_argument("--shapes", default="gate_up,down")
    p.add_argument("--arms", default="cutlass,scaled_mm,triton_vit,bf16,triton_sweep")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.rows = args.rows or ("448,512,544,560,576,640" if args.what == "gemm" else "560,576")
    print(torch.cuda.get_device_name(), "VLLM_BATCH_INVARIANT=" + os.environ.get("VLLM_BATCH_INVARIANT", ""), flush=True)
    try:
        (gemm if args.what == "gemm" else attn)(args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
