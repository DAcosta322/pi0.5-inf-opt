#!/usr/bin/env python
"""Phase 0: tensor-core rates on this GPU, at large squares (peaks) and at the model's exact GEMM shapes.

Providers (each skipped with a recorded error if it does not run here):
  torch_bf16           F.linear (cuBLAS)
  torch_fp8            torch._scaled_mm, e4m3 x e4m3, per-tensor scales
  torch_fp8_rowwise    torch._scaled_mm, per-row / per-column scales
  quack_bf16           QuACK SM120 GEMM, analytic (nvMMH) config
  quack_mxfp8          QuACK blockscaled MXFP8 x MXFP8 (block-scaled instruction, unit-free scales)
  quack_nvfp4          QuACK blockscaled NVFP4 x NVFP4
  quack_mxfp4          QuACK blockscaled MXFP4 x MXFP4
  quack_w4mx_a8mx      QuACK blockscaled MXFP4 weights x MXFP8 activations (mixed operand formats)
  vllm_fp8             vLLM cutlass_scaled_mm, e4m3, scalar scales
  vllm_nvfp4           vLLM cutlass_scaled_fp4_mm (activation quantisation timed separately)
  w4a16_<fmt>          QuACK gemm_w4a16 weight-only (bf16 activations): nvfp4, int4, mxfp4, fp8, int8

Model shapes use weight copies streaming >= 3x L2 per pass, timed inside a CUDA graph, so bandwidth-bound
shapes report true DRAM rates. Activation quantisation (a separate kernel per GEMM on the quantised paths) is
reported as its own row per M.

  scripts/gpu_run.sh python bench/calib_gemm.py --out results/phase0_gemm.json [--quick]
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import Results, graph_time_us, guarded, n_copies, rel_err  # noqa: E402

# (N, K) of weight [N, K]; GEMM is out[M, N] = x[M, K] @ W^T.
PREFIX = {"qkv": (2560, 2048), "o": (2048, 2048), "gate_up": (32768, 2048), "down": (2048, 16384)}
SIGLIP = {"qkv": (3456, 1152), "o": (1152, 1152), "fc1": (4352, 1152), "fc2": (1152, 4352)}  # 4304 padded to 4352
EXPERT = {"qkv": (2560, 1024), "o": (1024, 2048), "gate_up": (8192, 1024), "down": (1024, 4096)}
FP8 = torch.float8_e4m3fn
E4M3_MAX, E2M1_MAX = 448.0, 6.0


def _w(n, k, copies, dev, scale=0.02):
    return [torch.randn(n, k, device=dev, dtype=torch.bfloat16) * scale for _ in range(copies)]


# ------------------------------------------------------------------------------------------- providers
# Each builder returns (fn(i) -> out, check() -> rel. error vs bf16 reference of copy 0, bytes per weight copy).


def p_torch_bf16(x, ws):
    return (lambda i: F.linear(x, ws[i])), (lambda: 0.0), ws[0].numel() * 2


def _fp8_tensor(t):
    s = t.abs().amax().float().clamp_min(1e-12) / E4M3_MAX
    return (t.float() / s).to(FP8), s.reshape(())


def p_torch_fp8(x, ws):
    xq, xs = _fp8_tensor(x)
    wq = [_fp8_tensor(w) for w in ws]

    def fn(i):
        return torch._scaled_mm(xq, wq[i][0].t(), scale_a=xs, scale_b=wq[i][1], out_dtype=torch.bfloat16)

    return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), ws[0].numel()


def p_torch_fp8_rowwise(x, ws):
    xs = (x.abs().amax(dim=1, keepdim=True).float() / E4M3_MAX).clamp_min(1e-12)
    xq = (x.float() / xs).to(FP8)
    wq = []
    for w in ws:
        s = (w.abs().amax(dim=1, keepdim=True).float() / E4M3_MAX).clamp_min(1e-12)
        wq.append(((w.float() / s).to(FP8), s.t().contiguous()))

    def fn(i):
        return torch._scaled_mm(xq, wq[i][0].t(), scale_a=xs, scale_b=wq[i][1], out_dtype=torch.bfloat16)

    return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), ws[0].numel()


def p_quack_bf16(x, ws):
    from quack.gemm_interface import gemm

    def fn(i):
        return gemm(x, ws[i].t(), tuned=False)

    return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), ws[0].numel() * 2


def _quack_bs(fmt_a, fmt_b, bytes_per_elem):
    def build(x, ws):
        from quack.blockscaled.operand import BlockScaledOperand as BSO
        from quack.gemm_interface import gemm

        a = BSO.quantize(x, fmt_a)
        bs = [BSO.quantize(w, fmt_b).mT for w in ws]  # (N, K) quantised along K -> (K, N) operand

        def fn(i):
            return gemm(a, bs[i], tuned=False)

        return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), int(ws[0].numel() * bytes_per_elem)

    return build


def p_vllm_fp8(x, ws):
    from vllm import _custom_ops as ops

    xq, xs = _fp8_tensor(x)
    wq = [_fp8_tensor(w) for w in ws]

    def fn(i):
        return ops.cutlass_scaled_mm(xq, wq[i][0].t(), xs.reshape(1), wq[i][1].reshape(1), torch.bfloat16)

    return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), ws[0].numel()


def _nvfp4_gs(t):
    return (E4M3_MAX * E2M1_MAX / t.abs().amax().float().clamp_min(1e-12)).reshape(1)


def p_vllm_nvfp4(x, ws):
    from vllm import _custom_ops as ops

    gx = _nvfp4_gs(x)
    xq, xsf = ops.scaled_fp4_quant(x, gx)
    wq = []
    for w in ws:
        gw = _nvfp4_gs(w)
        q, sf = ops.scaled_fp4_quant(w, gw)
        wq.append((q, sf, (1.0 / (gx * gw)).float()))

    def fn(i):
        q, sf, alpha = wq[i]
        return ops.cutlass_scaled_fp4_mm(xq, q, xsf, sf, alpha, torch.bfloat16)

    return fn, (lambda: rel_err(fn(0), F.linear(x, ws[0]))), ws[0].numel() // 2


def _w4a16(fmt, bytes_per_elem):
    def build(x, ws):
        from quack.gemm_w4 import gemm_w4a16, prepare_w4_weight
        from quack.operand_transform.formats import decode_format

        f = decode_format(fmt)
        n = ws[0].shape[0]
        packed = []
        for w in ws:
            q, sf = f.quantize_reference(w)
            packed.append(prepare_w4_weight(q, sf, fmt))
        q0, sf0 = f.quantize_reference(ws[0])

        def fn(i):
            blob, sfb = packed[i]
            return gemm_w4a16(x, blob, sfb, wformat=fmt, n_out=n)

        def check():
            if not f.roundtrip:
                return "unchecked (per-channel scale lives in the epilogue)"
            wd = f.dequant_reference(q0, sf0).to(torch.bfloat16)
            return rel_err(fn(0), F.linear(x, wd[:n]))

        return fn, check, int(ws[0].numel() * bytes_per_elem)

    return build


PROVIDERS = {
    "torch_bf16": p_torch_bf16,
    "torch_fp8": p_torch_fp8,
    "torch_fp8_rowwise": p_torch_fp8_rowwise,
    "quack_bf16": p_quack_bf16,
    "quack_mxfp8": _quack_bs("mxfp8_e4m3", "mxfp8_e4m3", 1.03125),
    "quack_nvfp4": _quack_bs("nvfp4", "nvfp4", 0.5625),
    "quack_mxfp4": _quack_bs("mxfp4", "mxfp4", 0.53125),
    "quack_w4mx_a8mx": _quack_bs("mxfp8_e4m3", "mxfp4", 0.53125),
    "vllm_fp8": p_vllm_fp8,
    "vllm_nvfp4": p_vllm_nvfp4,
    "w4a16_nvfp4": _w4a16("nvfp4", 0.5625),
    "w4a16_int4": _w4a16("int4", 0.515625),
    "w4a16_mxfp4": _w4a16("mxfp4", 0.53125),
    "w4a16_fp8": _w4a16("fp8", 1.0),
    "w4a16_int8": _w4a16("int8", 1.0),
}


def measure(res, keys, provider, m, n, k, dev, iters):
    def run():
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        copies = n_copies(int(n * k * 2 * 0.6))  # sized for the bf16 copy; quantised copies stream fewer bytes
        ws = _w(n, k, copies, dev)
        fn, check, wbytes = PROVIDERS[provider](x, ws)
        err = check()
        us = graph_time_us(fn, len(ws), iters=iters)
        out = {"us": round(us, 2), "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
               "weight_GBps": round(wbytes / us / 1e3, 0), "rel_err": err if isinstance(err, str) else round(err, 5),
               "copies": copies}
        del ws
        torch.cuda.empty_cache()
        return out

    return guarded(res, keys, run)


def act_quant_rows(res, dev, ms, k):
    """Cost of quantising the activation (one extra kernel per GEMM on W8A8 / W4A4 paths)."""
    from vllm import _custom_ops as ops

    for m in ms:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        gx = _nvfp4_gs(x)
        guarded(res, ("act_quant", f"K{k}", f"M{m}", "vllm_scaled_fp4_quant"),
                lambda: round(graph_time_us(lambda i: ops.scaled_fp4_quant(x, gx), 50), 2))
        guarded(res, ("act_quant", f"K{k}", f"M{m}", "vllm_scaled_fp8_quant"),
                lambda: round(graph_time_us(lambda i: ops.scaled_fp8_quant(x), 50), 2))

        def quack_q(fmt):
            from quack.blockscaled.operand import BlockScaledOperand as BSO
            return round(graph_time_us(lambda i: BSO.quantize(x, fmt), 50), 2)

        for fmt in ("mxfp8_e4m3", "nvfp4"):
            guarded(res, ("act_quant", f"K{k}", f"M{m}", f"quack_{fmt}"), lambda f=fmt: quack_q(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase0_gemm.json")
    ap.add_argument("--quick", action="store_true", help="fewer M values and providers")
    ap.add_argument("--providers", default=",".join(PROVIDERS))
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    res = Results(args.out)
    providers = [p for p in args.providers.split(",") if p]

    # 1. Peaks: large squares (compute-bound). One weight copy; L2 effects are negligible at this size.
    for p in providers:
        size = 8192
        measure(res, ("peak", p), p, size, size, size, dev, iters=5)
        print("peak", p, res.data["peak"].get(p), flush=True)

    # 2. Model shapes.
    prefix_ms = [192, 384] if args.quick else [128, 192, 256, 384, 576]
    siglip_ms = [320, 512] if args.quick else [256, 320, 512]
    groups = (("prefix", PREFIX, prefix_ms), ("siglip", SIGLIP, siglip_ms), ("expert", EXPERT, [16, 64]))
    for gname, shapes, ms in groups:
        for sname, (n, k) in shapes.items():
            for m in ms:
                for p in providers:
                    if gname == "expert" and p.startswith(("quack_mx", "quack_nv", "quack_w4mx")):
                        continue  # 128-row MMA tile minimum: the weight-only path is the expert candidate
                    r = measure(res, (gname, sname, f"M{m}", p), p, m, n, k, dev, args.iters)
                    if r and "us" in r:
                        print(f"{gname:6s} {sname:8s} M={m:4d} {p:18s} {r['us']:9.2f} us {r['TFLOPS']:7.1f} TF "
                              f"{r['weight_GBps']:6.0f} GB/s err {r['rel_err']}", flush=True)

    # 3. Activation quantisation cost.
    for k in (2048, 16384, 1152, 4352):
        act_quant_rows(res, dev, [192, 384, 512], k)
    print("done ->", args.out, flush=True)


if __name__ == "__main__":
    main()
