#!/usr/bin/env python
"""Phase 0: which kernel providers run correctly on SM120 *inside a CUDA graph*.

For every candidate: eager result vs a torch reference (relative error), then capture into a CUDA graph,
replay, and require the replayed output to equal the eager output bit for bit (same kernel, same inputs).
Also reports the replayed time. Candidates are the building blocks of Phases 2-6:

  quack_gemm_bf16        plain GEMM (prefix qkv shape)
  quack_gemm_geglu       GEMM + GeGLU epilogue on vLLM's [gate; up] weight (concat_layout), prefix MLP up
  quack_gemm_add         GEMM + residual add (o_proj / down_proj)
  quack_gemm_rms         GEMM + residual add + row rstd (norm folding, producer side)
  quack_gemm_norm_act    GEMM on un-normalised rows x rstd (+ activation) (norm folding, consumer side)
  quack_mxfp8 / nvfp4    block-scaled GEMMs; quack_mxfp8_geglu fuses the MLP up-projection
  w4a16_nvfp4_m16        4-bit weight-only GEMM at the expert's M=16
  fa4_sm120_d256/_d80    FlashAttention-4 SM120 kernel, prefix (8 q heads, 1 kv head, d=256, 64x64 tile)
                         and SigLIP (16 heads, d=72 padded to 80)
  vllm_fp8 / vllm_nvfp4  vLLM CUTLASS fallbacks; vllm_rms_fp8_quant fused norm + quantise

  scripts/gpu_run.sh python bench/capture_smoke.py --out results/phase0_capture.json
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import Results, guarded, rel_err  # noqa: E402

DEV = torch.device("cuda")


def check(fn, ref, iters=50):
    """Eager vs reference, then graph replay vs eager (bitwise), plus replay time."""
    out = fn()
    outs = out if isinstance(out, (tuple, list)) else (out,)
    refs = ref if isinstance(ref, (tuple, list)) else (ref,)
    errs = [round(rel_err(o, r), 6) for o, r in zip(outs, refs) if r is not None]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = fn()
    g.replay()
    torch.cuda.synchronize()
    gouts = gout if isinstance(gout, (tuple, list)) else (gout,)
    equal = all(torch.equal(a, b) for a, b in zip(gouts, outs) if a is not None and b is not None)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return {"eager_rel_err": errs, "graph_equals_eager": equal, "graph_us": round(a.elapsed_time(b) * 1e3 / iters, 2)}


def rms_ref(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase0_capture.json")
    args = ap.parse_args()
    res = Results(args.out)
    torch.manual_seed(0)
    m = 192
    x = torch.randn(m, 2048, device=DEV, dtype=torch.bfloat16)
    w_qkv = torch.randn(2560, 2048, device=DEV, dtype=torch.bfloat16) * 0.02
    w_gu = torch.randn(32768, 2048, device=DEV, dtype=torch.bfloat16) * 0.02
    w_o = torch.randn(2048, 2048, device=DEV, dtype=torch.bfloat16) * 0.02
    resid = torch.randn(m, 2048, device=DEV, dtype=torch.bfloat16)
    g_norm = torch.randn(2048, device=DEV, dtype=torch.bfloat16) * 0.1

    def t_gemm():
        from quack.gemm_interface import gemm
        return check(lambda: gemm(x, w_qkv.t(), tuned=False), F.linear(x, w_qkv))

    def t_geglu():
        from quack.gemm_interface import gemm_act
        h = F.linear(x, w_gu).float()
        ref = (F.gelu(h[:, :16384], approximate="tanh") * h[:, 16384:]).to(torch.bfloat16)
        return check(lambda: gemm_act(x, w_gu.t(), activation="geglu", store_preact=False, tuned=False,
                                      concat_layout=("B",))[1], ref)

    def t_add():
        from quack.gemm_interface import gemm_add
        return check(lambda: gemm_add(x, w_o.t(), resid, tuned=False), F.linear(x, w_o) + resid)

    def t_rms():
        from quack.gemm_interface import gemm_rms
        d = (F.linear(x, w_o).float() + resid.float())
        rstd = torch.rsqrt(d.pow(2).mean(-1) + 1e-6)
        return check(lambda: gemm_rms(x, w_o.t(), C=resid, tuned=False), (d.to(torch.bfloat16), rstd))

    def t_norm_act():
        # RMSNorm(x) @ W^T == rstd * (x @ (W * (1 + g))^T): gain folded into the weight, rstd in the epilogue.
        from quack.gemm_interface import gemm_norm_act
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1) + 1e-6)
        w_fold = (w_qkv.float() * (1.0 + g_norm.float())[None, :]).to(torch.bfloat16)
        ref = F.linear(rms_ref(x, g_norm), w_qkv)
        return check(lambda: gemm_norm_act(x, w_fold.t(), rstd=rstd, tuned=False)[1], ref)

    def t_bs(fmt):
        from quack.blockscaled.operand import BlockScaledOperand as BSO
        from quack.gemm_interface import gemm
        a, b = BSO.quantize(x, fmt), BSO.quantize(w_gu, fmt).mT
        return check(lambda: gemm(a, b, tuned=False), F.linear(x, w_gu))

    def t_bs_geglu():
        from quack.blockscaled.operand import BlockScaledOperand as BSO
        from quack.gemm_interface import gemm_act
        wi = torch.cat([w_gu[:16384].unsqueeze(1), w_gu[16384:].unsqueeze(1)], 1).reshape(32768, 2048)  # interleave
        a, b = BSO.quantize(x, "mxfp8_e4m3"), BSO.quantize(wi, "mxfp8_e4m3").mT
        h = F.linear(x, w_gu).float()
        ref = (F.gelu(h[:, :16384], approximate="tanh") * h[:, 16384:]).to(torch.bfloat16)
        return check(lambda: gemm_act(a, b, activation="geglu", store_preact=False, tuned=False)[1], ref)

    def t_w4():
        from quack.gemm_w4 import gemm_w4a16, prepare_w4_weight
        from quack.operand_transform.formats import decode_format
        f = decode_format("nvfp4")
        w = torch.randn(8192, 1024, device=DEV, dtype=torch.bfloat16) * 0.02
        q, sf = f.quantize_reference(w)
        blob, sfb = prepare_w4_weight(q, sf, "nvfp4")
        a16 = torch.randn(16, 1024, device=DEV, dtype=torch.bfloat16)
        ref = F.linear(a16, f.dequant_reference(q, sf).to(torch.bfloat16)[:8192])
        return check(lambda: gemm_w4a16(a16, blob, sfb, wformat="nvfp4", n_out=8192), ref)

    def t_fa4(hq, hkv, d, seqlen, tile):
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        q = torch.randn(1, seqlen, hq, d, device=DEV, dtype=torch.bfloat16)
        k = torch.randn(1, seqlen, hkv, d, device=DEV, dtype=torch.bfloat16)
        v = torch.randn(1, seqlen, hkv, d, device=DEV, dtype=torch.bfloat16)
        rep = hq // hkv
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(rep, 2).transpose(1, 2),
                                             v.repeat_interleave(rep, 2).transpose(1, 2)).transpose(1, 2)
        return check(lambda: _flash_attn_fwd(q, k, v, causal=False, tile_mn=tile)[0], ref)

    def t_vllm_fp8():
        from vllm import _custom_ops as ops
        xq, xs = ops.scaled_fp8_quant(x)
        wq, ws = ops.scaled_fp8_quant(w_gu)
        return check(lambda: ops.cutlass_scaled_mm(xq, wq.t(), xs, ws, torch.bfloat16), F.linear(x, w_gu))

    def t_vllm_nvfp4():
        from vllm import _custom_ops as ops
        gx = (448.0 * 6.0 / x.abs().amax().float()).reshape(1)
        gw = (448.0 * 6.0 / w_gu.abs().amax().float()).reshape(1)
        wq, wsf = ops.scaled_fp4_quant(w_gu, gw)
        alpha = (1.0 / (gx * gw)).float()

        def fn():
            xq, xsf = ops.scaled_fp4_quant(x, gx)
            return ops.cutlass_scaled_fp4_mm(xq, wq, xsf, wsf, alpha, torch.bfloat16)

        return check(fn, F.linear(x, w_gu))

    def t_vllm_rms_fp8():
        out = torch.empty(m, 2048, device=DEV, dtype=torch.float8_e4m3fn)
        scale = torch.tensor([0.05], device=DEV, dtype=torch.float32)
        w1 = (1.0 + g_norm.float()).to(torch.bfloat16)

        def fn():
            torch.ops._C.rms_norm_static_fp8_quant(out, x, w1, scale, 1e-6)
            return out.float() * scale

        return check(fn, rms_ref(x, g_norm).float())

    tests = {
        "quack_gemm_bf16": t_gemm,
        "quack_gemm_geglu": t_geglu,
        "quack_gemm_add": t_add,
        "quack_gemm_rms": t_rms,
        "quack_gemm_norm_act": t_norm_act,
        "quack_mxfp8": lambda: t_bs("mxfp8_e4m3"),
        "quack_nvfp4": lambda: t_bs("nvfp4"),
        "quack_mxfp4": lambda: t_bs("mxfp4"),
        "quack_mxfp8_geglu": t_bs_geglu,
        "w4a16_nvfp4_m16": t_w4,
        "fa4_sm120_d256_t64x64": lambda: t_fa4(8, 1, 256, 192, (64, 64)),
        "fa4_sm120_d256_default": lambda: t_fa4(8, 1, 256, 192, None),
        "fa4_sm120_d80": lambda: t_fa4(16, 16, 80, 256, None),
        "vllm_fp8": t_vllm_fp8,
        "vllm_nvfp4": t_vllm_nvfp4,
        "vllm_rms_fp8_quant": t_vllm_rms_fp8,
    }
    for name, fn in tests.items():
        r = guarded(res, ("tests", name), fn)
        print(f"{name:26s} {r}", flush=True)


if __name__ == "__main__":
    main()
