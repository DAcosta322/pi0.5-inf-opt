#!/usr/bin/env python
"""Multi-architecture Triton tile tuner for Jetson/Ada/Blackwell (`results/profiles/<profile.name>.json`).

Tunes every production kernel shape directly on the current GPU (L4 SM89, L40S SM89, RTX PRO 6000 SM120, or
Jetson AGX Thor SM110 / Orin SM87) so no GPU ever suffers from another architecture's tile table.

  python bench/tune_edge.py [--out results/profiles/auto.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm.arch_profiles import PROFILES_DIR, detect_profile  # noqa: E402
from pi05_vllm.ops import dense_attn as da  # noqa: E402
from pi05_vllm.ops import expert_attn as ea  # noqa: E402
from pi05_vllm.ops import quant_linear as ql  # noqa: E402
from pi05_vllm.ops import skinny_gemm as sg  # noqa: E402
from pi05_vllm.ops import vit_kernels as vk  # noqa: E402
from pi05_vllm.ops import w4a8  # noqa: E402
from pi05_vllm.quant_formats import encode  # noqa: E402


def bench_fn(fn, warmup: int = 8, iters: int = 40) -> float:
    """Return median-like GPU ms (mean of `iters` inside CUDA events)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=None)
    p.add_argument("--iters", type=int, default=30)
    args = p.parse_args()

    dev = torch.device("cuda")
    prof = detect_profile(dev)
    props = torch.cuda.get_device_properties(dev)
    out_path = pathlib.Path(args.out) if args.out else (PROFILES_DIR / f"{prof.name}.json")
    print(f"Tuning profile={prof.name} on {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs)", flush=True)

    result: dict = {
        "profile": prof.name,
        "device": {"name": props.name, "cc": [props.major, props.minor], "sms": props.multi_processor_count},
        "gemm": {},
        "w4a8": {},
        "w4a16": {},
        "splitk": {},
        "vit_attn": None,
        "prefix_attn": None,
        "attn": None,
        "timings_us": {},
    }
    t0 = time.time()

    # 1. SigLIP & bf16/fp8 vit_gemm shapes
    vit_shapes = [
        (3456, 1152, False, 512),
        (1152, 1152, False, 512),
        (2048, 1152, False, 512),
    ]
    if prof.supports_fp8:
        vit_shapes += [
            (3456, 1152, True, 512),
            (4352, 1152, True, 512),
            (1152, 4352, True, 512),
            (4304, 1152, True, 512),
            (1152, 4304, True, 512),
        ]
    for n, k, fp8, m in vit_shapes:
        if fp8:
            a = torch.randn(m, k, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            w = torch.randn(n, k, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            as_ = torch.ones(m, device=dev, dtype=torch.float32)
            ws = torch.ones(n, device=dev, dtype=torch.float32)
        else:
            a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
            as_ = ws = None
        bias = torch.zeros(n, device=dev, dtype=torch.bfloat16)
        best_ms, best_cfg = float("inf"), None
        for cfg in vk.vit_configs(n, k, fp8, m):
            try:
                ms = bench_fn(lambda c=cfg: vk.vit_gemm(a, w, bias=bias, a_scale=as_, w_scale=ws, cfg=c), iters=args.iters)
            except Exception:
                continue
            if ms < best_ms:
                best_ms, best_cfg = ms, cfg
        if best_cfg is not None:
            key = f"{n},{k},{int(fp8)}"
            result["gemm"][key] = list(best_cfg)
            result["timings_us"][f"vit_gemm:{key}"] = round(best_ms * 1e3, 1)
            print(f"  vit_gemm {key}: {best_ms * 1e3:.1f} us  cfg={tuple(best_cfg)}", flush=True)

    # 2. W4A8 lin4_gemm (SM89+)
    if prof.supports_fp8:
        for n, k, m in ((32768, 2048, 576), (2048, 16384, 576), (4352, 1152, 512), (1152, 4352, 512)):
            a = torch.randn(m, k, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            as_ = torch.ones(m, device=dev, dtype=torch.float32)
            words = torch.zeros(n, k // 8, device=dev, dtype=torch.int32)
            bases = torch.zeros(n, k // 16, device=dev, dtype=torch.uint8)
            ws = torch.ones(n, device=dev, dtype=torch.float32)
            best_ms, best_cfg = float("inf"), None
            for cfg in w4a8.w4_configs(n, k, m, w4a16=False):
                try:
                    ms = bench_fn(lambda c=cfg: w4a8.lin4_gemm(a, as_, words, bases, ws, c), iters=args.iters)
                except Exception:
                    continue
                if ms < best_ms:
                    best_ms, best_cfg = ms, cfg
            if best_cfg is not None:
                key = f"{n},{k}"
                result["w4a8"][key] = list(best_cfg)
                result["timings_us"][f"w4a8:{key}"] = round(best_ms * 1e3, 1)
                print(f"  w4a8     {key}: {best_ms * 1e3:.1f} us  cfg={tuple(best_cfg)}", flush=True)

    # 3. W4A16 int4_w4a16_gemm (all arches including SM87 Orin)
    for n, k, m in ((32768, 2048, 576), (2048, 16384, 576), (4304, 1152, 512), (3456, 1152, 512)):
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        packed = torch.zeros(n, k // 2, device=dev, dtype=torch.uint8)
        scales = torch.ones(n, k // 128, device=dev, dtype=torch.float32)
        best_ms, best_cfg = float("inf"), None
        for cfg in w4a8.w4_configs(n, k, m, w4a16=True):
            try:
                ms = bench_fn(lambda c=cfg: w4a8.int4_w4a16_gemm(a, packed, scales, c), iters=args.iters)
            except Exception:
                continue
            if ms < best_ms:
                best_ms, best_cfg = ms, cfg
        if best_cfg is not None:
            key = f"{n},{k}"
            result["w4a16"][key] = list(best_cfg)
            result["timings_us"][f"w4a16:{key}"] = round(best_ms * 1e3, 1)
            print(f"  w4a16    {key}: {best_ms * 1e3:.1f} us  cfg={tuple(best_cfg)}", flush=True)

    # 4. Expert skinny_splitk (bf16=0, fp8=1, int4_g128=2)
    wfmts = (0, 1, 2) if prof.supports_fp8 else (0, 2)
    for n, k, gelu in ((2560, 1024, False), (1024, 2048, False), (4096, 1024, True), (1024, 4096, False)):
        a = torch.randn(15, k, device=dev, dtype=torch.bfloat16)
        rows = 2 * n if gelu else n
        for wfmt in wfmts:
            if wfmt == 0:
                w = torch.randn(rows, k, device=dev, dtype=torch.bfloat16)
            elif wfmt == 1:
                codes, sc = encode(torch.randn(rows, k, device=dev, dtype=torch.bfloat16), "fp8_channel")
                w = ql.SkinnyWeight.from_codes(codes, sc, "fp8_channel", dev)
            else:
                codes, sc = encode(torch.randn(rows, k, device=dev, dtype=torch.bfloat16), "int4_g128")
                w = ql.SkinnyWeight.from_codes(codes, sc, "int4_g128", dev)
            best_ms, best_cfg = float("inf"), None
            for cfg in sg.splitk_configs(n, k, wfmt, gelu):
                try:
                    ms = bench_fn(lambda c=cfg: sg.skinny_splitk(a, w, c, gelu_mul=gelu, pdl=prof.supports_pdl),
                                  iters=args.iters)
                except Exception:
                    continue
                if ms < best_ms:
                    best_ms, best_cfg = ms, cfg
            if best_cfg is not None:
                key = f"{n},{k},{wfmt},{int(gelu)}"
                result["splitk"][key] = list(best_cfg)
                result["timings_us"][f"splitk:{key}"] = round(best_ms * 1e3, 1)
                print(f"  splitk   {key}: {best_ms * 1e3:.1f} us  cfg={tuple(best_cfg)}", flush=True)

    # 5. SigLIP Triton attention
    qkv = torch.randn(512, 3 * 1152, device=dev, dtype=torch.bfloat16)
    out_a = torch.empty(512, 1152, device=dev, dtype=torch.bfloat16)
    best_ms, best_cfg = float("inf"), None
    for cfg in vk.VIT_ATTN_CONFIGS:
        try:
            ms = bench_fn(lambda c=cfg: vk.vit_attention(qkv, 2, 256, 16, 72, 72 ** -0.5, out=out_a, cfg=c),
                          iters=args.iters)
        except Exception:
            continue
        if ms < best_ms:
            best_ms, best_cfg = ms, cfg
    if best_cfg is not None:
        result["vit_attn"] = list(best_cfg)
        result["timings_us"]["vit_attn"] = round(best_ms * 1e3, 1)
        print(f"  vit_attn: {best_ms * 1e3:.1f} us  cfg={tuple(best_cfg)}", flush=True)

    # 6. Prefix Triton attention (M = 576 tokens)
    q_pre = torch.randn(576, 8 * 256, device=dev, dtype=torch.bfloat16)
    kv_pre = torch.randn(1040, 2 * 256, device=dev, dtype=torch.bfloat16)
    seq_pre = torch.tensor([572], dtype=torch.int32, device=dev)
    best_ms, best_pa = float("inf"), None
    for cfg, bal in da.prefix_attn_configs():
        try:
            pa = da.PrefixAttention(max_tokens=720, num_heads=8, head_dim=256, device=dev,
                                    backend="triton", config=cfg, pdl=prof.supports_pdl, balanced=bal)
            ms = bench_fn(lambda p_=pa: p_(q_pre, kv_pre, seq_pre), iters=args.iters)
        except Exception:
            continue
        if ms < best_ms:
            best_ms, best_pa = ms, (cfg, bal)
    if best_pa is not None:
        result["prefix_attn"] = {"config": list(best_pa[0]), "balanced": best_pa[1]}
        result["timings_us"]["prefix_attn"] = round(best_ms * 1e3, 1)
        print(f"  prefix_attn: {best_ms * 1e3:.1f} us  cfg={tuple(best_pa[0])} bal={best_pa[1]}", flush=True)

    # 7. Expert Triton attention (H = 15, prefix = 572)
    q_exp = torch.randn(15, 8 * 256, device=dev, dtype=torch.bfloat16)
    best_ms, best_ea = float("inf"), None
    for cfg in ea.attn_configs():
        for bal in ((False, True) if cfg.splits > 1 else (False,)):
            for pre in ((False, True) if prof.supports_pdl else (False,)):
                try:
                    att = ea.TritonExpertAttention(num_slots=1040, horizon=15, num_heads=8, head_dim=256,
                                                   device=dev, pdl=prof.supports_pdl, preload=pre)
                    att.set_config(cfg)
                    att.set_options(preload=pre, balanced=bal, coop=False)
                    att.set_prefix_len(seq_pre)
                    ms = bench_fn(lambda a_=att: a_(q_exp, kv_pre), iters=args.iters)
                except Exception:
                    continue
                if ms < best_ms:
                    best_ms, best_ea = ms, (cfg, pre, bal)
    if best_ea is not None:
        result["attn"] = {"config": list(best_ea[0]), "preload": best_ea[1], "balanced": best_ea[2], "coop": False}
        result["timings_us"]["expert_attn"] = round(best_ms * 1e3, 1)
        print(f"  expert_attn: {best_ms * 1e3:.1f} us  cfg={tuple(best_ea[0])} pre={best_ea[1]} bal={best_ea[2]}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(f"Saved {out_path} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
