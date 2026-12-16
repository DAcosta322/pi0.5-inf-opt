#!/usr/bin/env python
"""Tile sweep for ops/vit_kernels' GEMM at the SigLIP shapes (512 rows), and the lane-level check of the Triton SigLIP.

1. Per shape (qkv, o, fc1, fc2 in bf16 and fp8, projector), every vit_configs() candidate with the epilogue the lane
   uses, timed in a CUDA graph of 27 calls with a distinct weight per call (as the 27 layers: weights from DRAM,
   activations from L2); vLLM's kernels for the same op are timed the same way (cuBLAS F.linear with bias; for fp8,
   cutlass_scaled_mm and torch._scaled_mm on pre-quantised activations). Every candidate is checked against the default
   tile's output first (relative L2 < 1e-2: the K order is the only difference).
2. --check-lane: the fast lane (lossless and --spec) encodes DROID frames with vLLM's modules and with the Triton
   SigLIP (tuned tiles): relative L2 of the image tokens, and the vision stage's graph time both ways.

3. --extra attn: ops/vit_kernels.vit_attention's configs against the FlashAttention-2 call it replaces (27 calls per
   graph), winner in "attn". --extra group (kernels=group): fc1 storing group-quantised E4M3 (tiles with block_n = 128)
   and fc2 reading the group scales, each swept, then the pair against fc1 + token_quant + fc2 with the tuned tiles;
   winners in "group".
4. --check-lane2: the vision stage (graph time) and image tokens of the --spec lane with FlashAttention-2 and with
   PI05_VIT_ATTN, and of the --group-spec lane (kernels=group) both ways, against --spec with FlashAttention-2.
   With a "prefix_attn" winner (--extra prefix_attn: the Triton prefix attention backend's configs against FA2 at
   576 tokens, 16 calls per graph), also the --spec lane's prefix stage with each backend and the rel L2 between
   their K/V stashes (all 18 layers, valid slots) on every frame.

Writes --out {"gemm": {"N,K,FP8": cfg}, "sweep": ..., "lane": ..., "attn": cfg, "group": ..., "lane2": ...};
PI05_VIT_TRITON=1 PI05_TUNED_VIT=<file> loads it. --base <file> starts from that file's winners and results (--out is
rewritten from scratch, so never point it at the file in use).

  scripts/gpu_submit.sh --time 01:00:00 --name vit python bench/tune_vit.py --check-lane
  python bench/tune_vit.py --base results/tuned_vit.json --shapes "" --extra attn,group --check-lane2 \
      --out results/tuned_vit2.json
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results, guarded  # noqa: E402

# name: (N, K, fp8, epilogue, rows, calls per graph)
SHAPES = {
    "qkv": (3456, 1152, False, "bias", 512, 27),
    "o": (1152, 1152, False, "bias+res", 512, 27),
    "fc1": (4304, 1152, False, "bias+gelu", 512, 27),
    "fc2": (1152, 4304, False, "bias+res", 512, 27),
    "qkv_fp8": (3456, 1152, True, "bias", 512, 27),  # weights=q1v
    "fc1_fp8": (4304, 1152, True, "bias+gelu", 512, 27),
    "fc2_fp8": (1152, 4304, True, "bias+res", 512, 27),
    "proj": (2048, 1152, False, "bias", 512, 1),
    # Gemma prefix at a 576-token bucket (512 image + 64 text), 16-18 layers; no bias (Gemma), residual in the norms
    "p_qkv": (2560, 2048, False, "", 576, 18),
    "p_o": (2048, 2048, False, "", 576, 16),
    "p_gate_up_fp8": (32768, 2048, True, "", 576, 4),
    "p_down_fp8": (2048, 16384, True, "", 576, 4),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--check-lane", action="store_true")
    p.add_argument("--spec", default="schedule=euler5,weights=q1a,kernels=best,depth=skip:1")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "results/tuned_vit.json"))
    p.add_argument("--base", default=None, help="carry over this tuning's winners and results")
    p.add_argument("--extra", default="", help="comma list: attn, group")
    p.add_argument("--check-lane2", action="store_true")
    p.add_argument("--group-spec", default="schedule=euler5,weights=q1a,kernels=group,depth=skip:1")
    args = p.parse_args()
    if args.base and pathlib.Path(args.base).resolve() == pathlib.Path(args.out).resolve():
        p.error("--out must differ from --base (it is rewritten from scratch)")

    import torch

    from pi05_vllm.ops import vit_kernels as vk

    res = Results(args.out)
    dev = torch.device("cuda")
    winners: dict[str, list] = {}
    t0 = time.time()
    if args.base:
        import json

        base = json.loads(pathlib.Path(args.base).read_text())
        vk.load_tuned_vit(args.base)  # the tuned tiles are the defaults below (token-quant pair, group defaults)
        winners.update(base.get("gemm", {}))
        res.put(["gemm"], winners)
        for key in ("sweep", "lane", "attn", "group"):
            if key in base:
                res.put([key], base[key])
        res.put(["base"], str(args.base))

    def graph_us(fn, calls: int) -> float:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(args.reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(5):
                g.replay()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1000 / 5 / calls)
        del g
        return sorted(ts)[len(ts) // 2]

    for name in [s for s in args.shapes.split(",") if s]:
        n, k, fp8, epi, m, calls = SHAPES[name]

        def sweep(name=name, n=n, k=k, fp8=fp8, epi=epi, m=m, calls=calls):
            torch.manual_seed(n + k)
            x = torch.randn(m, k, device=dev).to(torch.bfloat16)
            ws = [(torch.randn(n, k, device=dev) * k**-0.5).to(torch.bfloat16) for _ in range(calls)]
            bias = (torch.randn(n, device=dev) * 0.1).to(torch.bfloat16)
            res0 = torch.randn(m, n, device=dev).to(torch.bfloat16)
            h = res0.clone()
            kw = dict(bias=bias if "bias" in epi else None, gelu="gelu" in epi)
            if fp8:
                from vllm import _custom_ops as ops

                xq, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                xs = xs.view(-1).contiguous()
                wq, wsc = [], []
                for w in ws:
                    s = torch.clamp(w.float().abs().amax(1) / 448.0, min=1e-12)
                    wq.append((w.float() / s[:, None]).to(torch.float8_e4m3fn))
                    wsc.append(s)
                operands = [(xq, wq[i], dict(a_scale=xs, w_scale=wsc[i])) for i in range(calls)]
            else:
                operands = [(x, ws[i], {}) for i in range(calls)]

            def ours(cfg):
                def fn():
                    for a, w, extra in operands:
                        if "res" in epi:
                            vk.vit_gemm(a, w, residual=h, out=h, cfg=cfg, **kw, **extra)
                        else:
                            vk.vit_gemm(a, w, cfg=cfg, **kw, **extra)
                return fn

            # vLLM's kernels for the op (what the module path runs; GELU / residual as separate kernels)
            if fp8:
                from pi05_vllm.ops.quant_linear import BestFp8Op

                bops = [BestFp8Op(wq[i].view(torch.uint8), wsc[i], dev) for i in range(calls)]

                def base():
                    for op in bops:
                        y = op.gemm_q(xq, xs.view(-1, 1), kw["bias"])
                        if "gelu" in epi:
                            y = torch.nn.functional.gelu(y, approximate="tanh")
                        if "res" in epi:
                            h.add_(y)
            else:
                def base():
                    for w in ws:
                        y = torch.nn.functional.linear(x, w, kw["bias"])
                        if "gelu" in epi:
                            y = torch.nn.functional.gelu(y, approximate="tanh")
                        if "res" in epi:
                            h.add_(y)

            base_us = graph_us(base, calls)
            default = vk.vit_config(n, k, fp8)
            a0, w0, e0 = operands[0]
            ref = vk.vit_gemm(a0, w0, cfg=default, **kw, **e0).float()
            rows = []
            for cfg in vk.vit_configs(n, k, fp8, m) + [default]:
                try:
                    out = vk.vit_gemm(a0, w0, cfg=cfg, **kw, **e0).float()
                    err = float((out - ref).norm() / ref.norm())
                    if err > 1e-2:
                        rows.append({"cfg": list(cfg), "error": f"rel L2 {err:.3g} vs the default tile"})
                        continue
                    rows.append({"cfg": list(cfg), "us": round(graph_us(ours(cfg), calls), 3), "rel_l2": err})
                except Exception as e:  # noqa: BLE001
                    rows.append({"cfg": list(cfg), "error": f"{type(e).__name__}: {str(e)[:200]}"})
            ok = sorted((r for r in rows if "us" in r), key=lambda r: r["us"])
            best = ok[0]
            winners[f"{n},{k},{int(fp8)}"] = best["cfg"]
            res.put(["gemm"], winners)
            d_us = next((r["us"] for r in ok if tuple(r["cfg"]) == tuple(default)), None)
            print(f"{name}: vLLM kernels {base_us:.2f} us, default tile {d_us} us, best {tuple(best['cfg'])} "
                  f"{best['us']:.2f} us ({len(ok)} candidates)", flush=True)
            return {"vllm_us": round(base_us, 3), "default_us": d_us, "best": best, "top": ok[:8],
                    "failed": [r for r in rows if "error" in r]}

        guarded(res, ["sweep", name], sweep)

    extra = {s for s in args.extra.split(",") if s}
    if "attn" in extra:
        guarded(res, ["attn_sweep"], lambda: sweep_attn(graph_us, res, dev))
    if "group" in extra:
        guarded(res, ["group_sweep"], lambda: sweep_group(graph_us, res, dev))
    if "prefix_attn" in extra:
        guarded(res, ["prefix_attn_sweep"], lambda: sweep_prefix_attn(graph_us, res, dev))
    if args.check_lane:
        guarded(res, ["lane"], lambda: check_lane(args, res))
    if args.check_lane2:
        guarded(res, ["lane2"], lambda: check_lane2(args))
    print(f"done in {time.time() - t0:.0f} s; winners in {args.out}", flush=True)


def sweep_attn(graph_us, res, dev) -> dict:
    """vit_attention's configs against FlashAttention-2 (fa_version=2, as the Triton SigLIP path calls it), 27 calls
    per graph on one qkv (it is in L2 in the lane too); a config counts if within 1e-2 rel L2 of FA2's output."""
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    from pi05_vllm.ops import vit_kernels as vk

    n_img, seq, heads, hd, calls = 2, 256, 16, 72, 27
    d, rows = heads * hd, n_img * seq
    torch.manual_seed(3)
    qkv = (torch.randn(rows, 3 * d, device=dev) * 1.5).to(torch.bfloat16)
    scale = hd**-0.5
    cu = torch.arange(0, (n_img + 1) * seq, seq, dtype=torch.int32, device=dev)
    out = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=dev)
    qv, kv, vv = (qkv[:, i * d:(i + 1) * d].view(rows, heads, hd) for i in range(3))

    def fa2():
        for _ in range(calls):
            flash_attn_varlen_func(qv, kv, vv, max_seqlen_q=seq, cu_seqlens_q=cu, max_seqlen_k=seq, cu_seqlens_k=cu,
                                   softmax_scale=scale, causal=False, out=out, fa_version=2)

    fa_us = graph_us(fa2, calls)
    fa2()
    ref = out.view(rows, d).float().clone()
    rows_ = []
    for cfg in vk.VIT_ATTN_CONFIGS:
        try:
            o = vk.vit_attention(qkv, n_img, seq, heads, hd, scale, cfg=cfg).float()
            err = float((o - ref).norm() / ref.norm())

            def fn(cfg=cfg):
                for _ in range(calls):
                    vk.vit_attention(qkv, n_img, seq, heads, hd, scale, out=out.view(rows, d), cfg=cfg)

            rows_.append({"cfg": list(cfg), "us": round(graph_us(fn, calls), 3), "rel_l2_fa2": err})
        except Exception as e:  # noqa: BLE001
            rows_.append({"cfg": list(cfg), "error": f"{type(e).__name__}: {str(e)[:200]}"})
    ok = sorted((r for r in rows_ if "us" in r and r["rel_l2_fa2"] < 1e-2), key=lambda r: r["us"])
    if ok:
        res.put(["attn"], ok[0]["cfg"])
    print(f"attn: FA2 {fa_us:.2f} us, ours best {ok[0] if ok else None}", flush=True)
    return {"fa2_us": round(fa_us, 3), "best": ok[0] if ok else None, "rows": rows_}


def sweep_group(graph_us, res, dev) -> dict:
    """kernels=group's two GEMMs at the SigLIP MLP shapes (512 rows, 27 distinct fp8 weights per graph): fc1 with the
    quantising epilogue over every vit_configs() tile widened or narrowed to block_n = GROUP, fc2 with group scales
    over the tiles whose block_k divides GROUP; then the best pair against the per-token pair (tuned fc1,
    token_quant, tuned fc2). Candidates must stay within 1e-2 rel L2 of the default tile's output."""
    import torch

    from pi05_vllm.ops import vit_kernels as vk

    g, m, d, f, calls = vk.GROUP, 512, 1152, 4304, 27
    torch.manual_seed(9)

    def qrows(w):
        s = torch.clamp(w.float().abs().amax(1) / 448.0, min=1e-12)
        return (w.float() / s[:, None]).to(torch.float8_e4m3fn), s

    x = torch.randn(m, d, device=dev).to(torch.bfloat16)
    xq, xs = vk.token_quant(x)
    w1 = [qrows((torch.randn(f, d, device=dev) * d**-0.5).to(torch.bfloat16)) for _ in range(calls)]
    w2 = [qrows((torch.randn(d, f, device=dev) * f**-0.5).to(torch.bfloat16)) for _ in range(calls)]
    b1 = (torch.randn(f, device=dev) * 0.1).to(torch.bfloat16)
    b2 = (torch.randn(d, device=dev) * 0.1).to(torch.bfloat16)
    h = torch.randn(m, d, device=dev).to(torch.bfloat16)
    xs = xs.view(-1)

    def token_pair():
        for (a1, s1), (a2, s2) in zip(w1, w2):
            mid = vk.vit_gemm(xq, a1, a_scale=xs, w_scale=s1, bias=b1, gelu=True)
            mq, ms = vk.token_quant(mid)
            vk.vit_gemm(mq, a2, a_scale=ms.view(-1), w_scale=s2, bias=b2, residual=h, out=h)

    token_us = graph_us(token_pair, calls)

    def fc1(cfg):
        return vk.vit_gemm(xq, w1[0][0], a_scale=xs, w_scale=w1[0][1], bias=b1, gelu=True, quant_out=g, cfg=cfg)

    def deq(codes, sc):
        return codes.float() * sc.repeat_interleave(g, 1)[:, : codes.shape[1]]

    d1 = vk.vit_config(f, d, True, quant_out=g)
    ref1 = deq(*fc1(d1))
    c1 = list(dict.fromkeys([d1] + [c._replace(block_n=g) for c in vk.vit_configs(f, d, True, m)]))
    rows1 = []
    for cfg in c1:
        try:
            err = float((deq(*fc1(cfg)) - ref1).norm() / ref1.norm())
            if err > 1e-2:
                rows1.append({"cfg": list(cfg), "error": f"rel L2 {err:.3g} vs the default tile"})
                continue

            def fn(cfg=cfg):
                for a1, s1 in w1:
                    vk.vit_gemm(xq, a1, a_scale=xs, w_scale=s1, bias=b1, gelu=True, quant_out=g, cfg=cfg)

            rows1.append({"cfg": list(cfg), "us": round(graph_us(fn, calls), 3), "rel_l2": err})
        except Exception as e:  # noqa: BLE001
            rows1.append({"cfg": list(cfg), "error": f"{type(e).__name__}: {str(e)[:200]}"})
    ok1 = sorted((r for r in rows1 if "us" in r), key=lambda r: r["us"])
    best1 = vk.VitGemmConfig(*ok1[0]["cfg"])

    mq0, ms0 = fc1(d1)
    hs = h.clone()

    def fc2(cfg):
        o = hs.clone()
        vk.vit_gemm(mq0, w2[0][0], a_scale=ms0, w_scale=w2[0][1], bias=b2, residual=o, out=o, a_group=g, cfg=cfg)
        return o.float()

    d2 = vk.vit_config(d, f, True, group=g)
    ref2 = fc2(d2)
    c2 = list(dict.fromkeys([d2] + [c for c in vk.vit_configs(d, f, True, m) if g % c.block_k == 0]))
    rows2 = []
    for cfg in c2:
        try:
            err = float((fc2(cfg) - ref2).norm() / ref2.norm())
            if err > 1e-2:
                rows2.append({"cfg": list(cfg), "error": f"rel L2 {err:.3g} vs the default tile"})
                continue

            def fn(cfg=cfg):
                for a2, s2 in w2:
                    vk.vit_gemm(mq0, a2, a_scale=ms0, w_scale=s2, bias=b2, residual=h, out=h, a_group=g, cfg=cfg)

            rows2.append({"cfg": list(cfg), "us": round(graph_us(fn, calls), 3), "rel_l2": err})
        except Exception as e:  # noqa: BLE001
            rows2.append({"cfg": list(cfg), "error": f"{type(e).__name__}: {str(e)[:200]}"})
    ok2 = sorted((r for r in rows2 if "us" in r), key=lambda r: r["us"])
    best2 = vk.VitGemmConfig(*ok2[0]["cfg"])

    def group_pair():
        for (a1, s1), (a2, s2) in zip(w1, w2):
            mq, ms = vk.vit_gemm(xq, a1, a_scale=xs, w_scale=s1, bias=b1, gelu=True, quant_out=g, cfg=best1)
            vk.vit_gemm(mq, a2, a_scale=ms, w_scale=s2, bias=b2, residual=h, out=h, a_group=g, cfg=best2)

    group_us = graph_us(group_pair, calls)
    res.put(["group"], {f"{f},{d},out": list(best1), f"{d},{f},in": list(best2)})
    print(f"group: per-token pair {token_us:.2f} us/layer, group pair {group_us:.2f} us/layer "
          f"(fc1 {tuple(best1)} {ok1[0]['us']:.2f}, fc2 {tuple(best2)} {ok2[0]['us']:.2f})", flush=True)
    return {"token_pair_us": round(token_us, 3), "group_pair_us": round(group_us, 3), "fc1": ok1[:8],
            "fc2": ok2[:8], "failed": [r for r in rows1 + rows2 if "error" in r]}


def check_lane(args, res) -> dict:
    """Image tokens and vision-stage time of the fast lane with vLLM's SigLIP modules and with the Triton SigLIP."""
    import torch

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.samples import client_side, droid_frames

    vk.load_tuned_vit(args.out)
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    frames = droid_frames()[: args.frames]
    lossless = Pi05FastPath.from_llm(llm)
    out = {}
    for name, spec in (("lossless", None), ("spec", args.spec)):
        cfg = LossyConfig.parse(spec) if spec else None
        lane = lossless if cfg is None or cfg.lossless else Pi05FastPath.from_llm(llm, lossy=cfg)
        policy = FastDroidPolicy(lane, codec)
        errs, times = [], {}
        for i, fr in enumerate(frames):
            imgs, ids = policy.prepare(client_side(fr))
            lane.capture(len(ids))
            lane.infer(imgs, ids)  # stages the frame
            toks = {}
            for mode in (False, True):
                lane.vit_triton = mode
                lane._ensure_weights()
                with torch.inference_mode(), lane._kernels():
                    lane.d_in.copy_(lane.h_in)
                    toks[mode] = (lane._vit_triton(lane.pixels) if mode else
                                  lane.model._encode_images(lane.pixels)).float()
                if i == 0:  # the vision stage graph, both ways
                    tb = lane.bucket(len(ids))
                    with torch.inference_mode():
                        hs = torch.empty(lane.n_img + tb, lane.prefix.config.hidden_size, dtype=torch.bfloat16,
                                         device=lane.device)
                        g = lane._capture(lambda: hs.copy_(lane._embed(tb)))
                    for _ in range(3):
                        g.replay()
                    torch.cuda.synchronize()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(50):
                        g.replay()
                    b.record()
                    b.synchronize()
                    times["triton" if mode else "vllm"] = round(a.elapsed_time(b) / 50, 4)
                    del g
            errs.append(float((toks[True] - toks[False]).norm() / toks[False].norm()))
        lane.vit_triton = False
        out[name] = {"spec": cfg.label() if cfg else "lossless", "image_tokens_rel_l2": errs,
                     "rel_l2_max": max(errs), "vision_stage_ms": times}
        print(f"lane {name}: image tokens rel L2 max {max(errs):.4g}, vision stage {times}", flush=True)
    return out


def sweep_prefix_attn(graph_us, res, dev) -> dict:
    """PrefixAttention's triton backend (ops/expert_attn kernel; rows = token x 8 heads, one K/V head of 256) over
    dense_attn.prefix_attn_configs() against the fa2 backend, 16 calls per graph at 576 tokens with P = 560 valid, PDL
    on as in the lane. A config counts if its valid rows are no further from prefix_attention_reference than FA2's
    (x1.1 + 1e-4); the fastest goes to "prefix_attn" with FA2's time."""
    import torch

    from pi05_vllm.ops.dense_attn import PrefixAttention, prefix_attention_reference, prefix_attn_configs

    t, p, heads, d, calls = 576, 560, 8, 256, 16
    torch.manual_seed(5)
    q = torch.randn(t, heads * d, device=dev).to(torch.bfloat16)
    kv = torch.randn(t, 2 * d, device=dev).to(torch.bfloat16)
    seqlen = torch.tensor([p], dtype=torch.int32, device=dev)
    ref = prefix_attention_reference(q, kv, p, heads, d).float()[:p]

    def run(att):
        def fn():
            for _ in range(calls):
                att(q, kv, seqlen)
        return fn

    def err(att):
        return float((att(q, kv, seqlen).float()[:p] - ref).norm() / ref.norm())

    fa = PrefixAttention(max_tokens=t, num_heads=heads, head_dim=d, device=dev, backend="fa2")
    fa.set_prefix_len(seqlen)
    fa_us, e_fa = graph_us(run(fa), calls), err(fa)
    rows = []
    for cfg, bal in prefix_attn_configs(d):
        try:
            att = PrefixAttention(max_tokens=t, num_heads=heads, head_dim=d, device=dev, backend="triton", config=cfg,
                                  pdl=True, balanced=bal)
            e = err(att)
            if e > 1.1 * e_fa + 1e-4:
                rows.append({"cfg": list(cfg), "balanced": bal, "error": f"rel L2 {e:.3g} (FA2 {e_fa:.3g})"})
                continue
            rows.append({"cfg": list(cfg), "balanced": bal, "us": round(graph_us(run(att), calls), 3), "rel_l2": e})
        except Exception as ex:  # noqa: BLE001
            rows.append({"cfg": list(cfg), "balanced": bal, "error": f"{type(ex).__name__}: {str(ex)[:200]}"})
    ok = sorted((r for r in rows if "us" in r), key=lambda r: r["us"])
    if ok:
        res.put(["prefix_attn"], {"config": ok[0]["cfg"], "balanced": ok[0]["balanced"], "us": ok[0]["us"],
                                  "fa2_us": round(fa_us, 3)})
    print(f"prefix attention: FA2 {fa_us:.2f} us (rel L2 {e_fa:.3g}), triton best {ok[0] if ok else None}", flush=True)
    return {"fa2_us": round(fa_us, 3), "fa2_rel_l2": e_fa, "top": ok[:10],
            "failed": [r for r in rows if "error" in r]}


def check_prefix_attn(args, lane, policy, frames) -> dict:
    """The --spec lane's prefix stage graph (profile_stages) with the fa2 backend and with the tuned triton backend,
    and per frame the rel L2 between the two backends' K/V stashes over the valid slots of all layers."""
    import json

    import torch

    from pi05_vllm.ops.dense_attn import PrefixAttention
    from pi05_vllm.ops.expert_attn import AttnConfig
    from pi05_vllm.ops.rope_stash import get_stash
    from pi05_vllm.samples import client_side

    t = json.loads(pathlib.Path(args.out).read_text()).get("prefix_attn")
    if not t:
        return {"error": "no prefix_attn winner"}
    orig = lane.attn
    tri = PrefixAttention(max_tokens=lane.max_tokens, num_heads=lane.num_heads, head_dim=lane.head_dim,
                          device=lane.device, backend="triton", config=AttnConfig(*t["config"]), pdl=lane.pdl,
                          balanced=bool(t["balanced"]))
    out = {"config": t["config"], "balanced": t["balanced"]}
    errs = []
    try:
        for i, fr in enumerate(frames):
            imgs, ids = policy.prepare(client_side(fr))
            lane.capture(len(ids))
            lane.infer(imgs, ids)
            tb = lane.bucket(len(ids))
            st = {}
            for name, att in (("fa2", orig), ("triton", tri)):
                lane.attn = att
                if i == 0:
                    out[f"{name}_stages_ms"] = lane.profile_stages(len(ids), iters=100)
                with torch.inference_mode(), lane._kernels():
                    lane.d_in.copy_(lane.h_in)
                    lane._prefix_layers(lane._embed(tb), tb)
                torch.cuda.synchronize()
                p = int(lane.slot_len.item())
                st[name] = get_stash(lane.stash_key)[:, :p].float()  # [layers, slots, K | V]
            errs.append(float((st["triton"] - st["fa2"]).norm() / st["fa2"].norm()))
    finally:
        lane.attn = orig
    out.update(stash_rel_l2=errs, stash_rel_l2_max=max(errs),
               prefix_ms={"fa2": out["fa2_stages_ms"]["prefix"], "triton": out["triton_stages_ms"]["prefix"]})
    print(f"prefix attention in the lane: prefix stage {out['prefix_ms']} ms, stash rel L2 max {max(errs):.4g}",
          flush=True)
    return out


def check_lane2(args) -> dict:
    """The --spec lane with FlashAttention-2 (reference) and with PI05_VIT_ATTN, and the --group-spec lane
    (kernels=group) both ways: image tokens' rel L2 to the reference per frame, and the vision stage's graph time."""
    import torch

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.samples import client_side, droid_frames

    vk.load_tuned_vit(args.out)
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    frames = droid_frames()[: args.frames]
    lanes, toks, out = {}, {}, {}
    variants = (("fa2", args.spec, False), ("attn", args.spec, True), ("group_fa2", args.group_spec, False),
                ("group_attn", args.group_spec, True))
    for name, spec, attn in variants:
        if spec not in lanes:
            lanes[spec] = Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(spec))
        lane = lanes[spec]
        lane.vit_triton, lane.vit_attn = True, attn
        policy = FastDroidPolicy(lane, codec)
        toks[name], t_ms = [], None
        for i, fr in enumerate(frames):
            imgs, ids = policy.prepare(client_side(fr))
            lane.capture(len(ids))
            lane.infer(imgs, ids)  # stages the frame
            lane._ensure_weights()
            with torch.inference_mode(), lane._kernels():
                lane.d_in.copy_(lane.h_in)
                toks[name].append(lane._vit_triton(lane.pixels).float())
            if i == 0:
                tb = lane.bucket(len(ids))
                with torch.inference_mode():
                    hs = torch.empty(lane.n_img + tb, lane.prefix.config.hidden_size, dtype=torch.bfloat16,
                                     device=lane.device)
                    g = lane._capture(lambda: hs.copy_(lane._embed(tb)))
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                ts = []
                for _ in range(5):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(20):
                        g.replay()
                    b.record()
                    b.synchronize()
                    ts.append(a.elapsed_time(b) / 20)
                t_ms = round(sorted(ts)[2], 4)
                del g
        errs = [float((t - r).norm() / r.norm()) for t, r in zip(toks[name], toks["fa2"])]
        out[name] = {"spec": spec, "vit_attn": attn, "vision_stage_ms": t_ms, "image_tokens_rel_l2": errs,
                     "rel_l2_max": max(errs)}
        print(f"lane2 {name}: vision stage {t_ms} ms, image tokens rel L2 max {max(errs):.4g} to {variants[0][0]}",
              flush=True)
    for lane in lanes.values():
        lane.vit_attn = False
    lane = lanes[args.spec]
    try:
        out["prefix_attn"] = check_prefix_attn(args, lane, FastDroidPolicy(lane, codec), frames)
    except Exception as e:  # noqa: BLE001
        import traceback

        out["prefix_attn"] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1500:]}
    return out


if __name__ == "__main__":
    main()
