#!/usr/bin/env python
"""One action-expert denoise step (18 layers, the production kernel sequence) in a CUDA graph, per variant.

Distinct weights per layer: 623 MB per step, far beyond the 128 MB L2, as in the real loop.
  base       production default before this experiment (skinny GEMMs, fused norm, Triton attention, vLLM GeluAndMul)
  gelu       gate_up GEMM + GeluAndMul fused in the skinny kernel
  pdl        programmatic dependent launch on every Triton kernel of the step
  +prefetch  with PDL: bulk L2 prefetch of the GEMM's weight rows before griddepcontrol.wait
  side<N>    side-stream L2 prefetch of layer i+1's weights (N CTAs) while layer i runs (pi05_vllm.ops.l2_prefetch)
  epi        norms, gated residuals and RoPE inside the GEMMs (ops/skinny_gemm.skinny_fused): 5 kernels per layer;
             combines with pdl, prefetch, side<N> (gelu implied)
  w8 / w4    with epi: the MLP weights as E4M3 with row scales / int4 with group-128 scales (Phase 5 weight-only
             kernels; RTN codes of the same random weights)
PDL variants must be bit-identical to their non-PDL counterpart; gelu is compared to base, epi variants to the gelu
variant with the same options (only the norms' sum-of-squares order differs), and every fused kernel to its unfused
kernel pair on the same inputs (--check-epilogues).

  scripts/gpu_run.sh python bench/microbench_step.py [--tune-gelu] [--out results/step.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="base,gelu,pdl,gelu+pdl,gelu+pdl+prefetch,side64")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--tune-gelu", action="store_true", help="sweep fused gate_up+GELU tile configs first")
    p.add_argument("--check-epilogues", action="store_true", help="fused kernels against their unfused pairs")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C.gelu_tanh_and_mul)

    from bench.microbench_gemm import graph_time_us
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops.expert_attn import TritonExpertAttention
    from pi05_vllm.ops.fused_adarms import gated_res_adarms
    from pi05_vllm.ops.l2_prefetch import l2_prefetch
    from pi05_vllm.fastpath import graph_node_counts
    from pi05_vllm.ops.rope_stash import register_stash, rope_cos_sin, rope_stash

    dev = torch.device("cuda")
    torch.manual_seed(0)
    res: dict[str, object] = {}

    if args.tune_gelu:
        copies = [(torch.randn(8192, 1024, device=dev) * 0.02).to(torch.bfloat16) for _ in range(26)]  # 436 MB
        xg = torch.randn(15, 1024, device=dev).to(torch.bfloat16)
        sweep = []
        for bn, bk, nw, ns in itertools.product((16, 32), (32, 64, 128), (2, 4, 8), (2, 3, 4, 5)):
            if (2 * bn + 16) * bk * 2 * ns > 96 * 1024:
                continue
            cfg = sg.SkinnyConfig(bn, bk, 1, nw, ns)
            try:
                t = graph_time_us(lambda w, cfg=cfg: sg.skinny_gemm(xg, w, cfg, gelu_mul=True), copies, iters=10)
            except Exception as e:  # noqa: BLE001  (resource limits for some tiles)
                print("skip", cfg, type(e).__name__)
                continue
            sweep.append((t, cfg))
        sweep.sort()
        unfused = graph_time_us(lambda w: sg.linear_m16(xg, w), copies, iters=10)
        res["gelu_tune_top5_us"] = [(round(t, 2), list(c)) for t, c in sweep[:5]]
        res["gate_up_unfused_gemm_us"] = round(unfused, 2)
        print(json.dumps({k: res[k] for k in ("gelu_tune_top5_us", "gate_up_unfused_gemm_us")}), flush=True)
        sg.TUNED_GELU[(4096, 1024)] = sweep[0][1]
        del copies

    L, W, H, slots, eps = 18, 1024, 15, 1040, 1e-6
    shapes = [(2560, 1024), (1024, 2048), (8192, 1024), (1024, 4096)]
    sizes = [n * k for n, k in shapes]
    flats, layers = [], []
    for _ in range(L):
        flat = (torch.randn(sum(sizes), device=dev) * 0.02).to(torch.bfloat16)
        views, off = [], 0
        for (n, k), sz in zip(shapes, sizes):
            views.append(flat[off : off + sz].view(n, k))
            off += sz
        flats.append(flat)
        layers.append(views)
    stash = (torch.randn(L, slots, 512, device=dev) * 0.5).to(torch.bfloat16)
    register_stash("bench", stash)
    cos, sin = (t.to(dev) for t in rope_cos_sin(slots, 256))
    attn = {
        pdl: TritonExpertAttention(num_slots=slots, horizon=H, num_heads=8, head_dim=256, device=dev, pdl=pdl)
        for pdl in (False, True)
    }
    p_dev = torch.tensor([575], dtype=torch.int32, device=dev)
    for a in attn.values():
        a.set_prefix_len(p_dev)
    positions = (torch.arange(H, device=dev) + 575).long()
    vec = (torch.randn(3, W, device=dev) * 0.1).to(torch.bfloat16)
    x0 = torch.randn(H, W, device=dev).to(torch.bfloat16)
    side = torch.cuda.Stream()
    perm = sg.qkv_rope_permutation(8, 256, 16).to(dev)
    qkv_perm = [views[0].index_select(0, perm) for views in layers]
    cfg_qkv, cfg_o = sg.fused_config(2560, 1024), sg.fused_config(1024, 2048)
    cfg_gu, cfg_down = sg.fused_config(4096, 1024, gelu_mul=True), sg.fused_config(1024, 4096)

    qmlp: dict[str, list] = {}

    def mlp_weights(wq: str | None):
        """[(gate_up, down)] per layer: bf16 views, or packed SkinnyWeights of their RTN codes (built once)."""
        if wq is None:
            return [(v[2], v[3]) for v in layers]
        if wq not in qmlp:
            from pi05_vllm.ops.quant_linear import SkinnyWeight
            from pi05_vllm.quant_formats import encode

            fmt = {"w8": "fp8_channel", "w4": "int4_g128"}[wq]
            qmlp[wq] = [tuple(SkinnyWeight.from_codes(*encode(w, fmt), fmt, dev) for w in (v[2], v[3]))
                        for v in layers]
        return qmlp[wq]

    def step_epi(pdl: bool, prefetch: bool, side_ctas: int, wq: str | None = None):
        mm = dict(pdl=pdl, prefetch=prefetch)
        h, x = gated_res_adarms(x0, None, None, vec[0], vec[1], eps, pdl=pdl)
        main = torch.cuda.current_stream()
        norm = (vec[0], vec[1], eps)
        mlps = mlp_weights(wq)
        for i, ((_, wo, _, _), (wgu, wd)) in enumerate(zip(layers, mlps)):
            if side_ctas and i + 1 < L:
                ev = torch.cuda.Event()
                ev.record(main)
                side.wait_event(ev)
                nxt = [w if isinstance(w, torch.Tensor) else w.data for w in mlps[i + 1]]
                with torch.cuda.stream(side):
                    l2_prefetch([qkv_perm[i + 1], layers[i + 1][1], *nxt], side_ctas)
            rope = dict(positions=positions, cos=cos, sin=sin, slot_offset=p_dev, kv=stash[i], num_q_heads=8,
                        head_dim=256)
            if i == 0:
                q = sg.skinny_fused(x, qkv_perm[i], cfg_qkv, rope=rope, **mm)
            else:
                q = sg.skinny_fused(h, qkv_perm[i], cfg_qkv, norm=norm, rope=rope, **mm)
            sg.skinny_fused(attn[pdl](q, stash[i]), wo, cfg_o, gate=vec[2], residual=h, out=h, **mm)
            act = sg.skinny_fused(h, wgu, cfg_gu, norm=norm, gelu_mul=True, **mm)
            if i < L - 1:
                sg.skinny_fused(act, wd, cfg_down, gate=vec[2], residual=h, out=h, **mm)
            else:
                y = sg.linear_m16(act, wd, **mm) if wq is None else sg.skinny_fused(act, wd, cfg_down, **mm)
                _, x = gated_res_adarms(h, y, vec[2], vec[0], vec[1], eps, store_h=False, pdl=pdl)
        if side_ctas:
            main.wait_stream(side)
        return x

    if args.check_epilogues:
        res["epilogue_checks"] = check_epilogues(sg, layers[1], qkv_perm[1], stash, positions, cos, sin, p_dev, vec,
                                                 eps, (cfg_qkv, cfg_o, cfg_gu, cfg_down))
        print(json.dumps(res["epilogue_checks"]), flush=True)

    def step(gelu: bool, pdl: bool, prefetch: bool, side_ctas: int):
        mm = dict(pdl=pdl, prefetch=prefetch)
        h, x = gated_res_adarms(x0, None, None, vec[0], vec[1], eps, pdl=pdl)
        main = torch.cuda.current_stream()
        for i, (wqkv, wo, wgu, wd) in enumerate(layers):
            if side_ctas and i + 1 < L:
                ev = torch.cuda.Event()
                ev.record(main)
                side.wait_event(ev)
                with torch.cuda.stream(side):
                    l2_prefetch(layers[i + 1], side_ctas)
            qkv = sg.linear_m16(x, wqkv, **mm)
            q, _ = rope_stash(qkv, positions, cos, sin, "bench", i, 8, 256, slot_offset=p_dev, pdl=pdl)
            o = sg.linear_m16(attn[pdl](q, stash[i]), wo, **mm)
            h, x = gated_res_adarms(h, o, vec[2], vec[0], vec[1], eps, pdl=pdl)
            if gelu:
                act = sg.gelu_and_mul_m16(x, wgu, **mm)
            else:
                gu = sg.linear_m16(x, wgu, **mm)
                act = torch.empty(H, gu.shape[1] // 2, dtype=gu.dtype, device=dev)
                torch.ops._C.gelu_tanh_and_mul(act, gu)
            y = sg.linear_m16(act, wd, **mm)
            h, x = gated_res_adarms(h, y, vec[2], vec[0], vec[1], eps, store_h=i < L - 1, pdl=pdl)
        if side_ctas:
            main.wait_stream(side)
        return x

    def run(variant: str) -> tuple[float, torch.Tensor]:
        parts = set(variant.split("+"))
        side_ctas = next((int(x[4:]) for x in parts if x.startswith("side")), 0)
        kw = dict(gelu="gelu" in parts, pdl="pdl" in parts, prefetch="prefetch" in parts, side_ctas=side_ctas)
        fn = step
        if "epi" in parts:
            kw.pop("gelu")
            kw["wq"] = next((x for x in parts if x in ("w8", "w4")), None)
            fn = step_epi
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn(**kw)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            out = fn(**kw)
        g.instantiate()
        nodes[variant] = graph_node_counts(g)
        g.replay()
        torch.cuda.synchronize()
        result = out.clone()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(args.iters):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / args.iters, result

    outs, times, nodes, errors = {}, {}, {}, {}
    for v in args.variants.split(","):
        try:
            times[v], outs[v] = run(v)
        except Exception as e:  # noqa: BLE001  (one broken variant must not cost the others)
            errors[v] = f"{type(e).__name__}: {e}"
            print(f"{v:>22}: FAILED {errors[v]}", flush=True)
            continue
        print(f"{v:>22}: {times[v] * 1e3:7.1f} us/step  {nodes[v]}", flush=True)
    res["errors"] = errors
    res["us_per_step"] = {v: round(t * 1e3, 1) for v, t in times.items()}
    res["graph_nodes"] = nodes
    res["dram_floor_us_per_step"] = round(sum(f.numel() * 2 for f in flats) / 1.792e12 * 1e6, 1)
    checks = {}
    for v, o in outs.items():
        parts = v.split("+")
        if "w8" in parts or "w4" in parts:  # other weights: timing only (exactness: bench/quant_kernels_check.py)
            continue
        if "epi" in parts:  # same options without epi; ulp-level differences allowed
            ref_v = "+".join(["gelu"] + [x for x in parts if x != "epi"])
            if ref_v in outs:
                d = (o.float() - outs[ref_v].float()).abs()
                checks[f"{v} vs {ref_v}"] = {"max_abs": round(d.max().item(), 5),
                                             "frac_diff": round((d > 0).float().mean().item(), 5),
                                             "ref_max": round(outs[ref_v].float().abs().max().item(), 3)}
            continue
        ref_v = "gelu" if "gelu" in parts else "base"  # options that must not change a single bit
        if v != ref_v and ref_v in outs:
            checks[f"{v} vs {ref_v}"] = (o == outs[ref_v]).all().item()
    if "base" in outs and "gelu" in outs:
        d = (outs["gelu"].float() - outs["base"].float()).abs()
        checks["gelu vs base max_abs"] = round(d.max().item(), 5)
        checks["gelu vs base bitexact"] = bool((d == 0).all().item())
    res["bitexact"] = checks
    print(json.dumps(res, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


def check_epilogues(sg, views, qkv_perm, stash, positions, cos, sin, p_dev, vec, eps, cfgs) -> dict:
    """Each fused kernel against the unfused kernels it replaces, on the same bf16 inputs: exact except the rows
    whose rsqrt(mean(h^2) + eps) lands on a different float (the sum of squares is accumulated in another order)."""
    from pi05_vllm.ops.fused_adarms import gated_res_adarms
    from pi05_vllm.ops.rope_stash import rope_stash

    wqkv, wo, wgu, wd = views
    cfg_qkv, cfg_o, cfg_gu, _ = cfgs
    dev, H = stash.device, positions.shape[0]
    g = torch.Generator(device=dev).manual_seed(1)
    out = {}

    def diff(a, b):
        d = (a.float() - b.float()).abs()
        rows = int((d.amax(dim=-1) > 0).sum().item()) if d.dim() == 2 else None
        return {"bitexact": bool((d == 0).all().item()), "max_abs": round(d.max().item(), 6), "rows_differ": rows}

    for trial, scale in enumerate((1.0, 3.0, 30.0)):
        h = (torch.randn(H, 1024, device=dev, generator=g) * scale).to(torch.bfloat16)
        _, x = gated_res_adarms(h, None, None, vec[0], vec[1], eps)
        kv = stash[1]
        before = kv.clone()
        q_ref, _ = rope_stash(sg.linear_m16(x, wqkv), positions, cos, sin, "bench", 1, 8, 256, slot_offset=p_dev)
        kv_ref = kv.clone()
        kv.copy_(before)
        q = sg.skinny_fused(h, qkv_perm, cfg_qkv, norm=(vec[0], vec[1], eps),
                            rope=dict(positions=positions, cos=cos, sin=sin, slot_offset=p_dev, kv=kv, num_q_heads=8,
                                      head_dim=256))
        out[f"qkv_norm_rope s{scale:g}"] = {"q": diff(q, q_ref), "kv": diff(kv, kv_ref)}
        q0 = sg.skinny_fused(x, qkv_perm, cfg_qkv, rope=dict(positions=positions, cos=cos, sin=sin, slot_offset=p_dev,
                                                               kv=kv, num_q_heads=8, head_dim=256))
        out[f"qkv_rope (no norm) s{scale:g}"] = {"q": diff(q0, q_ref), "kv": diff(kv, kv_ref)}
        o_in = (torch.randn(H, 2048, device=dev, generator=g)).to(torch.bfloat16)
        h_ref, _ = gated_res_adarms(h, sg.linear_m16(o_in, wo), vec[2], vec[0], vec[1], eps)
        h2 = h.clone()
        sg.skinny_fused(o_in, wo, cfg_o, gate=vec[2], residual=h2, out=h2)
        out[f"o_gated_res s{scale:g}"] = diff(h2, h_ref)
        act = sg.skinny_fused(h, wgu, cfg_gu, norm=(vec[0], vec[1], eps), gelu_mul=True)
        out[f"gate_up_norm_gelu s{scale:g}"] = diff(act, sg.gelu_and_mul_m16(x, wgu))
    return out


if __name__ == "__main__":
    main()
