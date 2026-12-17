#!/usr/bin/env python
"""SigLIP's fp8 MLP on zero-padded operands (PI05_VIT_FC2_PAD, 2026-12-17): fc1's N and fc2's K padded 4304 -> 4352;
also fc2 in pieces of K (ops/vit_kernels.vit_gemm split + _vit_split_epilogue_kernel), which job a16 found slower.

  mlp      one SigLIP MLP block at 512 rows (LN2 + per-token fp8, fc1 + GELU, token_quant, fc2 + bias + residual in
           place), timed inside CUDA graphs with 27 layers' own weights (DRAM-streamed, as in the lane): the lane's
           path, the padded path without split, and the padded split path; the residual stream after one block
           compared bit for bit (padding alone should be exact) and against an fp32 reference. Also a sweep of fc2's
           split tiles (vit_configs x pieces).
  compare  two R1 candidate files (scripts/r1_sample.py): largest and mean |difference| of the robot actions.

  python bench/a16_probe.py mlp --out results/a16_probe.json
  python bench/a16_probe.py compare A.npz B.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def mlp(args) -> dict:
    import torch

    from bench._phase0_common import graph_time_us
    from pi05_vllm.ops import vit_kernels as vk

    torch.manual_seed(0)
    dev = "cuda"
    m, d, i, p, layers = args.rows, 1152, 4304, vk.FC2_PAD, 27
    fp8 = torch.float8_e4m3fn

    def codes(n, k):  # E4M3 weights with per-row scales, as the lane's VllmFp8Op stores them
        w = torch.randn(n, k, device=dev) * 0.02
        s = w.abs().amax(1).clamp_min(1e-8) / 448.0
        return (w / s[:, None]).to(fp8), s.float()

    L = []
    for _ in range(layers):
        w1, s1 = codes(i, d)
        w2, s2 = codes(d, i)
        b1 = (torch.randn(i, device=dev) * 0.02).bfloat16()
        b2 = (torch.randn(d, device=dev) * 0.02).bfloat16()
        lw = (1 + 0.1 * torch.randn(d, device=dev)).bfloat16()
        lb = (0.1 * torch.randn(d, device=dev)).bfloat16()
        w1p = torch.zeros(p, d, dtype=fp8, device=dev)
        w1p[:i] = w1
        s1p = torch.ones(p, device=dev)
        s1p[:i] = s1
        b1p = torch.zeros(p, dtype=torch.bfloat16, device=dev)
        b1p[:i] = b1
        w2p = torch.zeros(d, p, dtype=fp8, device=dev)
        w2p[:, :i] = w2
        L.append(dict(w1=w1, s1=s1, b1=b1, w2=w2, s2=s2, b2=b2, lw=lw, lb=lb, w1p=w1p, s1p=s1p, b1p=b1p, w2p=w2p))
    h0 = torch.randn(m, d, device=dev).bfloat16()
    split_cfg, pieces = vk.VitGemmConfig(128, 64, 128, 8, 8, 3), 2  # a12b's best split tile
    nosplit_cfg = vk.vit_config(d, p, True)  # the padded fc2's tuned tile

    def block(h, w, mode, cfg=None, split=None):
        xq, xs = vk.layer_norm(h, w["lw"], w["lb"], 1e-6, quant=True)
        if mode == "lane":
            mq, ms = vk.token_quant(vk.vit_gemm(xq, w["w1"], a_scale=xs, w_scale=w["s1"], bias=w["b1"], gelu=True))
            vk.vit_gemm(mq, w["w2"], a_scale=ms, w_scale=w["s2"], bias=w["b2"], residual=h, out=h)
            return h
        mq, ms = vk.token_quant(vk.vit_gemm(xq, w["w1p"], a_scale=xs, w_scale=w["s1p"], bias=w["b1p"], gelu=True))
        if mode == "pad":
            vk.vit_gemm(mq, w["w2p"], a_scale=ms, w_scale=w["s2"], bias=w["b2"], residual=h, out=h, cfg=nosplit_cfg)
        else:
            vk.vit_gemm(mq, w["w2p"], a_scale=ms, w_scale=w["s2"], bias=w["b2"], residual=h, out=h,
                        cfg=cfg or split_cfg, split=split or pieces)
        return h

    def reference(h, w):  # fp32 sums of the same quantised operands
        xq, xs = vk.layer_norm(h, w["lw"], w["lb"], 1e-6, quant=True)
        y = (xq.float() @ w["w1"].float().t()) * xs[:, None] * w["s1"][None, :] + w["b1"].float()
        mid = torch.nn.functional.gelu(y.bfloat16().float(), approximate="tanh").bfloat16()
        mq, ms = vk.token_quant(mid)
        y2 = (mq.float() @ w["w2"].float().t()) * ms[:, None] * w["s2"][None, :] + w["b2"].float()
        return (y2.bfloat16().float() + h.float()).bfloat16()

    out = {"rows": m, "pad_cfg": list(nosplit_cfg), "split_cfg": list(split_cfg), "pieces": pieces}
    res = {}
    for mode in ("lane", "pad", "split"):
        res[mode] = block(h0.clone(), L[0], mode)
    ref = reference(h0.clone(), L[0]).float()
    torch.cuda.synchronize()

    def cmp(a, b) -> dict:
        diff = (a.float() - b.float()).abs()
        return {"bit_equal": bool(torch.equal(a, b)), "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "frac_differ": float((diff > 0).float().mean())}

    out["check"] = {"pad_vs_lane": cmp(res["pad"], res["lane"]), "split_vs_lane": cmp(res["split"], res["lane"]),
                    "lane_vs_ref": cmp(res["lane"], ref.bfloat16()), "split_vs_ref": cmp(res["split"], ref.bfloat16())}
    hs = [h0.clone() for _ in range(layers)]
    t = {}
    for mode in ("lane", "pad", "split", "lane"):
        t[mode] = min(t.get(mode, 1e9), graph_time_us(lambda j, mode=mode: block(hs[j], L[j], mode), layers))
    out["block_us"] = t
    out["saving_ms_27_layers"] = (t["lane"] - t["split"]) * 27 / 1000

    # fc2 alone, per tile / pieces (DRAM-streamed weights), against the lane's unpadded fc2
    x = torch.randn(m, p, device=dev).bfloat16()
    x[:, i:] = 0
    mqs = [vk.token_quant(x)]
    lq = vk.token_quant(x[:, :i].contiguous())
    sweep = []
    lane_fc2 = graph_time_us(lambda j: vk.vit_gemm(lq[0], L[j]["w2"], a_scale=lq[1], w_scale=L[j]["s2"],
                                                   bias=L[j]["b2"], residual=hs[j], out=hs[j]), layers)
    for cfg in vk.vit_configs(d, p, True, m):
        for s in (1, 2, 4):
            if p % (s * cfg.block_k):
                continue
            try:
                us = graph_time_us(lambda j: vk.vit_gemm(mqs[0][0], L[j]["w2p"], a_scale=mqs[0][1], w_scale=L[j]["s2"],
                                                         bias=L[j]["b2"], residual=hs[j], out=hs[j], cfg=cfg,
                                                         split=s), layers)
            except Exception as e:  # noqa: BLE001 (resource limits of a tile)
                print("skip", cfg, s, type(e).__name__, str(e)[:120])
                continue
            sweep.append({"cfg": list(cfg), "pieces": s, "us": round(us, 2)})
    sweep.sort(key=lambda r: r["us"])
    out["fc2_lane_us"] = round(lane_fc2, 2)
    out["fc2_sweep_top"] = sweep[:8]
    out["fc2_sweep_n"] = len(sweep)
    return out


def compare(args) -> dict:
    import numpy as np

    a, b = np.load(args.a, allow_pickle=False), np.load(args.b, allow_pickle=False)
    ra, rb = a["robot"], b["robot"]
    assert ra.shape == rb.shape and (a["frame"] == b["frame"]).all(), (ra.shape, rb.shape)
    d = np.abs(ra.astype(np.float64) - rb.astype(np.float64))
    return {"a": str(a["label"]), "b": str(b["label"]), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "frac_differ": float((d > 0).mean()), "robot_abs_mean": float(np.abs(ra).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("mlp")
    p1.add_argument("--rows", type=int, default=512)
    p1.add_argument("--out", default=None)
    p2 = sub.add_parser("compare")
    p2.add_argument("a")
    p2.add_argument("b")
    p2.add_argument("--out", default=None)
    args = ap.parse_args()
    out = mlp(args) if args.cmd == "mlp" else compare(args)
    text = json.dumps(out, indent=1)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
