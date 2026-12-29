#!/usr/bin/env python
"""Can the prefix's MLP weights wait in L2 (2026-12-16)? At about 190 rows its FP8 GEMMs are limited by streaming weights
from DRAM, which is nearly idle while attention runs. (Outcome: no. The GEMMs take the same time from L2 as from DRAM,
so they are limited by arithmetic, and no setting below beats the plain lane; REPORT.md.) Measures (1) each GEMM with its weights already in L2 (one copy,
replayed) against streaming copies: the most a prefetch can gain; (2) the real lane with a side stream
that reads each layer's MLP weights while its attention runs, per CTA count and eviction policy, and with cuBLAS for
gate_up. Both are patched into the lane here; the engine has neither. Actions are compared
bit for bit with the plain lane on the same noise.
  python bench/prefix_prefetch.py --out results/prefix_prefetch.json   (after bench/kernel_flags.sh)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = "tokens=pool2,weights=q1v,kernels=best,depth=skip:1,schedule=euler1"


def resident(rows: int) -> dict:
    import torch

    from bench._phase0_common import graph_time_us, n_copies
    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.ops.w4a8 import lin4_codes, lin4_gemm, lin4_pack, lin4_quantize

    out = {}
    for name, (n, k) in {"gate_up": (32768, 2048), "down": (2048, 16384)}.items():
        nib, base, ws = lin4_quantize(torch.randn(n, k, device="cuda") * 0.01)
        codes, words = lin4_codes(nib, base), lin4_pack(nib)
        x = torch.randn(rows, k, device="cuda")
        xs = (x.abs().amax(1) / 448.0).float()
        xq = (x / xs[:, None]).to(torch.float8_e4m3fn)
        for where, c in (("l2", 1), ("dram", n_copies(n * k))):
            ops = [ql.CublasFp8Op(codes.view(torch.uint8).clone(), ws.clone(), torch.device("cuda")) for _ in range(c)]
            lin = [(words.clone(), base.clone(), ws.clone()) for _ in range(c if c == 1 else 2 * c)]
            for arm, fn, m in (("cutlass", lambda i: ql.VllmFp8Op.gemm_q(ops[i], xq, xs[:, None]), len(ops)),
                               ("cublas", lambda i: ql.CublasFp8Op.gemm_q(ops[i], xq, xs[:, None]), len(ops)),
                               ("lin4", lambda i: lin4_gemm(xq, xs, *lin[i]), len(lin))):
                out[f"{name}/{arm}/{where}"] = round(graph_time_us(fn, m, iters=20 if m > 1 else 200), 2)
            ops = []
            lin = []
            torch.cuda.empty_cache()
    return out


def patch(lane, ctas: int, policy: str, cublas: bool) -> None:
    """Fork a prefetch of layer i's MLP weights before its qkv projection (ctas > 0), join after the last layer; cuBLAS
    for gate_up."""
    import torch

    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.ops.l2_prefetch import l2_prefetch

    cls = type(lane)
    side = torch.cuda.Stream()
    mlps = {id(layer.self_attn.qkv_proj): layer.mlp for layer in lane.prefix.layers[: -1 - lane.lossy.skip_layers]}

    def linear(mod, x):
        if ctas and id(mod) in mlps:
            side.wait_stream(torch.cuda.current_stream())
            ws = []
            for m in (mlps[id(mod)].gate_up_proj, mlps[id(mod)].down_proj):
                op = getattr(m, "_pi05_kernel", None)
                ws.append((m.weight if op is None else op.w_t.t()).contiguous().view(torch.uint8))
            with torch.cuda.stream(side):
                l2_prefetch(ws, ctas, policy)
        return cls._prefix_linear(lane, mod, x)

    def layers(h, tb):
        cls._prefix_layers(lane, h, tb)
        if ctas:  # join (required to end a CUDA-graph capture; illegal if nothing forked)
            torch.cuda.current_stream().wait_stream(side)

    def gemm_q(op, xq, xs):
        if cublas and op.n >= 16384 and isinstance(op, ql.CublasFp8Op):
            return ql.CublasFp8Op.gemm_q(op, xq, xs)
        return cls._prefix_gemm_q(lane, op, xq, xs)

    lane._prefix_linear, lane._prefix_layers, lane._prefix_gemm_q = linear, layers, gemm_q


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results/prefix_prefetch.json"))
    p.add_argument("--iters", type=int, default=400)
    args = p.parse_args()
    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames

    res = {"resident_us": {}}
    with torch.inference_mode():
        res["resident_us"] = resident(192)
    print(json.dumps(res["resident_us"], indent=1), flush=True)

    ckpt = str(ROOT / "checkpoints/pi05_droid_vllm")
    llm = make_llm(ckpt)
    codec = Pi05DroidCodec(ckpt, llm.llm_engine.model_config.hf_config)
    lane = Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(SPEC))
    imgs, ids = FastDroidPolicy(lane, codec).prepare(client_side(droid_frames()[0]))
    tb = lane.bucket(len(ids))
    res["rows"] = lane.n_img + tb
    arms = [("plain", (0, "evict_last"), 0), ("cublas", (0, "evict_last"), 256)]
    arms += [(f"side{c}/{pol}", (c, pol), 0) for c in (16, 32, 64, 128) for pol in ("evict_last", "evict_normal")]
    arms += [(f"side{c}/evict_last/cublas", (c, "evict_last"), 256) for c in (32, 64)]
    arms += [("plain again", (0, "evict_last"), 0)]
    base, res["lane"] = None, {}
    for name, side, few in arms:
        patch(lane, *side, cublas=bool(few))
        lane.graphs.pop(tb, None)
        a = torch.as_tensor(lane.infer(imgs, ids, seed=0)).float().cpu().clone()
        st = lane.profile_stages(len(ids), iters=args.iters)
        base = a if base is None else base
        res["lane"][name] = {"prefix_ms": round(st["prefix"], 4), "total_ms": round(st["total"], 4),
                             "identical": bool(torch.equal(a, base)),
                             "rel": round(float((a - base).norm() / base.norm()), 6)}
        print(name, res["lane"][name], flush=True)
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
