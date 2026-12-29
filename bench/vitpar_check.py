#!/usr/bin/env python
"""Side-by-side SigLIP layers (lever vitpar=A:K, 2026-12-16): tiles, correctness and time of the grouped kernels.

1. Tile sweep: for groups of 2 and 3 layers, every vit_configs() candidate of ops/vit_kernels.vit_gemm_par at the lane's
   five GEMMs, in a CUDA graph of as many groups as the lane runs, with distinct weights per call (weights from DRAM,
   as in the lane). The reference time is the same number of layers one by one (vit_gemm, tuned tile).
2. Lane check per --specs entry: image tokens from the grouped Triton path against the same arithmetic on vLLM's SigLIP
   modules (_encode_merged) on DROID frames, and the vision stage's graph time.

Writes --out, and --tuned: the PI05_TUNED_VIT file plus the winners under "par".
  PI05_VIT_TRITON=1 PI05_VIT_ATTN=1 PI05_TUNED_VIT=results/tuned_vit3.json python bench/vitpar_check.py
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = "tokens=pool2,weights=q1v,kernels=best,depth=skip:1,schedule=euler1"
OPS = (("qkv", 3456, 1152, True), ("o", 1152, 1152, False), ("fc1", 4304, 1152, True), ("fc2", 1152, 4304, True),
       ("qkv_bf16", 3456, 1152, False))


def graph_us(body, reps: int = 30) -> float:
    """Time of one replay of body() captured in a CUDA graph, in us."""
    import torch

    body()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / reps


def sweep() -> dict:
    import torch

    from pi05_vllm.ops import vit_kernels as vk

    out, m = {}, 512
    for name, n, k, fp8 in OPS:
        layers = 24
        dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
        w = (torch.randn(layers, n, k, device="cuda") * (100.0 if fp8 else k**-0.5)).to(dt)
        bias = torch.zeros(layers, n, device="cuda", dtype=torch.bfloat16)
        ws = torch.full((layers, n), 1e-4, device="cuda")
        one = {}
        a1 = torch.randn(m, k, device="cuda").to(dt)
        s1 = torch.ones(m, device="cuda")
        res1 = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16) if name in ("o", "fc2") else None
        gelu = name == "fc1"

        def single():
            for i in range(layers):
                vk.vit_gemm(a1, w[i], bias=bias[i], a_scale=s1 if fp8 else None, w_scale=ws[i] if fp8 else None,
                            gelu=gelu, residual=res1)

        one = round(graph_us(single) / layers, 2)
        rec = {"one_layer_us": one}
        for g in (2, 3):
            ag, sg = a1.repeat(g, 1), s1.repeat(g)
            rg = None if res1 is None else res1.repeat(g, 1)
            wg, bg, wsg = (t.view(layers // g, g, *t.shape[1:]) for t in (w, bias, ws))
            rows, failed = [], 0
            for cfg in vk.vit_configs(n, k, fp8):
                def grouped(cfg=cfg):
                    for i in range(layers // g):
                        vk.vit_gemm_par(ag, wg[i], bias=bg[i], a_scale=sg if fp8 else None,
                                        w_scale=wsg[i] if fp8 else None, gelu=gelu, residual=rg, cfg=cfg)
                try:
                    rows.append((round(graph_us(grouped, 10) / (layers // g), 2), list(cfg)))
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print("failed", name, g, cfg, str(e)[:120], flush=True)
            rows.sort()
            rec[f"g{g}"] = {"best_us": rows[0][0], "cfg": rows[0][1], "top": rows[:5], "failed": failed}
        out[f"{n},{k},{int(fp8)}"] = {"op": name, **rec}
        print(name, json.dumps(rec), flush=True)
        w = bias = ws = None
        torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--specs", default=f"{BASE};{BASE},vitpar=3:2;{BASE},vitpar=3:3")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "results/vitpar_check.json"))
    p.add_argument("--tuned", default=str(ROOT / "results/tuned_vit4.json"))
    args = p.parse_args()
    if os.environ.get("PI05_VIT_TRITON") != "1":
        raise SystemExit("set PI05_VIT_TRITON=1 (bench/kernel_flags.sh)")

    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.samples import client_side, droid_frames

    tuned = {}
    if os.environ.get("PI05_TUNED_VIT"):
        vk.load_tuned_vit(os.environ["PI05_TUNED_VIT"])
        tuned = json.loads(pathlib.Path(os.environ["PI05_TUNED_VIT"]).read_text())
    with torch.inference_mode():
        sw = sweep()
    tuned["par"] = {f"{key},{g}": r[f"g{g}"]["cfg"] for key, r in sw.items() for g in (2, 3)}
    pathlib.Path(args.tuned).write_text(json.dumps(tuned, indent=1))
    vk.load_tuned_vit(args.tuned)
    os.environ["PI05_TUNED_VIT"] = args.tuned

    llm = make_llm(str(ROOT / "checkpoints/pi05_droid_vllm"))
    codec = Pi05DroidCodec(str(ROOT / "checkpoints/pi05_droid_vllm"), llm.llm_engine.model_config.hf_config)
    out = {"sweep": sw, "lanes": {}}
    for spec in args.specs.split(";"):
        lane = Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(spec))
        policy = FastDroidPolicy(lane, codec)
        errs = []
        for fr in droid_frames()[: args.frames]:
            imgs, ids = policy.prepare(client_side(fr))
            lane.infer(imgs, ids, seed=0)
            with torch.inference_mode(), lane._kernels():
                a = lane._vit_triton(lane.pixels).float().reshape(512, -1)
                b = (lane._encode_merged(lane.pixels) if lane.vit_par else lane.model._encode_images(lane.pixels))
                b = b.float().reshape(512, -1)
            errs.append(round(float((a - b).norm() / b.norm()), 5))
        tb = lane.bucket(len(ids))
        with torch.inference_mode():
            hs = torch.empty(lane.n_img + tb, lane.prefix.config.hidden_size, dtype=torch.bfloat16, device=lane.device)
            with lane._kernels():
                ms = round(graph_us(lambda: hs.copy_(lane._embed(tb)), 50) / 1e3, 4)
        out["lanes"][spec] = {"tokens_rel_l2_vs_vllm_modules": errs, "vision_ms": ms}
        print(spec, out["lanes"][spec], flush=True)
        lane = None
        del policy
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
