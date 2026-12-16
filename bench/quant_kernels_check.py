#!/usr/bin/env python
"""Phase 4: real low-bit GEMMs (pi05_vllm/ops/quant_linear.py) against the fake quantisation the R1 screen ran.

1. synthetic: for each provider/format and the MLP shapes of the prefix (gate_up 32768x2048, down 2048x16384) and
   SigLIP (fc1 4304x1152, fc2 1152x4304) at 186, 378 and 570 rows: the kernel on RTN codes vs
   F.linear(act_fake_quant(x), decode(codes)) in fp32 (relative L2, NaNs), CUDA-graph replay equal to eager, and the
   replayed time against the bf16 GEMM;
2. FP8 producer kernels (ops/act_quant.py) against the PyTorch reference and vLLM's quantiser, and their time;
   expert weight-only kernels (skinny_fused with SkinnyWeight, fp8_channel / int4_g128) against the bf16 kernel on
   the decoded weights: must be bit-identical; and their L2-busting time per GEMM;
3. model lanes, for every --artifacts recipe a provider can run: the real-kernel lane vs the fake-quant lane on DROID
   dev frames (same noise; relative L2 of the actions), and both lanes' stage times. All image tokens unless --patches.

  scripts/gpu_run.sh python bench/quant_kernels_check.py [--out results/phase4_kernels.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHAPES = {"prefix_gate_up": (32768, 2048), "prefix_down": (2048, 16384), "siglip_fc1": (4304, 1152),
          "siglip_fc2": (1152, 4304)}


def graph_us(fn, reps: int = 20, iters: int = 20) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (iters * reps)


def synthetic(res: dict) -> None:
    from pi05_vllm.ops.quant_linear import ACT_OF, PROVIDERS, make_op
    from pi05_vllm.quant_formats import act_fake_quant, decode, encode, nvfp4_global_scale

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    out = res.setdefault("synthetic", {})
    for name, (n, k) in SHAPES.items():
        w = torch.randn(n, k, device=dev, generator=gen) * 0.02
        w[:, : k // 100] *= 8  # a few heavy input channels, as after GeGLU
        wb = w.to(torch.bfloat16)
        for (provider, fmt), _ in PROVIDERS.items():
            key = f"{provider}/{fmt}/{name}"
            try:
                codes, scales = encode(w, fmt)
                info = {"global_scale": float(nvfp4_global_scale(w))} if fmt == "nvfp4" else {}
                op = make_op(provider, fmt, codes, scales, info, dev)
                wq = decode(codes, scales, fmt, torch.float32)
                entry = {}
                for m in (186, 378, 570):
                    x = torch.randn(m, k, device=dev, generator=gen)
                    x[:, :: 97] *= 12
                    x = x.to(torch.bfloat16)
                    ref = act_fake_quant(x, ACT_OF[fmt]).float() @ wq.T
                    y = op(x)
                    torch.cuda.synchronize()
                    err = float((y.float() - ref).norm() / ref.norm())
                    quant_err = float((ref - x.float() @ w.T).norm() / (x.float() @ w.T).norm())
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        yg = op(x)
                    g.replay()
                    torch.cuda.synchronize()
                    entry[m] = {"rel_l2_vs_fake": err, "fake_vs_bf16_rel_l2": quant_err,
                                "nan": int(torch.isnan(y).sum()), "graph_equal": bool(torch.equal(yg, op(x))),
                                "us": round(graph_us(lambda: op(x)), 2),
                                "bf16_us": round(graph_us(lambda: F.linear(x, wb)), 2)}
                entry["bytes"] = op.nbytes
                out[key] = entry
            except Exception as e:  # noqa: BLE001
                out[key] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
            print(key, json.dumps(out[key])[:400], flush=True)


def producers(res: dict) -> None:
    """ops/act_quant.py: the FP8 producer kernels against the PyTorch reference and against vLLM's scaled_fp8_quant
    on the unfused bf16 output (codes, scales; a zero row included), the GEMM result through VllmFp8Op.gemm_q vs the
    op's own quantisation, and fused vs unfused time."""
    from vllm import _custom_ops as ops

    from pi05_vllm.ops.act_quant import add_rmsnorm_fp8, fp8_token_reference, gelu_mul_fp8
    from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul
    from pi05_vllm.ops.quant_linear import VllmFp8Op
    from pi05_vllm.quant_formats import encode

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2)
    out = res.setdefault("producers", {})

    def compare(q, s, y):
        qr, sr = fp8_token_reference(y)
        qv, sv = ops.scaled_fp8_quant(y, use_per_token_if_dynamic=True)
        sv = sv.reshape(-1, 1)
        return {"codes_mismatch_vs_reference": int((q.view(torch.uint8) != qr.view(torch.uint8)).sum()),
                "scales_equal_reference": bool(torch.equal(s, sr)),
                "codes_mismatch_vs_vllm": int((q.view(torch.uint8) != qv.view(torch.uint8)).sum()),
                "scales_max_rel_vs_vllm": float(((s - sv).abs() / sv).max()), "numel": q.numel()}

    w4 = torch.randn(4096, 2048, device=dev, generator=gen) * 0.02
    op = VllmFp8Op(*encode(w4, "fp8_channel"), dev)
    for m in (186, 378, 570):
        entry = {}
        try:
            x = torch.randn(m, 2048, device=dev, generator=gen).to(torch.bfloat16)
            r0 = (torch.randn(m, 2048, device=dev, generator=gen) * 4).to(torch.bfloat16)
            x[0] = 0
            r0[0] = 0  # a padding-like zero row
            w32 = 1.0 + 0.1 * torch.randn(2048, device=dev, generator=gen)
            r1, r2 = r0.clone(), r0.clone()
            y = add_rmsnorm(x, r1, w32, 1e-6)
            q, s = add_rmsnorm_fp8(x, r2, w32, 1e-6)
            e = compare(q, s, y)
            e["residual_equal"] = bool(torch.equal(r1, r2))
            e["gemm_q_equals_op"] = bool(torch.equal(op.gemm_q(q, s), op(y)))
            e["fused_us"] = round(graph_us(lambda: add_rmsnorm_fp8(x, None, w32, 1e-6)), 2)
            e["unfused_us"] = round(graph_us(lambda: ops.scaled_fp8_quant(add_rmsnorm(x, None, w32, 1e-6),
                                                                          use_per_token_if_dynamic=True)), 2)
            entry["add_rmsnorm"] = e
            gu = (torch.randn(m, 2 * 16384, device=dev, generator=gen) * 2).to(torch.bfloat16)
            gu[0] = 0
            q, s = gelu_mul_fp8(gu)
            e = compare(q, s, gelu_mul(gu))
            e["fused_us"] = round(graph_us(lambda: gelu_mul_fp8(gu)), 2)
            e["unfused_us"] = round(graph_us(lambda: ops.scaled_fp8_quant(gelu_mul(gu), use_per_token_if_dynamic=True)),
                                    2)
            entry["gelu_mul"] = e
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["trace"] = traceback.format_exc(limit=4)
        out[f"m{m}"] = entry
        print("producers", m, json.dumps(entry)[:700], flush=True)


def expert_weights(res: dict) -> None:
    from bench.microbench_gemm import graph_time_us
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops.quant_linear import SkinnyWeight
    from pi05_vllm.quant_formats import decode, encode

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1)
    out = res.setdefault("expert", {})
    for name, (rows, k, gelu) in {"gate_up_gelu": (8192, 1024, True), "down": (1024, 4096, False),
                                  "qkv": (2560, 1024, False), "o": (1024, 2048, False)}.items():
        n = rows // 2 if gelu else rows
        cfg = sg.fused_config(n, k, gelu_mul=gelu)
        x = torch.randn(15, k, device=dev, generator=gen).to(torch.bfloat16)
        w = torch.randn(rows, k, device=dev, generator=gen) * 0.02
        copies = max(4, (512 << 20) // (rows * k * 2))
        bf16 = [torch.randn(rows, k, device=dev, generator=gen).mul_(0.02).to(torch.bfloat16) for _ in range(copies)]
        entry = {"bf16_us": round(graph_time_us(lambda ww: sg.skinny_fused(x, ww, cfg, gelu_mul=gelu), bf16), 2)}
        del bf16
        for fmt in ("fp8_channel", "int4_g128"):
            key = fmt
            try:
                codes, scales = encode(w, fmt)
                wq = SkinnyWeight.from_codes(codes, scales, fmt, dev)
                wd = decode(codes, scales, fmt, torch.bfloat16)
                yq = sg.skinny_fused(x, wq, cfg, gelu_mul=gelu)
                yd = sg.skinny_fused(x, wd, cfg, gelu_mul=gelu)
                n_q = max(4, (512 << 20) // wq.nbytes)  # >= 512 MB of packed weights per pass: no L2 reuse
                qs = [SkinnyWeight.from_codes(*encode(torch.randn(rows, k, device=dev, generator=gen) * 0.02, fmt),
                                              fmt, dev) for _ in range(n_q)]
                entry[key] = {"bitexact_vs_decoded_bf16": bool(torch.equal(yq, yd)),
                              "max_abs": float((yq.float() - yd.float()).abs().max()),
                              "us": round(graph_time_us(lambda ww: sg.skinny_fused(x, ww, cfg, gelu_mul=gelu), qs), 2),
                              "bytes": wq.nbytes}
                del qs
            except Exception as e:  # noqa: BLE001
                entry[key] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
        out[name] = entry
        print("expert", name, json.dumps(entry)[:500], flush=True)


def lanes(res: dict, args) -> None:
    from pi05_vllm import quant_apply as qa
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops.quant_linear import ACT_OF, PROVIDERS
    from pi05_vllm.samples import client_side, droid_frames, gate_noise

    todo = []
    for name in args.artifacts.split(","):
        try:
            meta = qa.read_meta(name)
        except FileNotFoundError:
            continue
        recipe = meta["recipe"]
        for provider in dict.fromkeys(p for p, _ in PROVIDERS):
            runnable = [c for c, (fmt, _) in recipe["weights"].items() if c in qa.ACT_CLASSES
                        and (provider, fmt) in PROVIDERS and recipe.get("act", {}).get(c) == ACT_OF[fmt]]
            if runnable:
                todo.append((name, provider))
    res["lane_pairs"] = todo
    if not todo:
        print("no runnable artifacts for the lane comparison", flush=True)
        return
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    frames = droid_frames(args.data)[: args.frames]
    out = res.setdefault("lanes", {})
    base = Pi05FastPath.from_llm(llm, lossy=LossyConfig(patches=args.patches))
    policy = FastDroidPolicy(base, codec)
    prepped = [policy.prepare(client_side(f)) for f in frames]
    tb = base.bucket(max(len(ids) for _, ids in prepped))
    out["bf16_stages_ms"] = base.profile_stages(tb)
    for name, provider in todo:
        key = f"{name}/{provider}"
        try:
            fake = Pi05FastPath.from_llm(llm, lossy=LossyConfig(patches=args.patches, weights=name))
            real = Pi05FastPath.from_llm(llm, lossy=LossyConfig(patches=args.patches, weights=name, kernels=provider))
            diffs, vs_bf16 = [], []
            for f, (imgs, ids) in enumerate(prepped):
                nz = gate_noise(f, 7)
                a_fake = fake.infer(imgs, ids, noise=nz)
                a_real = real.infer(imgs, ids, noise=nz)
                a_base = base.infer(imgs, ids, noise=nz)
                diffs.append(float(np.linalg.norm(a_real - a_fake) / max(np.linalg.norm(a_fake), 1e-12)))
                vs_bf16.append(float(np.linalg.norm(a_fake - a_base) / max(np.linalg.norm(a_base), 1e-12)))
            out[key] = {"real_vs_fake_rel_l2": {"mean": float(np.mean(diffs)), "max": float(np.max(diffs))},
                        "fake_vs_bf16_rel_l2": {"mean": float(np.mean(vs_bf16)), "max": float(np.max(vs_bf16))},
                        "fake_stages_ms": fake.profile_stages(tb), "real_stages_ms": real.profile_stages(tb)}
        except Exception as e:  # noqa: BLE001
            out[key] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=4)}
        print(key, json.dumps(out[key])[:600], flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--artifacts", default="q1a", help="4-bit activations (q2ra, q3ra) fail the quality screen")
    p.add_argument("--patches", default="all", choices=("all", "letterbox"))
    p.add_argument("--skip-lanes", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results/phase4_kernels.json"))
    args = p.parse_args()
    import os

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    res = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": torch.cuda.get_device_name()}
    sections = [("synthetic", lambda: synthetic(res)), ("producers", lambda: producers(res)),
                ("expert", lambda: expert_weights(res))]
    if not args.skip_lanes:
        sections.append(("lanes", lambda: lanes(res, args)))
    try:
        for name, fn in sections:  # one failing section must not cost the others
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                res.setdefault("section_errors", {})[name] = traceback.format_exc(limit=6)
                print(f"section {name} FAILED: {type(e).__name__}: {e}", flush=True)
    finally:
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1, default=str))
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
