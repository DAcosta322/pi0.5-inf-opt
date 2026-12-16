#!/usr/bin/env python
"""Latency estimates for configurations that have not run on the GPU yet, from kernel times that have (CPU, no torch).

A stage = its GEMMs (results/phase0_gemm.json, weights streamed from DRAM) + everything else (attention, norms,
activations, gaps), which is what the bf16 lane's measured stage time leaves after subtracting its cuBLAS GEMMs. An
8-bit lane swaps the MLP GEMMs and pays one activation quantiser per MLP GEMM; the attention projections stay bf16, as in
the q1a artifact. GEMM cost moves in steps of 256 rows (the tile height), so a prefix of 250 rows is charged like 192.

Every lane configuration that was measured is predicted as well, so the table shows how far off the arithmetic is.

  .venv/bin/python -I bench/budget.py
"""

from __future__ import annotations

import json
import math
import pathlib

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
TEXT = 58  # prompt tokens of a typical DROID frame


def load(name):
    return json.loads((RES / name).read_text())


GEMM = load("phase0_gemm.json")


def us(stage: str, layer: str, m: int, provider: str) -> float:
    cell = GEMM[stage][layer][f"M{m}"]
    if provider == "best8":
        return min(cell[p]["us"] for p in ("torch_fp8", "torch_fp8_rowwise", "vllm_fp8") if "us" in cell.get(p, {}))
    return cell[provider]["us"]


def prefix_layer(rows: int, mlp: str) -> dict[str, float]:
    """us per GEMM of one full prefix layer."""
    tiles = math.ceil(rows / 256)
    out = {}
    for layer in ("qkv", "o", "gate_up", "down"):
        prov = mlp if layer in ("gate_up", "down") else "torch_bf16"
        one, two = us("prefix", layer, 192, prov), us("prefix", layer, 384, prov)
        out[layer] = one if tiles == 1 else two + (tiles - 2) * max(0.0, two - one)
    return out


def quant_us(rows: int, *widths: int) -> float:
    """vLLM's activation quantiser, one kernel per 8-bit GEMM, at the nearest measured row count."""
    table = GEMM["act_quant"]
    m = min((192, 384, 512), key=lambda x: abs(x - rows))
    return sum(table[f"K{k}"][f"M{m}"]["vllm_scaled_fp8_quant"] for k in widths)


def prefix_gemms(rows: int, mlp: str = "torch_bf16", layers: int = 17) -> float:
    g = prefix_layer(rows, mlp)
    quant = 0.0 if mlp == "torch_bf16" else quant_us(rows, 2048, 16384)
    return (layers * (sum(g.values()) + quant) + (18 - layers) * g["qkv"]) / 1e3


def siglip_gemms(rows: int, mlp: str = "torch_bf16", layers: int = 27) -> float:
    quant = 0.0 if mlp == "torch_bf16" else quant_us(rows, 1152, 4352)
    return layers * (sum(us("siglip", k, rows, "torch_bf16") for k in ("qkv", "o"))
                     + sum(us("siglip", k, rows, mlp) for k in ("fc1", "fc2")) + quant) / 1e3


def main() -> None:
    smoke = load("phase3_smoke.json")["configs"]
    c1 = load("ladder_unfused.json")["rungs"]["C1"]["stages_ms"]
    stage = lambda spec, k: smoke[spec]["stages_ms"][k]  # noqa: E731
    full_p, box_p = stage("lossless", "prefix"), stage("patches=letterbox", "prefix")
    full_v, box_v = stage("lossless", "vision_embed"), stage("patches=letterbox", "vision_embed")
    rest_p = {512: full_p - prefix_gemms(512 + TEXT), 320: box_p - prefix_gemms(320 + TEXT)}
    rest_v = {512: full_v - siglip_gemms(512), 320: box_v - siglip_gemms(320)}
    print(f"outside the GEMMs, ms: prefix {rest_p[512]:.2f} (570 rows), {rest_p[320]:.2f} (378 rows); "
          f"vision {rest_v[512]:.2f} (512), {rest_v[320]:.2f} (320)\n")

    print("check against measured stages (the two rows above calibrate the rest, these do not)")
    checks = [
        ("prefix bf16, 186 rows", prefix_gemms(186) + rest_p[320],
         stage("patches=letterbox,tokens=random:128", "prefix")),
        ("prefix bf16, 122 rows", prefix_gemms(122) + rest_p[320], stage("tokens=random:64", "prefix")),
        ("prefix bf16, 314 rows", prefix_gemms(314) + rest_p[320], stage("tokens=camera0", "prefix")),
        ("prefix 8-bit vLLM, 378 rows (C1)", prefix_gemms(378, "vllm_fp8") + rest_p[320], c1["prefix"]),
        ("vision 8-bit vLLM, 320 rows (C1)", siglip_gemms(320, "vllm_fp8") + rest_v[320], c1["vision_embed"]),
    ]
    for name, est, meas in checks:
        print(f"  {name:36s} predicted {est:5.2f}  measured {meas:5.2f}  error {est - meas:+.2f}")

    print("\nestimates, ms (denoise: two or three parallel-in-time passes at 0.75 to 1.0 ms each, not measured yet)")
    host = 0.08
    rows = []
    v8 = siglip_gemms(512, "best8") + rest_v[512]
    p8 = prefix_gemms(570, "best8") + rest_p[512]
    v8v = siglip_gemms(512, "vllm_fp8") + rest_v[512]
    p8v = prefix_gemms(570, "vllm_fp8") + rest_p[512]
    rows.append(("bf16, parz2, all tokens", full_v, full_p, 2))
    rows.append(("8-bit MLPs (best kernel per layer), parz3", v8, p8, 3))
    rows.append(("8-bit MLPs (best kernel per layer), parz2", v8, p8, 2))
    rows.append(("  same with vLLM's 8-bit kernel only", v8v, p8v, 2))
    rows.append(("  same, best kernels, one prefix layer skipped", v8,
                 prefix_gemms(570, "best8", 16) + rest_p[512] * 16 / 17, 2))
    # merged to 96 tokens per camera after SigLIP layer 12: 250 prefix rows; late SigLIP layers at 192 rows charged as 320
    early, late = 12 / 27, 15 / 27
    vm = v8 * early + (siglip_gemms(320, "best8") + rest_v[320]) * late
    rows.append(("8-bit, parz2, 96 tokens per camera (needs a trained merger)", vm,
                 prefix_gemms(250, "best8") + rest_p[320], 2))
    for name, v, p, passes in rows:
        lo, hi = passes * 0.75, passes * 1.0
        print(f"  {name:62s} vision {v:4.2f}  prefix {p:4.2f}  denoise {lo:.1f}-{hi:.1f}  total {v + p + lo + host:4.1f}"
              f" to {v + p + hi + host:4.1f}")

    # Floors: arithmetic at the best rate any kernel reached here, nothing else counted.
    tflop = lambda r: 17 * 2 * r * (2048 * 2560 + 2048 * 2048 + 2 * 2048 * 16384 + 16384 * 2048) / 1e12  # noqa: E731
    print("\nprefix arithmetic alone at the best measured rate, ms")
    for r in (570, 250, 186):
        print(f"  {r} rows: {tflop(r):.2f} TFLOP: bf16 (425 TFLOPS) {tflop(r) / 425 * 1e3:.2f}, "
              f"8-bit (812) {tflop(r) / 812 * 1e3:.2f}, 4-bit (1632) {tflop(r) / 1632 * 1e3:.2f}")


if __name__ == "__main__":
    main()
