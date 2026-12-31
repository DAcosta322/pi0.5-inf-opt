#!/usr/bin/env python
"""Bytes and FLOPs per call and their floors on other GPUs (2026-12-19, fix 12A of the plan of that day), CPU only: A17 (the production
default), the lossless lane, the derivative policy's call, and its prepare.

Counted from the model's shapes (checkpoints/pi05_droid_vllm/config.json; every checkpoint here has them) and each lane's levers:
  weights      each GEMM's weight read once per call (once per pass for the expert), 1 byte where the quantisation recipe makes it FP8
               (results/quant/<artifact>.json; q1v: SigLIP qkv / fc1 / fc2 and the prefix and expert MLPs), 2 bytes elsewhere (bf16)
               and 4 for the derivative's fp32 arrays; the expert's time conditioning is precomputed per schedule (ada_table), not read
  activations  an upper estimate: every GEMM reads its input and writes its output once (bf16; FP8 where the recipe quantises the
               activation), attention reads its K/V once. On a large L2 (RTX PRO 6000: 128 MB) much of this never reaches DRAM, so the
               main floor counts weights only and a second one adds the activations
  FLOPs        2 x weights x rows per GEMM, plus attention (QK^T and PV), split into FP8 and bf16 work
Floors per device: per stage max(bytes / bandwidth, FP8 FLOPs / FP8 peak + bf16 FLOPs / bf16 peak), dense spec-sheet peaks (DEVICES),
summed over the stages. A device without FP8 (Orin) stores the FP8 weights as bf16. Measured stage times (bench/ladder.py JSON,
--measured <device>=<file>:<rung>) give each measured device's efficiency (floor / measured) per stage, and a device without a
measurement gets its floor divided by the range of the measured efficiencies: an estimate with its spread, not a measurement.
The derivative policy's prepare is a mix this count does not split well (forward, backward over 8 directions, CPU eigenvectors), so its
estimate is its measured RTX parts scaled by the RTX-to-device ratios of FP8 compute (if compute-bound) and of bandwidth (if memory-bound).

  python bench/roofline.py --out results/roofline.json [--measured rtx=results/ladder_a17_h.json:A17 --measured l4=results/proxy/...:A17]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Dense peaks (TFLOPS) and DRAM bandwidth (GB/s) from the spec sheets, 2026-12-19. RTX PRO 6000 Server: 1597 GB/s and "FP8 2 PFLOPS"
# (with sparsity) on NVIDIA's page, 1.01 PFLOPS dense FP8 in third-party tables; L4: 300 GB/s, 485 FP8 / 242 bf16 with sparsity;
# L40S: 864 GB/s, 733 FP8 / 362 bf16 dense; Jetson AGX Thor T5000: 273 GB/s, 517 dense FP8 (1035 "dense FP4 | sparse FP8"); Jetson AGX
# Orin 64 GB: 204.8 GB/s, no FP8, about 43 dense FP16 (sources disagree). sm: the kernels' architecture (they are tuned for sm_120 only).
DEVICES = {
    "rtx": {"name": "RTX PRO 6000 Blackwell Server", "bw": 1597.0, "fp4": 2014.0, "fp8": 1007.0, "int8": 1007.0, "bf16": 503.8, "sm": 120},
    "l40s": {"name": "L40S", "bw": 864.0, "fp4": None, "fp8": 733.0, "int8": 733.0, "bf16": 362.0, "sm": 89},
    "l4": {"name": "L4", "bw": 300.0, "fp4": None, "fp8": 242.5, "int8": 242.5, "bf16": 121.0, "sm": 89},
    "thor": {"name": "Jetson AGX Thor T5000", "bw": 273.0, "fp4": 1035.0, "fp8": 517.0, "int8": 517.0, "bf16": 258.5, "sm": 110},
    "orin": {"name": "Jetson AGX Orin 64GB", "bw": 204.8, "fp4": None, "fp8": None, "int8": 85.0, "bf16": 42.5, "sm": 87},
}
STAGES = ("vision_embed", "prefix", "denoise")  # bench/ladder.py's stages_ms


class Count:
    def __init__(self):
        self.w4 = self.w8 = self.w_i8 = self.w16 = self.w32 = self.act = 0.0
        self.f4 = self.f8 = self.f_i8 = self.f16 = 0.0

    def gemm(self, k: int, n: int, rows: int, fmt: str = "bf16", act_fmt: str | None = None, times: int = 1) -> None:
        """y[rows, n] = x[rows, k] @ W[k, n]: W read once per time, x read, y written.
        fmt: 'bf16' | 'fp8' | 'int8' (W8A8) | 'lin4' (4.5b W4A8) | 'nvfp4' (4.5b W4A4) | 'int4' (4.25b weight-only)."""
        w = k * n
        if fmt == "nvfp4":
            self.w4 += w * times * (4.5 / 4.0)  # 4.5 bits/weight stored as w4-equivalent (0.5625 B)
            self.f4 += 2.0 * w * rows * times
            ab = 0.5625
        elif fmt == "lin4":
            self.w4 += w * times * (4.5 / 4.0)
            self.f8 += 2.0 * w * rows * times
            ab = 1.0
        elif fmt == "w4a8_int8":
            self.w4 += w * times * (4.25 / 4.0)
            self.f_i8 += 2.0 * w * rows * times
            ab = 1.0
        elif fmt == "int4":
            self.w4 += w * times * (4.25 / 4.0)
            self.f16 += 2.0 * w * rows * times
            ab = 2.0
        elif fmt == "int8":
            self.w_i8 += w * times
            self.f_i8 += 2.0 * w * rows * times
            ab = 1.0
        elif fmt == "fp8":
            self.w8 += w * times
            self.f8 += 2.0 * w * rows * times
            ab = 1.0 if act_fmt == "fp8" else 2.0
        else:
            self.w16 += w * times
            self.f16 += 2.0 * w * rows * times
            ab = 2.0
        self.act += (rows * k * ab + rows * n * 2.0) * times

    def attn(self, q_rows: int, kv_rows: int, heads: int, hd: int, kv_heads: int, times: int = 1) -> None:
        self.f16 += 4.0 * q_rows * kv_rows * heads * hd * times
        self.act += (2 * kv_rows * kv_heads * hd * 2 + 2 * q_rows * heads * hd * 2) * times

    def add(self, other: "Count") -> "Count":
        for k in vars(self):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        return self

    def bytes(self, fp8_ok: bool = True, fp4_ok: bool = True) -> float:
        # int4/w4 and int8 weights stay native even on Orin; fp8 weights expand to bf16 on devices without FP8.
        w4_b = self.w4 * 0.5
        w8_b = self.w8 * (1.0 if fp8_ok else 2.0)
        return w4_b + w8_b + self.w_i8 * 1.0 + self.w16 * 2.0 + self.w32 * 4.0

    def floor_ms(self, dev: dict, activations: bool = False) -> float:
        fp8_ok = dev.get("fp8") is not None
        fp4_ok = dev.get("fp4") is not None
        b = self.bytes(fp8_ok, fp4_ok) + (self.act if activations else 0.0)
        mem = b / (dev["bw"] * 1e9)
        f8_peak = dev["fp8"] if fp8_ok else dev["bf16"]
        f4_peak = dev["fp4"] if fp4_ok else f8_peak
        i8_peak = dev.get("int8") or dev["bf16"]
        comp = (
            self.f4 / (f4_peak * 1e12)
            + self.f8 / (f8_peak * 1e12)
            + self.f_i8 / (i8_peak * 1e12)
            + self.f16 / (dev["bf16"] * 1e12)
        )
        return 1e3 * max(mem, comp)

    def summary(self) -> dict:
        out = {"weights_GB": round(self.bytes() / 1e9, 3), "weights_4b_GB": round(self.w4 * 0.5 / 1e9, 3),
               "weights_fp8_GB": round(self.w8 / 1e9, 3), "activations_GB": round(self.act / 1e9, 3),
               "fp4_TFLOP": round(self.f4 / 1e12, 3), "fp8_TFLOP": round(self.f8 / 1e12, 3),
               "bf16_TFLOP": round(self.f16 / 1e12, 3)}
        if self.w_i8 > 0 or self.f_i8 > 0:
            out["weights_int8_GB"] = round(self.w_i8 / 1e9, 3)
            out["int8_TFLOP"] = round(self.f_i8 / 1e12, 3)
        return out


def shapes(model_dir: pathlib.Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    v, p, e = cfg["vision_config"], cfg["text_config"], cfg["action_expert_config"]
    return {"v": v, "p": p, "e": e, "horizon": cfg["action_horizon"], "action_dim": cfg.get("action_dim", 32),
            "patches": (v["image_size"] // v["patch_size"]) ** 2, "cams": cfg.get("num_images", 2)}


def header_numel(model_dir: pathlib.Path) -> dict[str, int]:
    """Elements per tensor from the safetensors headers (the first 8 bytes give the JSON header's length; no tensor data is read)."""
    out = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        out.update({k: math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__"})
    return out


GEMMS = {  # component -> regex of the GEMM weights a call reads (biases, norms and the expert's adaRMS producers excluded)
    "siglip": r"vision_tower\.vision_model\.encoder\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|mlp\.fc[12])\.weight",
    "prefix": r"prefix_lm\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight",
    "expert": r"expert\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight",
}


def gemm_params(s: dict) -> dict[str, int]:
    """The same counts from the config's shapes: what the model below assumes."""
    v, p, e = s["v"], s["p"], s["e"]
    d, f = v["hidden_size"], v["intermediate_size"]
    out = {"siglip": v["num_hidden_layers"] * (4 * d * d + 2 * d * f)}
    for name, c in (("prefix", p), ("expert", e)):
        d, f, hd = c["hidden_size"], c["intermediate_size"], c["head_dim"]
        h, kvh = c["num_attention_heads"], c["num_key_value_heads"]
        out[name] = p["num_hidden_layers"] * (d * (h + 2 * kvh) * hd + h * hd * d + 3 * d * f)
    return out


def check_shapes(model_dir: pathlib.Path, s: dict) -> dict:
    """The config-derived GEMM sizes against the checkpoint's headers; raises if any component differs."""
    numel = header_numel(model_dir)
    got = {c: sum(n for k, n in numel.items() if re.fullmatch(rx, k)) for c, rx in GEMMS.items()}
    want = gemm_params(s)
    if got != want:
        raise SystemExit(f"config shapes {want} differ from the checkpoint's headers {got} ({model_dir})")
    return {"gemm_params": got, "all_params": sum(numel.values())}


def recipe_formats(name: str) -> dict[str, str]:
    if name == "bf16":
        return {}
    p = ROOT / "results/quant" / f"{name}.json"
    if p.exists():
        rec = json.loads(p.read_text())["recipe"]
    else:
        from pi05_vllm.quant_apply import RECIPES

        rec = RECIPES[name]
    r = rec["weights"]
    act = rec.get("act", {})
    mp = {
        "fp8_channel": "fp8",
        "mxfp8": "fp8",
        "int8_channel": "int8",
        "nvfp4": "nvfp4",
        "lin4": "lin4",
        "int4_g128": "int4",
    }
    out = {}
    for c, (fmt, _) in r.items():
        if fmt == "int4_g128" and act.get(c) == "int8_token":
            out[c] = "w4a8_int8"
        else:
            out[c] = mp.get(fmt, "bf16")
    return out


def siglip(
    c: Count,
    s: dict,
    layers,
    fmts: dict[str, str],
    rows: int,
    *,
    merge_vit: int | None = None,
    merged_rows: int | None = None,
    merge_vit2: int | None = None,
    merged_rows2: int | None = None,
) -> None:
    v = s["v"]
    d, f, hd = v["hidden_size"], v["intermediate_size"], v["hidden_size"] // v["num_attention_heads"]
    fq = fmts.get("siglip_qkv", "bf16")
    fo = fmts.get("siglip_out", "bf16")
    f1 = fmts.get("siglip_fc1", "bf16")
    f2 = fmts.get("siglip_fc2", "bf16")
    for li in layers:
        if merge_vit2 is not None and merged_rows2 is not None and li >= merge_vit2:
            cur = merged_rows2
        elif merge_vit is not None and merged_rows is not None and li >= merge_vit:
            cur = merged_rows
        else:
            cur = rows
        c.gemm(d, 3 * d, cur, fq, "fp8" if fq == "fp8" else None)
        if cur == 192 and s["cams"] == 2:
            c.attn(64, 64, v["num_attention_heads"], hd, v["num_attention_heads"], times=1)
            c.attn(128, 128, v["num_attention_heads"], hd, v["num_attention_heads"], times=1)
        else:
            c.attn(cur // s["cams"], cur // s["cams"], v["num_attention_heads"], hd, v["num_attention_heads"],
                   times=s["cams"])
        c.gemm(d, d, cur, fo, "fp8" if fo == "fp8" else None)
        c.gemm(d, f, cur, f1, "fp8" if f1 == "fp8" else None)
        c.gemm(f, d, cur, f2, "fp8" if f2 == "fp8" else None)


def prefix(c: Count, s: dict, full: int, kv_only: int, fmts: dict[str, str], rows: int) -> None:
    p = s["p"]
    d, f, hd, h, kvh = p["hidden_size"], p["intermediate_size"], p["head_dim"], p["num_attention_heads"], p["num_key_value_heads"]
    fq = fmts.get("prefix_qkv", "bf16")
    fo_a = fmts.get("prefix_o", "bf16")
    fi = fmts.get("prefix_mlp_in", "bf16")
    fo = fmts.get("prefix_mlp_out", "bf16")
    for _ in range(full):
        c.gemm(d, (h + 2 * kvh) * hd, rows, fq, "fp8" if fq == "fp8" else None)
        c.attn(rows, rows, h, hd, kvh)
        c.gemm(h * hd, d, rows, fo_a, "fp8" if fo_a == "fp8" else None)
        c.gemm(d, 2 * f, rows, fi, "fp8" if fi == "fp8" else None)
        c.gemm(f, d, rows, fo, "fp8" if fo == "fp8" else None)
    for _ in range(kv_only):
        c.gemm(d, 2 * kvh * hd, rows)


def expert(c: Count, s: dict, passes: int, fmts: dict[str, str], prefix_rows: int, head_params: int = 0,
           head_bf16: bool = False) -> None:
    e, p = s["e"], s["p"]
    d, f, hd, h, kvh, rows = e["hidden_size"], e["intermediate_size"], e["head_dim"], e["num_attention_heads"], e["num_key_value_heads"], s["horizon"]
    fa = fmts.get("expert_attn", "bf16")
    fi = fmts.get("expert_mlp_in", "bf16")
    fo = fmts.get("expert_mlp_out", "bf16")
    for _ in range(passes):
        for _ in range(e.get("num_hidden_layers", p["num_hidden_layers"])):  # one expert layer per prefix layer
            c.gemm(d, (h + 2 * kvh) * hd, rows, fa)
            c.attn(rows, prefix_rows + rows, h, hd, kvh)
            c.gemm(h * hd, d, rows, fa)
            c.gemm(d, 2 * f, rows, fi)
            c.gemm(f, d, rows, fo)
        c.gemm(s["action_dim"], d, rows)
        c.gemm(d, s["action_dim"], rows)
    if head_params:
        if head_bf16:
            c.w16 += head_params
        else:
            c.w32 += head_params
        c.f16 += 2.0 * head_params * rows


def lane(s: dict, weights: str, full_layers: int, kv_layers: int, passes: int, text: int, head_params: int = 0,
         head_bf16: bool = False, *, merge_vit: int | None = None, img_tokens: int | None = None,
         patches: str = "all", tokens_mode: str = "auto") -> dict[str, Count]:
    from pi05_vllm.lossy import LETTERBOX_ROWS, hier128_stage2_layer

    fmts = recipe_formats(weights)
    if patches == "letterbox":
        r0, r1 = LETTERBOX_ROWS
        grid = int(round(s["patches"] ** 0.5))
        full_img = s["cams"] * (r1 - r0) * grid
    else:
        full_img = s["cams"] * s["patches"]
    final_img = full_img if img_tokens is None else img_tokens
    proj_img = final_img if merge_vit is not None else full_img
    st = {k: Count() for k in STAGES}
    st["vision_embed"].gemm(3 * s["v"]["patch_size"] ** 2, s["v"]["hidden_size"], full_img)
    if tokens_mode == "hier128" and merge_vit is not None:
        m2 = hier128_stage2_layer(merge_vit, s["v"]["num_hidden_layers"])
        siglip(st["vision_embed"], s, range(s["v"]["num_hidden_layers"]), fmts, full_img,
               merge_vit=merge_vit, merged_rows=192, merge_vit2=m2, merged_rows2=final_img)
    else:
        siglip(st["vision_embed"], s, range(s["v"]["num_hidden_layers"]), fmts, full_img,
               merge_vit=merge_vit, merged_rows=final_img)
    fm_p = fmts.get("mm_proj", "bf16")
    st["vision_embed"].gemm(s["v"]["hidden_size"], s["p"]["hidden_size"], proj_img, fm_p, "fp8" if fm_p == "fp8" else None)
    prefix(st["prefix"], s, full_layers, kv_layers, fmts, final_img + text)
    expert(st["denoise"], s, passes, fmts, final_img + text, head_params, head_bf16=head_bf16)
    return st


def derivative_call(s: dict, cut: int = 14, ranks: int = 8) -> dict[str, Count]:
    """S's SigLIP layers 0..cut-1 in FP8 (qkv, fc1, fc2; o bf16), the fp32 patch embedding, and J [ranks, 512 x 1152] fp32 times Δh."""
    img, d = s["cams"] * s["patches"], s["v"]["hidden_size"]
    c = Count()
    c.w32 += 3 * s["v"]["patch_size"] ** 2 * d
    c.f16 += 2.0 * 3 * s["v"]["patch_size"] ** 2 * d * img
    siglip(c, s, range(cut), {"siglip_qkv": "fp8", "siglip_fc1": "fp8", "siglip_fc2": "fp8"}, img)
    c.w32 += ranks * img * d
    c.f16 += 2.0 * ranks * img * d
    return {"vision_embed": c}


def head_info(path: str) -> tuple[int, int]:
    """(passes, parameters) of a trained sampler head (results/train/<name>/head.pt), read on the CPU."""
    import torch

    d = torch.load(path, map_location="cpu", weights_only=True)
    return len(d["grid"]["times"]), sum(t.numel() for t in d["head"].values())


def ladder_stages(spec: str) -> tuple[str, dict]:
    dev, _, rest = spec.partition("=")
    file, _, rung = rest.rpartition(":") if rest.count(":") else (rest, "", "")
    d = json.loads(pathlib.Path(file).read_text())["rungs"]
    r = d[rung] if rung else next(iter(d.values()))
    st = dict(r["stages_ms"])
    st["wall_p50"] = r["latency"]["wall_ms"]["p50"]
    return dev, st


def edge_stages(spec: str) -> tuple[str, str, dict]:
    """Parse '<lane>:<device>=<edge_bench.json>' -> (lane, device, stages_dict)."""
    lhs, _, path = spec.partition("=")
    lane_name, _, dev = lhs.rpartition(":")
    d = json.loads(pathlib.Path(path).read_text())
    st = {k: d["stages_ms"][k] for k in STAGES if k in d.get("stages_ms", {})}
    st["wall_p50"] = d["wall_ms"]["p50"]
    st["gpu_p50"] = d["gpu_ms"]["p50"]
    if "paced_ms" in d:
        st["paced_p50"] = d["paced_ms"]["p50"]
    return lane_name, dev, st


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--text", type=int, default=60, help="prompt tokens (DROID: 40-68)")
    p.add_argument("--head", default=str(ROOT / "results/train/a17_h/head.pt"), help="A17's sampler head (its passes and size)")
    p.add_argument("--passes", type=int, default=None, help="override expert pass count if --head is absent")
    p.add_argument("--merge-vit", type=int, default=None, help="add a merged-ViT lane (e.g. 3 for merge=vit:3)")
    p.add_argument("--img-tokens", type=int, default=None, help="merged image token count (e.g. 192 or 128)")
    p.add_argument("--patches", default="all", choices=("all", "letterbox"), help="SigLIP patch selection mode")
    p.add_argument("--tokens-mode", default="auto", choices=("auto", "all", "pool2", "asym192", "hier128"),
                   help="token merging mode (use hier128 for 2-stage 512->192->128 SigLIP accounting)")
    p.add_argument("--recipe", default=None, help="extra recipe name (or comma-separated list) with --merge-vit / --img-tokens / --skip")
    p.add_argument("--lane-prefix", default="fast2x", help="lane name prefix for custom --recipe lanes (default fast2x)")
    p.add_argument("--skip", type=int, default=2, help="depth=skip:N for custom --recipe lane (default 2)")
    p.add_argument("--kv-only", default="none", help="depth=kv:A.B.C for custom --recipe lane (overrides --skip)")
    p.add_argument("--no-check", action="store_true", help="skip the check of the config's shapes against the safetensors headers")
    p.add_argument("--measured", action="append", default=[], help="<device>=<ladder json>[:<rung>] (A17's rung)")
    p.add_argument("--measured-edge", action="append", default=[],
                   help="<lane>:<device>=<edge_bench json> (calibrated stage efficiencies for any lane)")
    p.add_argument("--prepare-rtx-ms", default="12.7,1.3,17.3,0.35,21.6",
                   help="the prepare's measured RTX parts: original 10 steps, S's first layers, S forward + expert backward, eigh (CPU), "
                        "prefix backward (results/derivative_bench_i7.json)")
    p.add_argument("--out", default=str(ROOT / "results/roofline.json"))
    args = p.parse_args()
    s = shapes(pathlib.Path(args.model))
    n = s["p"]["num_hidden_layers"]
    checked = None if args.no_check else check_shapes(pathlib.Path(args.model), s)
    if pathlib.Path(args.head).exists():
        passes, head_params = head_info(args.head)
    else:
        passes, head_params = (args.passes or 2), 1_500_000
    if args.passes is not None:
        passes = args.passes
    work = {
        "lossless": lane(s, "bf16", n, 0, 10, args.text),
        "A17": lane(s, "q1v", n - 3, 3, passes, args.text, head_params),
        "A17-W4A8": lane(s, "q4a8", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-W4A8-F": lane(s, "q4a8_f", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-W4A8-H": lane(s, "q4a8_h", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-NVFP4": lane(s, "q4nv", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-NVFP4-H": lane(s, "q4nv_h", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-NVFP4-V": lane(s, "q4nv_v", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "A17-W4A16": lane(s, "q4w16", n - 3, 3, passes, args.text, head_params, head_bf16=True),
        "derivative_call": derivative_call(s),
        "derivative_prepare_original": lane(s, "q1v", n, 0, 10, args.text),
    }
    if args.recipe is not None or args.merge_vit is not None or args.img_tokens is not None or args.patches != "all":
        if args.kv_only != "none":
            from pi05_vllm.lossy import LossyConfig

            kv_l = len(LossyConfig.parse(f"depth=kv:{args.kv_only}").kv_only_layers(n))
        else:
            kv_l = min(n, args.skip + 1)
        if args.recipe is not None:
            recs = [r.strip() for r in args.recipe.split(",") if r.strip()]
        else:
            recs = ["q4a8_v", "q1v", "q8i4e"]
        for rec in recs:
            work[f"{args.lane_prefix}-{rec}"] = lane(
                s, rec, n - kv_l, kv_l, passes, args.text, head_params, head_bf16=True,
                merge_vit=args.merge_vit, img_tokens=args.img_tokens,
                patches=args.patches, tokens_mode=args.tokens_mode,
            )
    def _rel(p_str: str) -> str:
        p = pathlib.Path(p_str)
        try:
            return str(p.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return p_str

    out = {"devices": DEVICES, "checkpoint": {"dir": _rel(args.model), "headers": checked},
           "assumptions": {"text_tokens": args.text, "image_rows": s["cams"] * s["patches"], "A17_head": {"file": _rel(args.head),
                           "passes": passes, "params": head_params}}, "work": {}}
    measured_by_lane: dict[str, dict[str, dict]] = {}
    if args.measured:
        measured_by_lane["A17"] = dict(ladder_stages(m) for m in args.measured)
    for m in args.measured_edge:
        ln, dk, st_m = edge_stages(m)
        measured_by_lane.setdefault(ln, {})[dk] = st_m
    for name, st in work.items():
        tot = Count()
        for c in st.values():
            tot.add(c)
        row = {"count": tot.summary(), "stages": {k: c.summary() for k, c in st.items()}, "floor_ms": {}, "floor_with_activations_ms": {}}
        for dk, dev in DEVICES.items():
            row["floor_ms"][dk] = round(sum(c.floor_ms(dev) for c in st.values()), 3)
            row["floor_with_activations_ms"][dk] = round(sum(c.floor_ms(dev, True) for c in st.values()), 3)
        measured = measured_by_lane.get(name)
        if measured:
            eff = {}
            for dk, m in measured.items():
                eff[dk] = {k: round(st[k].floor_ms(DEVICES[dk]) / m[k], 4) for k in STAGES if m.get(k)}
                eff[dk]["call"] = round(row["floor_ms"][dk] / m["wall_p50"], 4)
            row["measured_ms"], row["efficiency"] = measured, eff
            est: dict[str, list[float]] = {}
            for dk, dev in DEVICES.items():
                if dk in measured:
                    continue
                # For bandwidth-limited edge SoCs (Thor/Orin, <400 GB/s), calibrate stage efficiencies
                # from measured bandwidth-regime GPUs (<1000 GB/s, e.g. L4/L40S) so 188-SM RTX launch
                # overhead at small M does not inflate edge projections.
                ref_effs = (
                    [e for mk, e in eff.items() if DEVICES[mk]["bw"] < 1000.0]
                    if dev["bw"] < 400.0
                    else []
                ) or list(eff.values())
                lo = {k: min(e[k] for e in ref_effs) for k in STAGES}
                hi = {k: max(e[k] for e in ref_effs) for k in STAGES}
                est[dk] = [
                    round(sum(st[k].floor_ms(dev) / hi[k] for k in STAGES), 2),
                    round(sum(st[k].floor_ms(dev) / lo[k] for k in STAGES), 2),
                ]
            row["estimate_ms"] = est
        out["work"][name] = row
    parts = [float(x) for x in args.prepare_rtx_ms.split(",")]
    rtx = DEVICES["rtx"]
    gpu_ms = sum(parts) - parts[3]  # the eigenvectors run on the CPU
    out["work"]["derivative_prepare"] = {
        "measured_rtx_ms": {"parts": parts, "gpu": round(gpu_ms, 2), "cpu": parts[3]},
        "scaled_ms": {dk: sorted([round(gpu_ms * rtx["fp8"] / (dev["fp8"] or dev["bf16"]) + parts[3], 1),
                                  round(gpu_ms * rtx["bw"] / dev["bw"] + parts[3], 1)]) for dk, dev in DEVICES.items()},
        "note": "range of the measured RTX prepare scaled by the ratio of compute peaks and by the ratio of bandwidths; at 15 Hz a "
                "prepare must end within 66.7 ms of its frame, less the call before it"}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    for name, row in out["work"].items():
        if "count" in row:
            print(f"{name:28s} {row['count']}")
            print(f"{'':28s} floor ms {row['floor_ms']}  with activations {row['floor_with_activations_ms']}")
            if "estimate_ms" in row:
                print(f"{'':28s} efficiency {row['efficiency']}  estimate ms {row['estimate_ms']}")
        else:
            print(f"{name:28s} scaled ms (range) {row['scaled_ms']}")


if __name__ == "__main__":
    main()
