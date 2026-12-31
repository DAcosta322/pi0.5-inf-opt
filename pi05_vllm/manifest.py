"""Versioned artifact manifest for production π0.5 presets (Jetson Thor/Orin + RTX PRO 6000)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "manifest.json"
_BUNDLED_MANIFEST = pathlib.Path(__file__).resolve().parent / "_data" / "manifest.json"

# Built-in fallback preset definitions when results/manifest.json has not yet been updated for a newly trained run.
BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "a17": {
        "engine": "edge",
        "model": "checkpoints/a14_s2",
        "lossy": "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h,head_dtype=bf16",
        "description": "Strict FP8 production default (zero vLLM; RTX 8.2 ms GPU / L40S 14.0 ms / L4 36.0 ms; passed test5-test9 5/5)",
    },
    "jetson-thor": {
        "engine": "edge",
        "model": "checkpoints/a14_s2",
        "lossy": "weights=q1v_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16",
        "description": "Jetson AGX Thor SM110 strict gated default (split-K TritonFp8Op; 36.0 ms on L4 proxy, calibrated 27.6-37.6 ms on Thor; passed test5-test9 5/5)",
    },
    "a17-w4a8": {
        "engine": "edge",
        "model": "checkpoints/j3_w4a8h",
        "lossy": "weights=q4a8_s3_j3_w4a8h,kernels=triton,depth=skip:2,head=j3_h_w4a8h,head_dtype=bf16",
        "description": "4-bit lin4 W4A8 + int4_g128 expert + selective FP8 [2,6,11] & down_proj (2.52 GB weights; passed dev R1 & test9 clean; L4 37.9 ms, L40S 14.2 ms, RTX 8.6 ms)",
    },
    "a17-nvfp4": {
        "engine": "edge",
        "model": "checkpoints/j3_nvfp4h",
        "lossy": "weights=q4nv_h_j3_nvfp4h,kernels=vllm,depth=skip:2,head=j3_h2_nvfp4h,head_dtype=bf16",
        "description": "Opt-in experimental Blackwell NVFP4 fastest preset (RTX 7.63 ms GPU / 7.96 ms wall, 11.4% GPU busy; failed test9 shift/ooc)",
    },
    "jetson-orin": {
        "engine": "edge",
        "model": "checkpoints/a14_s2",
        "lossy": "weights=q4w16_a14_s2,kernels=triton,depth=skip:2,head=j1_h_w4a8f,head_dtype=bf16",
        "description": "Best-effort Jetson AGX Orin SM87 W4A16 fallback (no FP8; 68.8 ms on L4, calibrated ~185 ms / ~5.4 Hz on Orin)",
    },
    "libero-w4a8": {
        "engine": "edge",
        "model": "checkpoints/libero_s2",
        "lossy": "weights=q4a8_f_libero_s2,kernels=triton,depth=skip:2,head=j1_libero_h_w4a8f,head_dtype=bf16",
        "description": "4-bit W4A8 LIBERO preset (passed 1,000 clean +1.20 pts and 480 perturbed +3.13 pts paired NI)",
    },
    "libero-2x": {
        "engine": "edge",
        "model": "checkpoints/libero_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4a8_v_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h,head_dtype=bf16",
        "description": "2x+ fast LIBERO student (10L Gemma/Expert + 14L SigLIP, asym192 merge=vit:3, q4a8_v 0.96 GB; >=2.0x across L40S/L4/Thor)",
    },
    "libero-2x-rtx": {
        "engine": "edge",
        "model": "checkpoints/libero_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_libero_fast2x,kernels=best,depth=skip:2,head=libero_fast2x_h_fp8,head_dtype=bf16",
        "description": "2x+ fast LIBERO student for RTX PRO 6000 (10L/14L asym192, native cuBLAS/Triton FP8 q1v; <=3.6 ms, >=2.25x over a17)",
    },
    "libero-2x-orin": {
        "engine": "edge",
        "model": "checkpoints/libero_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q8i4e_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h_orin,head_dtype=bf16",
        "description": "2x+ fast LIBERO student for Jetson AGX Orin SM87 (native W8A8 INT8 Tensor Cores + int4 expert; >=5.5x over jetson-orin)",
    },
    "droid-2x": {
        "engine": "edge",
        "model": "checkpoints/droid_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4a8_v_droid_fast2x,kernels=triton,depth=skip:2,head=droid_fast2x_h,head_dtype=bf16",
        "description": "2x+ fast DROID student (10L Gemma/Expert + 14L SigLIP, asym192 merge=vit:3, q4a8_v 0.96 GB; >=2.0x across L40S/L4/Thor)",
    },
    "droid-2x-rtx": {
        "engine": "edge",
        "model": "checkpoints/droid_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_droid_fast2x,kernels=best,depth=skip:2,head=droid_fast2x_h_fp8,head_dtype=bf16",
        "description": "2x+ fast DROID student for RTX PRO 6000 (10L/14L asym192, native FP8 q1v; >=2.25x over a17)",
    },
    "droid-2x-orin": {
        "engine": "edge",
        "model": "checkpoints/droid_fast2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q8i4e_droid_fast2x,kernels=triton,depth=skip:2,head=droid_fast2x_h_orin,head_dtype=bf16",
        "description": "2x+ fast DROID student for Jetson AGX Orin SM87 (native W8A8 INT8 Tensor Cores + int4 expert; >=5.5x over jetson-orin)",
    },
    "libero-3x": {
        "engine": "edge",
        "model": "checkpoints/libero_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_libero_fast3x,kernels=triton,depth=skip:2,head=libero_fast3x_h_fp8,head_dtype=bf16",
        "description": "Phase-2 3x+ fast LIBERO student (9L/12L FFN=8192 asym192, 1-pass MeanFlow, Triton FP8 q1v_p2; L40S 3.78 ms 3.71x, L4 7.08 ms 5.09x, Thor 7.1-8.7 ms 4.11x; passed 1,000 clean 93.40% & 480 pert 93.12% NI)",
    },
    "libero-3x-rtx": {
        "engine": "edge",
        "model": "checkpoints/libero_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=libero_fast3x_h_fp8,head_dtype=bf16",
        "description": "Phase-2 3x+ fast LIBERO student for RTX PRO 6000 (9L/12L FFN=8192 asym192, 1-pass MeanFlow, FP8 q1v_p2; 2.28 ms GPU, 3.60x over a17; passed 1,000 clean 93.40% & 480 pert 93.12% NI)",
    },
    "libero-3x-orin": {
        "engine": "edge",
        "model": "checkpoints/libero_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4i8_libero_fast3x,kernels=triton,depth=skip:2,head=libero_fast3x_h_orin,head_dtype=bf16",
        "description": "Phase-2 3x+ fast LIBERO student for Jetson AGX Orin SM87 (9L/12L FFN=8192 asym192, W4A8-INT8 Tensor Cores q4i8; calibrated 18.3-22.1 ms / 9.16x over jetson-orin; 7.50 ms L4; passed 70-ep closed-loop smoke)",
    },
    "droid-3x": {
        "engine": "edge",
        "model": "checkpoints/droid_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_droid_fast3x,kernels=triton,depth=skip:2,head=droid_fast3x_h_fp8,head_dtype=bf16",
        "description": "Phase-2 3x+ fast DROID student (9L/12L FFN=8192 asym192, 1-pass MeanFlow, Triton FP8 q1v_p2; L40S 3.29 ms 4.26x, L4 6.62 ms 5.44x)",
    },
    "droid-3x-rtx": {
        "engine": "edge",
        "model": "checkpoints/droid_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_droid_fast3x,kernels=best,depth=skip:2,head=droid_fast3x_h_fp8,head_dtype=bf16",
        "description": "Phase-2 3x+ fast DROID student for RTX PRO 6000 (9L/12L FFN=8192 asym192, 1-pass MeanFlow, FP8 q1v_p2; 2.19 ms GPU, 3.73x over a17)",
    },
    "droid-3x-orin": {
        "engine": "edge",
        "model": "checkpoints/droid_fast3x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4i8_droid_fast3x,kernels=triton,depth=skip:2,head=droid_fast3x_h_orin,head_dtype=bf16",
        "description": "Phase-2 3x+ fast DROID student for Jetson AGX Orin SM87 (9L/12L FFN=8192 asym192, W4A8-INT8 Tensor Cores q4i8; 6.81 ms L4, ~9.2x over jetson-orin)",
    },
    "libero-5x": {
        "engine": "edge",
        "model": "checkpoints/libero_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4a8_p3_libero_fast5x,kernels=triton,depth=skip:2,head=libero_fast5x_h,head_dtype=bf16",
        "description": "Phase-3 5x+ LIBERO student (7L/11L FFN=6144 asym192, TreeWY64+Hadamard, euler1 Model Soup, GPTQ lin4 q4a8_p3 320 MB, 1-pass MeanFlow; L40S 2.72 ms 5.16x, L4 5.21 ms 6.92x, Thor 5.37-6.72 ms 5.39x; passed 70-ep closed-loop smoke)",
    },
    "libero-5x-rtx": {
        "engine": "edge",
        "model": "checkpoints/libero_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p3_libero_fast5x,kernels=best,depth=skip:2,head=libero_fast5x_h_fp8,head_dtype=bf16",
        "description": "Phase-3 5x+ LIBERO student for RTX PRO 6000 / L40S / Thor (7L/11L FFN=6144 asym192, TreeWY64+Hadamard, euler1 Model Soup, GPTQ FP8 q1v_p3 434 MB; RTX 1.78 ms GPU 4.61x, L40S 2.76 ms 5.07x, L4 5.43 ms 6.64x, Thor 5.35-6.50 ms 5.50x; passed 1,000 clean 92.60% +0.40 pts & 480 pert 92.29% +0.63 pts NI)",
    },
    "libero-5x-orin": {
        "engine": "edge",
        "model": "checkpoints/libero_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4i8_p3_libero_fast5x,kernels=triton,depth=skip:2,head=libero_fast5x_h_orin,head_dtype=bf16",
        "description": "Phase-3 5x+ LIBERO student for Jetson AGX Orin SM87 (7L/11L FFN=6144 asym192, TreeWY64+Hadamard, full W4A8-INT8 GPTQ q4i8_p3 292 MB; calibrated 15.40-18.33 ms / 10.97x over jetson-orin; L4 6.07 ms; passed 70-ep closed-loop smoke)",
    },
    "droid-5x": {
        "engine": "edge",
        "model": "checkpoints/droid_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4a8_p3_droid_fast5x,kernels=triton,depth=skip:2,head=droid_fast5x_h,head_dtype=bf16",
        "description": "Phase-3 5x+ DROID student (7L/11L FFN=6144 asym192, 535 shards, R1-whitened + TreeWY64 + euler1 Soup, GPTQ lin4 q4a8_p3; RTX 1.72 ms 4.78x, L40S 3.14 ms 4.46x, L4 5.75 ms 6.27x; test9 pert e_mean 0.280, pert spread 0.953 PASS)",
    },
    "droid-5x-rtx": {
        "engine": "edge",
        "model": "checkpoints/droid_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p3_droid_fast5x,kernels=best,depth=skip:2,head=droid_fast5x_h_fp8,head_dtype=bf16",
        "description": "Phase-3 5x+ DROID student for RTX PRO 6000 (7L/11L FFN=6144 asym192, 535 shards, R1-whitened + TreeWY64 + euler1 Soup, GPTQ FP8 q1v_p3; RTX 1.67 ms GPU 4.89x, L40S 3.05 ms 4.60x, L4 5.75 ms 6.27x; test9 e_mean 0.338 clean / 0.280 pert)",
    },
    "droid-5x-orin": {
        "engine": "edge",
        "model": "checkpoints/droid_fast5x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4i8_p3_droid_fast5x,kernels=triton,depth=skip:2,head=droid_fast5x_h_orin,head_dtype=bf16",
        "description": "Phase-3 5x+ DROID student for Jetson AGX Orin SM87 (7L/11L FFN=6144 asym192, full W4A8-INT8 GPTQ q4i8_p3 292 MB; L4 6.41 ms 5.62x, ~10.97x Orin; test9 pert e_mean 0.278, matches FP8 within 0.0004)",
    },
    "droid-r1-2x": {
        "engine": "edge",
        "model": "checkpoints/droid_r1_2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4a8_p3_droid_r1_2x,kernels=triton,depth=skip:2,head=droid_r1_2x_h,head_dtype=bf16",
        "description": "Phase-3 2x+ DROID high-capacity student (14L/15L FFN=8192 asym192, depth=skip:2, 2-pass, 535 shards, TreeWY64+euler2 Soup, GPTQ lin4 q4a8_p3; L40S 5.87 ms 2.39x, L4 11.69 ms 3.08x, Thor 13.28-16.79 ms 2.17x; test9 shift +0.322, pert e_mean 0.281)",
    },
    "droid-r1-2x-rtx": {
        "engine": "edge",
        "model": "checkpoints/droid_r1_2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q1v_p3_droid_r1_2x,kernels=best,depth=skip:2,head=droid_r1_2x_h_fp8,head_dtype=bf16",
        "description": "Phase-3 2x+ DROID high-capacity student for RTX PRO 6000 / L40S / Thor (14L/15L FFN=8192 asym192, depth=skip:2, 2-pass, GPTQ FP8 q1v_p3; RTX 3.81 ms GPU 2.15x, L40S 5.71 ms 2.45x, L4 11.71 ms 3.08x, Thor 13.17-16.12 ms 2.23x; test9 shift +0.302)",
    },
    "droid-r1-2x-orin": {
        "engine": "edge",
        "model": "checkpoints/droid_r1_2x",
        "lossy": "tokens=asym192,merge=vit:3,prop=both,weights=q4i8_p3_droid_r1_2x,kernels=triton,depth=skip:2,head=droid_r1_2x_h_orin,head_dtype=bf16",
        "description": "Phase-3 2x+ DROID high-capacity student for Jetson AGX Orin SM87 (14L/15L FFN=8192 asym192, depth=skip:2, 2-pass, W4A8-INT8 GPTQ q4i8_p3 776 MB; calibrated 35.04-41.37 ms / 4.84x over jetson-orin; L4 12.96 ms 2.78x)",
    },
    "a17-fast": {
        "engine": "fast",
        "model": "checkpoints/a14_s2",
        "lossy": "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h",
        "description": "Legacy vLLM-loaded fast lane for A17",
    },
}


def project_root() -> pathlib.Path:
    env_root = os.environ.get("PI05_ROOT")
    return pathlib.Path(env_root) if env_root else ROOT


def default_manifest_path() -> pathlib.Path:
    env_path = os.environ.get("PI05_MANIFEST_PATH")
    if env_path:
        return pathlib.Path(env_path)
    candidate = project_root() / "results" / "manifest.json"
    if candidate.exists():
        return candidate
    if _BUNDLED_MANIFEST.exists():
        return _BUNDLED_MANIFEST
    return candidate


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: pathlib.Path | None = None) -> dict[str, Any]:
    if path is None:
        resolved = default_manifest_path()
    else:
        resolved = pathlib.Path(path)
        if resolved == MANIFEST_PATH and not resolved.exists() and _BUNDLED_MANIFEST.exists():
            resolved = _BUNDLED_MANIFEST
    if resolved.exists():
        data = json.loads(resolved.read_text())
        merged = dict(BUILTIN_PRESETS)
        merged.update(data.get("presets", {}))
        return {**data, "presets": merged, "_manifest_path": str(resolved)}
    return {"schema_version": 1, "presets": dict(BUILTIN_PRESETS)}


def resolve_preset(
    name: str,
    path: pathlib.Path | None = None,
    *,
    root: pathlib.Path | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(path)
    presets = manifest["presets"]
    if name not in presets:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(presets)}")
    entry = dict(presets[name])
    base = project_root() if root is None else pathlib.Path(root)
    entry["model"] = str(base / entry["model"]) if not pathlib.Path(entry["model"]).is_absolute() else entry["model"]
    return entry


def verify_preset_files(
    name: str,
    path: pathlib.Path | None = None,
    *,
    root: pathlib.Path | None = None,
) -> list[str]:
    """Verify SHA-256 digests recorded in manifest.json for preset `name`; returns a list of error strings (empty = ok).

    Refuses to silently pass presets with no recorded sha256 digests, and checks paired `.safetensors` files for
    quantization metadata artifacts under `results/quant/`.
    """
    entry = resolve_preset(name, path, root=root)
    digests = entry.get("sha256")
    if not digests:
        return [f"preset {name!r} has no sha256 digests recorded in manifest"]
    base = project_root() if root is None else pathlib.Path(root)
    errors: list[str] = []
    for rel, expected in digests.items():
        p = base / rel if not pathlib.Path(rel).is_absolute() else pathlib.Path(rel)
        if not p.exists():
            errors.append(f"missing artifact: {p}")
            continue
        got = sha256_file(p)
        if got != expected:
            errors.append(f"digest mismatch for {rel}: expected {expected[:12]}, got {got[:12]}")
            continue
        if rel.endswith(".json") and "quant" in pathlib.Path(rel).parts:
            st = p.with_suffix(".safetensors")
            if not st.exists():
                errors.append(f"missing quant weights tensor file: {st}")
    return errors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inspect and verify π0.5 preset artifacts.")
    p.add_argument("--list", action="store_true", help="list available presets")
    p.add_argument("--verify", metavar="PRESET", default=None, help="verify SHA-256 digests for PRESET")
    p.add_argument("--manifest", type=pathlib.Path, default=None, help="override manifest.json path")
    p.add_argument("--root", type=pathlib.Path, default=None, help="override project/artifact root directory")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    args = p.parse_args(argv)

    if args.verify is not None:
        try:
            errs = verify_preset_files(args.verify, path=args.manifest, root=args.root)
        except KeyError as e:
            print(str(e), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"preset": args.verify, "ok": not errs, "errors": errs}, indent=2))
        elif errs:
            print(f"FAIL {args.verify}:", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
        else:
            print(f"OK {args.verify}")
        return 1 if errs else 0

    manifest = load_manifest(args.manifest)
    presets = manifest["presets"]
    if args.json:
        print(json.dumps(presets, indent=2, sort_keys=True))
    else:
        for name in sorted(presets):
            entry = presets[name]
            status = entry.get("status", "-")
            engine = entry.get("engine", "-")
            desc = entry.get("description", "")
            print(f"{name:14s} [{engine:4s}] ({status}) {desc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
