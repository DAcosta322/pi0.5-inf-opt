"""Versioned artifact manifest for production π0.5 presets (Jetson Thor/Orin + RTX PRO 6000)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "manifest.json"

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
    "a17-fast": {
        "engine": "fast",
        "model": "checkpoints/a14_s2",
        "lossy": "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h",
        "description": "Legacy vLLM-loaded fast lane for A17",
    },
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: pathlib.Path = MANIFEST_PATH) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        merged = dict(BUILTIN_PRESETS)
        merged.update(data.get("presets", {}))
        return {**data, "presets": merged}
    return {"schema_version": 1, "presets": dict(BUILTIN_PRESETS)}


def resolve_preset(name: str, path: pathlib.Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = load_manifest(path)
    presets = manifest["presets"]
    if name not in presets:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(presets)}")
    entry = dict(presets[name])
    entry["model"] = str(ROOT / entry["model"]) if not pathlib.Path(entry["model"]).is_absolute() else entry["model"]
    return entry


def verify_preset_files(name: str, path: pathlib.Path = MANIFEST_PATH) -> list[str]:
    """Verify SHA-256 digests recorded in manifest.json for preset `name`; returns a list of error strings (empty = ok)."""
    entry = resolve_preset(name, path)
    errors: list[str] = []
    for rel, expected in entry.get("sha256", {}).items():
        p = ROOT / rel if not pathlib.Path(rel).is_absolute() else pathlib.Path(rel)
        if not p.exists():
            errors.append(f"missing artifact: {p}")
            continue
        got = sha256_file(p)
        if got != expected:
            errors.append(f"digest mismatch for {rel}: expected {expected[:12]}, got {got[:12]}")
    return errors
