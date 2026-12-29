"""Architecture-aware kernel profiles for Jetson (SM110 Thor, SM87 Orin), Ada (SM89 L4/L40S), and Blackwell (SM120 RTX).

Replaces the shell-sourced `bench/kernel_flags.sh` + hidden `PI05_*` env-var coupling with an explicit, inspectable
profile selected from the active GPU's compute capability and SM count. Tuned tile JSONs live in `results/profiles/`
(falling back to bundled wheel data in `pi05_vllm/_data/profiles/` and legacy `results/tuned_*.json` on SM120 so both
editable checkouts and non-editable wheel deployments stay optimal and reproducible).
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILES_DIR = ROOT / "results" / "profiles"
_BUNDLED_PROFILES_DIR = pathlib.Path(__file__).resolve().parent / "_data" / "profiles"
_BASELINE_TILES: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True)
class ArchProfile:
    name: str
    cc: tuple[int, int]
    supports_fp8: bool
    supports_nvfp4: bool
    supports_pdl: bool
    prefix_attn: str             # "triton" | "fa2" | "sdpa"
    vit_attn: str                # "triton" | "sdpa"
    vit_triton: bool
    vit_fc2_pad: bool
    splitk_expert: bool
    splitk_rope: bool
    l2_prefetch_ctas: int
    preferred_4bit: str          # "nvfp4" | "w4a8" | "w4a16"
    fp8_provider: str            # "best" | "cublas" | "triton" | "none"
    tuned_file: str | None = None
    legacy_step_file: str | None = None
    legacy_vit_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["cc"] = list(self.cc)
        return d


def _project_root() -> pathlib.Path:
    env_root = os.environ.get("PI05_ROOT")
    return pathlib.Path(env_root) if env_root else ROOT


def _profile_search_dirs() -> list[pathlib.Path]:
    dirs: list[pathlib.Path] = []
    env_dir = os.environ.get("PI05_PROFILES_DIR")
    if env_dir:
        dirs.append(pathlib.Path(env_dir))
    dirs.append(_project_root() / "results" / "profiles")
    if _BUNDLED_PROFILES_DIR not in dirs:
        dirs.append(_BUNDLED_PROFILES_DIR)
    return dirs


def _existing(*paths: pathlib.Path) -> str | None:
    for p in paths:
        if p.exists():
            return str(p)
    return None


def _find_profile_file(*filenames: str) -> str | None:
    for d in _profile_search_dirs():
        for name in filenames:
            p = d / name
            if p.exists():
                return str(p)
    return None


def profile_for_cc(major: int, minor: int, sm_count: int = 0) -> ArchProfile:
    """Build the default kernel profile for a GPU with compute capability (major, minor) and `sm_count` SMs."""
    cc = (major, minor)
    base = _project_root()
    if major >= 12:  # RTX PRO 6000 Blackwell Server (SM120, 188 SMs)
        return ArchProfile(
            name="sm120_rtx",
            cc=cc,
            supports_fp8=True,
            supports_nvfp4=True,
            supports_pdl=True,
            prefix_attn="triton",
            vit_attn="triton",
            vit_triton=True,
            vit_fc2_pad=True,
            splitk_expert=True,
            splitk_rope=True,
            l2_prefetch_ctas=64,
            preferred_4bit="nvfp4",
            fp8_provider="cublas",
            tuned_file=_find_profile_file("sm120_rtx.json"),
            legacy_step_file=_existing(base / "results/tuned_step_attn.json"),
            legacy_vit_file=_existing(base / "results/tuned_vit3.json", base / "results/tuned_vit2.json",
                                      base / "results/tuned_vit.json"),
        )
    if major == 11:  # Jetson AGX Thor (SM110, Blackwell edge, 273 GB/s, native FP8 + NVFP4)
        return ArchProfile(
            name="sm110_thor",
            cc=cc,
            supports_fp8=True,
            supports_nvfp4=True,
            supports_pdl=True,
            prefix_attn="triton",
            vit_attn="triton",
            vit_triton=True,
            vit_fc2_pad=True,
            splitk_expert=True,
            splitk_rope=True,
            l2_prefetch_ctas=0,  # unified LPDDR5X: side-stream prefetch steals bandwidth on edge
            preferred_4bit="nvfp4",
            fp8_provider="triton",
            tuned_file=_find_profile_file("sm110_thor.json", "sm89_l4.json"),
        )
    if major == 10:  # B200 / Blackwell datacenter (SM100)
        return ArchProfile(
            name="sm100_blackwell",
            cc=cc,
            supports_fp8=True,
            supports_nvfp4=True,
            supports_pdl=True,
            prefix_attn="triton",
            vit_attn="triton",
            vit_triton=True,
            vit_fc2_pad=True,
            splitk_expert=True,
            splitk_rope=True,
            l2_prefetch_ctas=64,
            preferred_4bit="nvfp4",
            fp8_provider="cublas",
            tuned_file=_find_profile_file("sm100_blackwell.json", "sm120_rtx.json"),
        )
    if major == 9:  # Hopper (SM90)
        return ArchProfile(
            name="sm90_hopper",
            cc=cc,
            supports_fp8=True,
            supports_nvfp4=False,
            supports_pdl=True,
            prefix_attn="triton",
            vit_attn="triton",
            vit_triton=True,
            vit_fc2_pad=True,
            splitk_expert=True,
            splitk_rope=True,
            l2_prefetch_ctas=32,
            preferred_4bit="w4a8",
            fp8_provider="cublas",
            tuned_file=_find_profile_file("sm90_hopper.json"),
        )
    if cc == (8, 9):  # Ada Lovelace: L4 (58 SMs, 300 GB/s) vs L40S (142 SMs, 864 GB/s)
        is_l4 = sm_count > 0 and sm_count <= 80
        name = "sm89_l4" if is_l4 else "sm89_l40s"
        return ArchProfile(
            name=name,
            cc=cc,
            supports_fp8=True,
            supports_nvfp4=False,
            supports_pdl=False,
            prefix_attn="triton",
            vit_attn="triton",
            vit_triton=True,
            vit_fc2_pad=True,
            splitk_expert=True,
            splitk_rope=True,
            l2_prefetch_ctas=0,
            preferred_4bit="w4a8",
            fp8_provider="triton",
            tuned_file=_find_profile_file(f"{name}.json", "sm89.json"),
        )
    # SM87 (Jetson AGX Orin) and earlier Ampere GPUs: no native FP8, no PDL -> W8A8 INT8 Tensor Cores + W4A16 expert
    name = "sm87_orin" if cc == (8, 7) else f"sm{major}{minor}"
    return ArchProfile(
        name=name,
        cc=cc,
        supports_fp8=False,
        supports_nvfp4=False,
        supports_pdl=False,
        prefix_attn="triton",
        vit_attn="triton",
        vit_triton=True,
        vit_fc2_pad=True,
        splitk_expert=True,
        splitk_rope=True,
        l2_prefetch_ctas=0,
        preferred_4bit="w4a16",
        fp8_provider="none",
        tuned_file=_find_profile_file(f"{name}.json"),
    )


def detect_profile(device=None) -> ArchProfile:
    """Auto-detect the ArchProfile for `device` (or current CUDA device; returns sm110_thor stub on CPU-only)."""
    import torch

    override = os.environ.get("PI05_ARCH_PROFILE")
    if override:
        by_name = {
            "sm120_rtx": (12, 0, 188),
            "sm110_thor": (11, 0, 20),
            "sm100_blackwell": (10, 0, 148),
            "sm90_hopper": (9, 0, 132),
            "sm89_l4": (8, 9, 58),
            "sm89_l40s": (8, 9, 142),
            "sm87_orin": (8, 7, 16),
        }
        if override not in by_name:
            raise ValueError(f"unknown PI05_ARCH_PROFILE={override!r}; expected one of {sorted(by_name)}")
        return profile_for_cc(*by_name[override])
    if not torch.cuda.is_available():
        return profile_for_cc(11, 0, 20)
    dev = torch.device("cuda") if device is None else torch.device(device)
    props = torch.cuda.get_device_properties(dev)
    return profile_for_cc(props.major, props.minor, props.multi_processor_count)


def _snapshot_baseline_tiles() -> dict[str, Any]:
    global _BASELINE_TILES
    if _BASELINE_TILES is None:
        from pi05_vllm.ops import int8_gemm as i8
        from pi05_vllm.ops import skinny_gemm as sg
        from pi05_vllm.ops import vit_kernels as vk
        from pi05_vllm.ops import w4a8

        _BASELINE_TILES = {
            "splitk": dict(sg.TUNED_SPLITK),
            "rows": dict(sg.TUNED_ROWS_SPLITK),
            "gemm": dict(vk.TUNED_VIT),
            "gemm_small": dict(vk.TUNED_VIT_SMALL),
            "vit_attn": vk.TUNED_VIT_ATTN,
            "w4a8": dict(w4a8.TUNED_W4),
            "w4a8_small": dict(w4a8.TUNED_W4_SMALL),
            "w4a16": dict(w4a8.TUNED_W4A16),
            "int8": dict(i8.TUNED_INT8),
            "int8_small": dict(i8.TUNED_INT8_SMALL),
            "w4a8_int8": dict(i8.TUNED_W4A8_INT8),
            "w4a8_int8_small": dict(i8.TUNED_W4A8_INT8_SMALL),
        }
    return _BASELINE_TILES


def reset_profile_tiles() -> None:
    """Restore module-level kernel tile registries to their import-time baseline defaults."""
    from pi05_vllm.ops import int8_gemm as i8
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.ops import w4a8

    base = _snapshot_baseline_tiles()
    sg.TUNED_SPLITK.clear()
    sg.TUNED_SPLITK.update(base["splitk"])
    sg.TUNED_ROWS_SPLITK.clear()
    sg.TUNED_ROWS_SPLITK.update(base["rows"])
    vk.TUNED_VIT.clear()
    vk.TUNED_VIT.update(base["gemm"])
    vk.TUNED_VIT_SMALL.clear()
    vk.TUNED_VIT_SMALL.update(base["gemm_small"])
    vk.TUNED_VIT_ATTN = base["vit_attn"]
    w4a8.TUNED_W4.clear()
    w4a8.TUNED_W4.update(base["w4a8"])
    w4a8.TUNED_W4_SMALL.clear()
    w4a8.TUNED_W4_SMALL.update(base["w4a8_small"])
    w4a8.TUNED_W4A16.clear()
    w4a8.TUNED_W4A16.update(base["w4a16"])
    i8.TUNED_INT8.clear()
    i8.TUNED_INT8.update(base["int8"])
    i8.TUNED_INT8_SMALL.clear()
    i8.TUNED_INT8_SMALL.update(base["int8_small"])
    i8.TUNED_W4A8_INT8.clear()
    i8.TUNED_W4A8_INT8.update(base["w4a8_int8"])
    i8.TUNED_W4A8_INT8_SMALL.clear()
    i8.TUNED_W4A8_INT8_SMALL.update(base["w4a8_int8_small"])


def load_profile_tiles(profile: ArchProfile) -> dict[str, Any]:
    """Load tuned kernel tile configs for `profile` into the op registries without leaking tiles from prior profiles.
    Returns a summary dict of loaded tile counts (used for server metadata & debugging)."""
    from pi05_vllm.ops import int8_gemm as i8
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.ops import w4a8

    reset_profile_tiles()

    loaded: dict[str, Any] = {"profile": profile.name, "sources": []}
    data: dict[str, Any] = {}
    if profile.tuned_file and pathlib.Path(profile.tuned_file).exists():
        data = json.loads(pathlib.Path(profile.tuned_file).read_text())
        loaded["sources"].append(profile.tuned_file)
    else:
        # Backwards compatibility on SM120 before results/profiles/sm120_rtx.json is written.
        if profile.legacy_step_file and pathlib.Path(profile.legacy_step_file).exists():
            st = json.loads(pathlib.Path(profile.legacy_step_file).read_text())
            data.update({k: st[k] for k in ("splitk", "rows", "attn", "nodes_attn") if k in st})
            loaded["sources"].append(profile.legacy_step_file)
        if profile.legacy_vit_file and pathlib.Path(profile.legacy_vit_file).exists():
            vt = json.loads(pathlib.Path(profile.legacy_vit_file).read_text())
            for k in ("gemm", "group", "par", "attn", "prefix_attn"):
                if k in vt:
                    data["vit_" + k if k == "attn" else k] = vt[k]
            loaded["sources"].append(profile.legacy_vit_file)

    for key, cfg in data.get("splitk", {}).items():
        n, k, wfmt, gelu = (int(v) for v in key.split(","))
        sg.TUNED_SPLITK[(n, k, wfmt, bool(gelu))] = sg.SkinnyConfig(*cfg)
    for key, (bm, *cfg) in data.get("rows", {}).items():
        n, k, wfmt, gelu = (int(v) for v in key.split(","))
        sg.TUNED_ROWS_SPLITK[(n, k, wfmt, bool(gelu))] = (int(bm), sg.SkinnyConfig(*cfg))
    for key, cfg in data.get("gemm", {}).items():
        n, k, fp8 = (int(v) for v in key.split(","))
        vk.TUNED_VIT[(n, k, bool(fp8))] = vk.VitGemmConfig(*cfg)
    for key, cfg in data.get("gemm_small", {}).items():
        n, k, fp8 = (int(v) for v in key.split(","))
        vk.TUNED_VIT_SMALL[(n, k, bool(fp8))] = vk.VitGemmConfig(*cfg)
    for key, cfg in data.get("w4a8", {}).items():
        n, k = (int(v) for v in key.split(","))
        w4a8.TUNED_W4[(n, k)] = w4a8.W4Config(*cfg)
    for key, cfg in data.get("w4a8_small", {}).items():
        n, k = (int(v) for v in key.split(","))
        w4a8.TUNED_W4_SMALL[(n, k)] = w4a8.W4Config(*cfg)
    for key, cfg in data.get("w4a16", {}).items():
        n, k = (int(v) for v in key.split(","))
        w4a8.TUNED_W4A16[(n, k)] = w4a8.W4Config(*cfg)
    for key, cfg in data.get("int8", {}).items():
        n, k = (int(v) for v in key.split(","))
        i8.TUNED_INT8[(n, k)] = i8.Int8GemmConfig(*cfg)
    for key, cfg in data.get("int8_small", {}).items():
        n, k = (int(v) for v in key.split(","))
        i8.TUNED_INT8_SMALL[(n, k)] = i8.Int8GemmConfig(*cfg)
    for key, cfg in data.get("w4a8_int8", {}).items():
        n, k = (int(v) for v in key.split(","))
        i8.TUNED_W4A8_INT8[(n, k)] = i8.Int8GemmConfig(*cfg)
    for key, cfg in data.get("w4a8_int8_small", {}).items():
        n, k = (int(v) for v in key.split(","))
        i8.TUNED_W4A8_INT8_SMALL[(n, k)] = i8.Int8GemmConfig(*cfg)
    if data.get("vit_attn"):
        vk.TUNED_VIT_ATTN = vk.VitAttnConfig(*data["vit_attn"])
    loaded["attn"] = data.get("attn")
    loaded["attn_small"] = data.get("attn_small")
    loaded["prefix_attn"] = data.get("prefix_attn")
    loaded["prefix_attn_small"] = data.get("prefix_attn_small")
    loaded["counts"] = {
        "splitk": len(data.get("splitk", {})),
        "gemm": len(data.get("gemm", {})),
        "gemm_small": len(data.get("gemm_small", {})),
        "w4a8": len(data.get("w4a8", {})),
        "w4a8_small": len(data.get("w4a8_small", {})),
        "w4a16": len(data.get("w4a16", {})),
        "int8": len(data.get("int8", {})),
        "int8_small": len(data.get("int8_small", {})),
        "w4a8_int8": len(data.get("w4a8_int8", {})),
        "w4a8_int8_small": len(data.get("w4a8_int8_small", {})),
    }
    return loaded
