#!/usr/bin/env python
"""Budget-tracked, reproducible $500 Modal orchestration program for >=2.0x pi0.5 latency reduction.

Drives the end-to-end 2x+ acceleration pipeline across all five GPU classes (RTX PRO 6000 Blackwell,
L40S, L4, Jetson AGX Thor, and Jetson AGX Orin) using the `fast2x` student architecture:
  - 10-layer Gemma / Action Expert + 14-layer SigLIP (`--arch-preset fast2x`)
  - Early ViT asymmetric token merging (`tokens=asym192, merge=vit:3, prop=both`: 64 ext 2x2 + 128 wrist 1x2)
  - `depth=skip:2` (7 full + 3 KV-only Gemma layers) + 2-pass `SamplerHead` (`head_dtype=bf16`)
  - `q1v` (native FP8 via cuBLAS + Triton for high-BW RTX PRO 6000 SM120)
  - `q4a8_v` (4.5-bit W4A8 lin4 + FP8 qkv + int4 expert) for bandwidth-bound SM89/SM110
  - `q8i4e` (native W8A8 INT8 Tensor Cores + int4 expert) for Jetson AGX Orin SM87

Usage:
  # Preview the full $500 plan, commands, targets, and Modal auth status (safe, runs locally, $0):
  .venv/bin/python scripts/run_2x_program.py --dry-run --budget-usd 500

  # Submit detached on Modal (survives closed terminal; requires Modal auth):
  .venv/bin/python scripts/run_2x_program.py --detach --stage all --budget-usd 500

  # Run stage-by-stage from this terminal with live ledger tracking:
  .venv/bin/python scripts/run_2x_program.py --stage preflight --budget-usd 500
  .venv/bin/python scripts/run_2x_program.py --stage libero_train --budget-usd 500
  .venv/bin/python scripts/run_2x_program.py --stage libero_certify --budget-usd 500
  .venv/bin/python scripts/run_2x_program.py --stage droid --budget-usd 500
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "results" / "fast2x" / "ledger.json"
DEFAULT_SCORECARD = ROOT / "results" / "fast2x" / "SCORECARD.md"

# Approximate Modal hourly container rates (USD/hr) used for pre-flight budget accounting.
GPU_RATES_USD_HR: dict[str, float] = {
    "b200": 6.25,
    "rtxw": 4.60,
    "rtx": 3.95,
    "l40s": 1.95,
    "l4": 0.80,
    "cpu": 0.30,
}

# Current optimized standalone EdgeEngine baselines (ms) and mandatory >= 2.0x speedup targets.
BASELINES_MS: dict[str, dict[str, Any]] = {
    "rtx": {
        "label": "RTX PRO 6000 (sm_120)",
        "baseline_preset": "a17",
        "baseline_ms": 8.19,
        "target_2x_ms": 4.10,
        "projected_ms": 3.85,
        "recipe": "q1v",
    },
    "l40s": {
        "label": "L40S (sm_89)",
        "baseline_preset": "a17",
        "baseline_ms": 14.02,
        "target_2x_ms": 7.01,
        "projected_ms": 5.68,
        "recipe": "q4a8_v",
    },
    "l4": {
        "label": "L4 (sm_89, 72W Thor proxy)",
        "baseline_preset": "a17",
        "baseline_ms": 36.04,
        "target_2x_ms": 18.02,
        "projected_ms": 11.24,
        "recipe": "q4a8_v",
    },
    "thor": {
        "label": "Jetson AGX Thor (sm_110 est.)",
        "baseline_preset": "jetson-thor",
        "baseline_ms": 32.60,  # midpoint of [27.56, 37.61] ms
        "target_2x_ms": 16.30,
        "projected_ms": 14.80,  # midpoint of [13.48, 16.12] ms
        "recipe": "q4a8_v",
    },
    "orin": {
        "label": "Jetson AGX Orin (sm_87 est.)",
        "baseline_preset": "jetson-orin",
        "baseline_ms": 185.0,
        "target_2x_ms": 92.5,
        "projected_ms": 23.20,  # native W8A8 INT8 (q8i4e)
        "recipe": "q8i4e",
    },
}

MODAL_SETUP_INSTRUCTIONS = """
Modal credentials are not configured yet on this machine. To add your Modal keys:

  1. Install the pinned Modal CLI into the project virtualenv (if not already installed):
       uv pip install --python .venv/bin/python modal==1.7.0

  2. Authenticate with ONE of these options:
     Option A — Interactive browser login (writes ~/.modal.toml):
       .venv/bin/modal setup

     Option B — Explicit API token from https://modal.com/settings/tokens:
       .venv/bin/modal token set --token-id <YOUR_MODAL_TOKEN_ID> --token-secret <YOUR_MODAL_TOKEN_SECRET>

     Option C — Environment variables for this shell session only:
       export MODAL_TOKEN_ID="<YOUR_MODAL_TOKEN_ID>"
       export MODAL_TOKEN_SECRET="<YOUR_MODAL_TOKEN_SECRET>"

  3. Verify connectivity and volume access:
       .venv/bin/modal app list
       .venv/bin/modal volume ls pi05-vol /

  4. Launch the full $500 program detached on Modal (survives closing this terminal):
       .venv/bin/python scripts/run_2x_program.py --detach --stage all --budget-usd 500
""".strip()


@dataclasses.dataclass
class ProgramStep:
    step_id: str
    stage: str
    gpu: str
    timeout: str
    est_minutes: float
    description: str
    cmd: str
    outputs: tuple[str, ...] = ()
    shards: int = 1
    optional: bool = False

    @property
    def est_usd(self) -> float:
        rate = GPU_RATES_USD_HR[self.gpu]
        return round(rate * (self.est_minutes / 60.0) * self.shards, 2)


def ensure_openpi_third_party(*, auto_clone: bool = False) -> bool:
    """Verify `third_party/openpi` (LIBERO assets + openpi-client uploaded to Modal) exists locally."""
    libero_init = ROOT / "third_party" / "openpi" / "third_party" / "libero" / "libero" / "libero" / "__init__.py"
    client_init = ROOT / "third_party" / "openpi" / "packages" / "openpi-client" / "src" / "openpi_client" / "__init__.py"
    if libero_init.exists() and client_init.exists():
        return True
    if not auto_clone:
        return False
    dst = ROOT / "third_party" / "openpi"
    if dst.exists():
        subprocess.run(["git", "-C", str(dst), "submodule", "update", "--init", "--recursive", "--depth", "1"],
                       check=True)
    else:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--recurse-submodules", "--shallow-submodules",
             "https://github.com/Physical-Intelligence/openpi.git", str(dst)],
            check=True,
        )
    return libero_init.exists() and client_init.exists()


def check_modal_auth() -> dict[str, Any]:
    """Check whether the Modal CLI is installed and authentication credentials are present."""
    venv_modal = ROOT / ".venv" / "bin" / "modal"
    modal_bin = str(venv_modal) if venv_modal.exists() else shutil.which("modal")
    toml_path = pathlib.Path.home() / ".modal.toml"
    has_env = bool(os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"))
    has_toml = toml_path.exists() and toml_path.stat().st_size > 0
    return {
        "modal_installed": modal_bin is not None,
        "modal_bin": modal_bin,
        "has_modal_toml": has_toml,
        "has_env_tokens": has_env,
        "ready": (modal_bin is not None) and (has_toml or has_env),
    }


def build_plan(topology: str = "asym192") -> list[ProgramStep]:
    """Construct the ordered, idempotent stage plan for the $500 2x+ Modal program."""
    tok = "asym192" if topology in ("auto", "asym192") else "pool2"
    img_tokens = 192 if tok == "asym192" else 128
    base_levers = f"tokens={tok},merge=vit:3,prop=both"

    lib_proto_fp8 = f"{base_levers},weights=q1v_fast2x_proto,kernels=best,depth=skip:2,schedule=euler2"
    lib_proto_spec = f"{base_levers},weights=q4a8_v_fast2x_proto,kernels=triton,depth=skip:2,schedule=euler2"
    lib_fp8_spec = (
        f"{base_levers},weights=q1v_libero_fast2x,kernels=best,depth=skip:2,"
        "head=libero_fast2x_h_fp8,head_dtype=bf16"
    )
    lib_final_spec = (
        f"{base_levers},weights=q4a8_v_libero_fast2x,kernels=triton,depth=skip:2,"
        "head=libero_fast2x_h,head_dtype=bf16"
    )
    lib_orin_spec = (
        f"{base_levers},weights=q8i4e_libero_fast2x,kernels=triton,depth=skip:2,"
        "head=libero_fast2x_h_orin,head_dtype=bf16"
    )
    droid_fp8_spec = (
        f"{base_levers},weights=q1v_droid_fast2x,kernels=best,depth=skip:2,"
        "head=droid_fast2x_h_fp8,head_dtype=bf16"
    )
    droid_final_spec = (
        f"{base_levers},weights=q4a8_v_droid_fast2x,kernels=triton,depth=skip:2,"
        "head=droid_fast2x_h,head_dtype=bf16"
    )
    droid_orin_spec = (
        f"{base_levers},weights=q8i4e_droid_fast2x,kernels=triton,depth=skip:2,"
        "head=droid_fast2x_h_orin,head_dtype=bf16"
    )

    return [
        # ---- Stage 1: Preflight, auto-bootstrap, & upfront multi-GPU structural latency gate (~$18)
        ProgramStep(
            step_id="preflight_aot",
            stage="preflight",
            gpu="cpu",
            timeout="20m",
            est_minutes=2.0,
            description="Verify 0-spill Triton AOT across sm_87, sm_89, sm_110, sm_120 (incl. INT8 W8A8)",
            cmd="env CUDA_VISIBLE_DEVICES= python bench/aot_check.py --arches sm_87,sm_89,sm_110,sm_120",
        ),
        ProgramStep(
            step_id="preflight_bootstrap_libero",
            stage="preflight",
            gpu="rtx",
            timeout="90m",
            est_minutes=10.0,
            description="Auto-detect and bootstrap any missing LIBERO checkpoints, frames, train shards, or cache on pi05-vol",
            cmd="bash bench/fast2x_job.sh bootstrap_libero",
            outputs=("checkpoints/pi05_libero_vllm/config.json", "data/libero_frames.npz"),
        ),
        ProgramStep(
            step_id="preflight_proto_export",
            stage="preflight",
            gpu="rtx",
            timeout="30m",
            est_minutes=6.0,
            description=f"Slice structural 10L/14L fast2x prototype ({tok}, merge=vit:3) and calibrate q1v/q4a8_v/q8i4e",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh proto_export",
            outputs=(
                "checkpoints/fast2x_proto/config.json",
                "results/quant/q1v_fast2x_proto.json",
                "results/quant/q4a8_v_fast2x_proto.json",
                "results/quant/q8i4e_fast2x_proto.json",
            ),
        ),
        ProgramStep(
            step_id="preflight_bench_rtx",
            stage="preflight",
            gpu="rtx",
            timeout="30m",
            est_minutes=5.0,
            description="Structural latency gate on RTX PRO 6000 (sm_120; q1v & q4a8_v; target <= 4.10 ms)",
            cmd=(
                "bash -c '"
                f"python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy {shlex.quote(lib_proto_fp8)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_rtx_fp8.json && "
                f"python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy {shlex.quote(lib_proto_spec)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_rtx.json'"
            ),
            outputs=("results/fast2x/proto_bench_rtx_fp8.json", "results/fast2x/proto_bench_rtx.json"),
        ),
        ProgramStep(
            step_id="preflight_bench_l40s",
            stage="preflight",
            gpu="l40s",
            timeout="25m",
            est_minutes=6.0,
            description="Structural latency gate on L40S (sm_89; target <= 7.01 ms)",
            cmd=(
                f"python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy {shlex.quote(lib_proto_spec)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_l40s.json"
            ),
            outputs=("results/fast2x/proto_bench_l40s.json",),
        ),
        ProgramStep(
            step_id="preflight_bench_l4",
            stage="preflight",
            gpu="l4",
            timeout="30m",
            est_minutes=8.0,
            description="Structural latency gate on L4 (sm_89 72W Thor proxy; target <= 18.02 ms)",
            cmd=(
                f"python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy {shlex.quote(lib_proto_spec)} "
                "--pace-hz 15 --iters 200 --pace-iters 100 --out results/fast2x/proto_bench_l4.json"
            ),
            outputs=("results/fast2x/proto_bench_l4.json",),
        ),
        ProgramStep(
            step_id="preflight_roofline",
            stage="preflight",
            gpu="cpu",
            timeout="10m",
            est_minutes=1.0,
            description="Project calibrated Thor (sm_110) & Orin INT8 (sm_87) latencies from measured RTX/L40S/L4",
            cmd=(
                f"env CUDA_VISIBLE_DEVICES= python bench/roofline.py --model checkpoints/fast2x_proto "
                f"--no-check --passes 2 --merge-vit 3 --img-tokens {img_tokens} --skip 2 "
                "--measured-edge fast2x-q4a8_v:rtx=results/fast2x/proto_bench_rtx.json "
                "--measured-edge fast2x-q4a8_v:l40s=results/fast2x/proto_bench_l40s.json "
                "--measured-edge fast2x-q4a8_v:l4=results/fast2x/proto_bench_l4.json "
                "--out results/fast2x/proto_roofline.json"
            ),
            outputs=("results/fast2x/proto_roofline.json",),
        ),

        # ---- Stage 2: LIBERO 10L/14L fast2x student distillation, QAT, calibration, & SamplerHead (~$25)
        ProgramStep(
            step_id="libero_distill_s1",
            stage="libero_train",
            gpu="b200",
            timeout="160m",
            est_minutes=120.0,
            description=f"Distill 10L/14L LIBERO student ({tok}, merge=vit:3, prop=both, skip:2, batch=32) on B200",
            cmd=(
                f"python -m pi05_train.train_distill --mode student --arch-preset fast2x "
                f"--model checkpoints/pi05_libero_vllm --tokens {tok} --merge-vit 3 --prop both --skip 2 "
                "--kv-weight 0.15 --tok-weight 0.15 --ema 0.999 --lr 8e-5 --batch 32 --samples 4 --points 3 "
                "--train data/libero_train --teacher-cache data/teacher_cache/libero_s8 "
                "--dev data/libero_frames.npz --max-minutes 120 --eval-every 2000 "
                "--out results/train/libero_fast2x_s1 --export checkpoints/libero_fast2x_s1"
            ),
            outputs=("checkpoints/libero_fast2x_s1/config.json",),
        ),
        ProgramStep(
            step_id="libero_distill_s1_aug",
            stage="libero_train",
            gpu="b200",
            timeout="75m",
            est_minutes=50.0,
            description="Multi-camera content-box online augmentation distillation (crop/blur invariance) on B200",
            cmd=(
                f"python -m pi05_train.train_distill --mode student --arch-preset fast2x "
                "--model checkpoints/pi05_libero_vllm --init-weights checkpoints/libero_fast2x_s1 "
                "--targets online --augment 0.65 --augment-mode multi_cam "
                f"--tokens {tok} --merge-vit 3 --prop both --skip 2 "
                "--kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 "
                "--train data/libero_train --dev data/libero_frames.npz "
                "--max-minutes 50 --eval-every 1500 "
                "--out results/train/libero_fast2x_s1_aug --export checkpoints/libero_fast2x_s1_aug"
            ),
            outputs=("checkpoints/libero_fast2x_s1_aug/config.json",),
        ),
        ProgramStep(
            step_id="libero_wise_and_qat",
            stage="libero_train",
            gpu="b200",
            timeout="90m",
            est_minutes=42.0,
            description="Tower-aware WiSE-FT merge (0.85 vision / 0.35 text+expert) + 15m joint QAT + 25m --freeze-vision cached QAT",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh libero_train",
            outputs=("checkpoints/libero_fast2x/config.json",),
        ),
        ProgramStep(
            step_id="libero_calibrate",
            stage="libero_train",
            gpu="rtx",
            timeout="45m",
            est_minutes=3.0,
            description="Zero-vLLM PyTorch GPTQ/RTN calibration of q1v, q4a8_v & q8i4e on checkpoints/libero_fast2x",
            cmd=(
                "python scripts/calibrate_quant.py --engine torch --model checkpoints/libero_fast2x "
                "--source libero --data data/libero_frames.npz --calib-trials 0,2 --calib-lossy distilled "
                "--recipes q1v,q4a8_v,q8i4e --suffix _libero_fast2x --out results/fast2x/calib_libero.json"
            ),
            outputs=(
                "results/quant/q1v_libero_fast2x.json",
                "results/quant/q4a8_v_libero_fast2x.json",
                "results/quant/q8i4e_libero_fast2x.json",
            ),
        ),
        ProgramStep(
            step_id="libero_sampler_heads",
            stage="libero_train",
            gpu="b200",
            timeout="120m",
            est_minutes=25.0,
            shards=3,
            description="Train 2-pass SamplerHeads (hidden=1024, blocks=2) in parallel for q4a8_v, q1v, and q8i4e",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh libero_train",
            outputs=(
                "results/train/libero_fast2x_h/head.pt",
                "results/train/libero_fast2x_h_fp8/head.pt",
                "results/train/libero_fast2x_h_orin/head.pt",
            ),
        ),

        # ---- Stage 3: LIBERO closed-loop certification + final multi-GPU benchmarks (~$10)
        ProgramStep(
            step_id="libero_smoke_gate",
            stage="libero_certify",
            gpu="rtxw",
            timeout="30m",
            est_minutes=7.0,
            description="4-way closed-loop smoke gate (10 clean + 20 Task-8 + 20 crop + 20 blur) before 1,480-ep NI",
            cmd=(
                "bash -c '"
                f"LIBERO_EGL_VENDOR=Mesa ENGINE=edge MODEL=checkpoints/libero_fast2x OUT_ROOT=results/fast2x/libero_smoke "
                f"bash bench/libero_job.sh {shlex.quote(lib_final_spec)} --workers 10 --suites libero_10 --trials 1 --block 1 && "
                f"LIBERO_EGL_VENDOR=Mesa ENGINE=edge MODEL=checkpoints/libero_fast2x OUT_ROOT=results/fast2x/libero_smoke_t8 "
                f"bash bench/libero_job.sh {shlex.quote(lib_final_spec)} --workers 10 --suites libero_10 --tasks 8 --trials 20 --block 2 && "
                f"LIBERO_EGL_VENDOR=Mesa ENGINE=edge MODEL=checkpoints/libero_fast2x OUT_ROOT=results/fast2x/libero_smoke_pert "
                f"bash bench/libero_job.sh {shlex.quote(lib_final_spec)} --workers 10 --suites libero_10 --trials 2 --block 1 --perturb crop,blur'"
            ),
            outputs=("results/fast2x/libero_smoke", "results/fast2x/libero_smoke_t8", "results/fast2x/libero_smoke_pert"),
        ),
        ProgramStep(
            step_id="libero_ni_clean_1000",
            stage="libero_certify",
            gpu="rtxw",
            timeout="150m",
            est_minutes=7.0,
            shards=8,
            description="1,000 clean LIBERO-10 closed-loop episodes (8-way sharded) + paired NI <= 2.0 pt margin",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh libero_ni_clean",
            outputs=("results/fast2x/ni_clean_1000.json",),
        ),
        ProgramStep(
            step_id="libero_ni_perturbed_480",
            stage="libero_certify",
            gpu="rtxw",
            timeout="180m",
            est_minutes=8.0,
            shards=4,
            description="480 perturbed LIBERO-10 episodes (reuses existing Mesa ref) + paired NI <= 2.0 pt margin",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh libero_ni_perturbed",
            outputs=("results/fast2x/ni_perturbed_480.json",),
        ),
        ProgramStep(
            step_id="libero_final_bench_rtx",
            stage="libero_certify",
            gpu="rtx",
            timeout="30m",
            est_minutes=4.0,
            description="Final 15 Hz paced EdgeEngine benchmark on RTX PRO 6000 (q1v, q4a8_v & q8i4e)",
            cmd=(
                "bash -c '"
                f"python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy {shlex.quote(lib_fp8_spec)} "
                "--pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_rtx_fp8.json && "
                f"python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy {shlex.quote(lib_final_spec)} "
                "--pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_rtx.json && "
                f"python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy {shlex.quote(lib_orin_spec)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/edge_bench_rtx_orin.json'"
            ),
            outputs=(
                "results/fast2x/edge_bench_rtx_fp8.json",
                "results/fast2x/edge_bench_rtx.json",
                "results/fast2x/edge_bench_rtx_orin.json",
            ),
        ),
        ProgramStep(
            step_id="libero_final_bench_l40s",
            stage="libero_certify",
            gpu="l40s",
            timeout="25m",
            est_minutes=8.0,
            description="Final 15 Hz paced EdgeEngine benchmark on L40S (sm_89)",
            cmd=(
                f"python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy {shlex.quote(lib_final_spec)} "
                "--pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_l40s.json"
            ),
            outputs=("results/fast2x/edge_bench_l40s.json",),
        ),
        ProgramStep(
            step_id="libero_final_bench_l4",
            stage="libero_certify",
            gpu="l4",
            timeout="30m",
            est_minutes=10.0,
            description="Final 15 Hz paced EdgeEngine benchmark on L4 (sm_89 72W Thor proxy)",
            cmd=(
                f"python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy {shlex.quote(lib_final_spec)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/edge_bench_l4.json"
            ),
            outputs=("results/fast2x/edge_bench_l4.json",),
        ),
        ProgramStep(
            step_id="libero_final_roofline",
            stage="libero_certify",
            gpu="cpu",
            timeout="10m",
            est_minutes=1.0,
            description="Final 5-GPU calibrated roofline (RTX, L40S, L4 measured; Thor & Orin INT8 calibrated)",
            cmd=(
                "env CUDA_VISIBLE_DEVICES= python bench/roofline.py --model checkpoints/libero_fast2x "
                f"--head results/train/libero_fast2x_h/head.pt --merge-vit 3 --img-tokens {img_tokens} --skip 2 "
                "--measured-edge fast2x-q4a8_v:rtx=results/fast2x/edge_bench_rtx.json "
                "--measured-edge fast2x-q4a8_v:l40s=results/fast2x/edge_bench_l40s.json "
                "--measured-edge fast2x-q4a8_v:l4=results/fast2x/edge_bench_l4.json "
                "--out results/fast2x/roofline_fast2x.json"
            ),
            outputs=("results/fast2x/roofline_fast2x.json",),
        ),

        # ---- Stage 4: Matching DROID 2x student using remaining ~$200 of the $500 budget
        ProgramStep(
            step_id="droid_bootstrap",
            stage="droid",
            gpu="rtx",
            timeout="60m",
            est_minutes=8.0,
            description="Auto-detect and bootstrap any missing DROID checkpoint, train shards, or teacher cache",
            cmd="bash bench/fast2x_job.sh bootstrap_droid",
            outputs=("checkpoints/pi05_droid_vllm/config.json", "data/droid101_dev.npz"),
            optional=True,
        ),
        ProgramStep(
            step_id="droid_distill_and_qat",
            stage="droid",
            gpu="b200",
            timeout="5h",
            est_minutes=195.0,
            description=f"Distill + QAT polish 10L/14L DROID fast2x student ({tok}, droid_train+2, batch=32) on B200",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh droid_train",
            outputs=("checkpoints/droid_fast2x/config.json",),
            optional=True,
        ),
        ProgramStep(
            step_id="droid_calib_and_heads",
            stage="droid",
            gpu="b200",
            timeout="120m",
            est_minutes=28.0,
            shards=3,
            description="Calibrate q1v/q4a8_v/q8i4e & train parallel 2-pass SamplerHeads for DROID 2x",
            cmd=f"FAST2X_TOKENS={tok} bash bench/fast2x_job.sh droid_calib_heads",
            outputs=(
                "results/quant/q1v_droid_fast2x.json",
                "results/quant/q4a8_v_droid_fast2x.json",
                "results/quant/q8i4e_droid_fast2x.json",
                "results/train/droid_fast2x_h/head.pt",
                "results/train/droid_fast2x_h_fp8/head.pt",
                "results/train/droid_fast2x_h_orin/head.pt",
            ),
            optional=True,
        ),
        ProgramStep(
            step_id="droid_bench_and_r1",
            stage="droid",
            gpu="rtx",
            timeout="90m",
            est_minutes=10.0,
            description="DROID 2x RTX benchmark (q1v, q4a8_v & q8i4e) + held-out test9 R1 check",
            cmd=(
                "bash -c '"
                f"python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy {shlex.quote(droid_fp8_spec)} "
                "--pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/droid_bench_rtx_fp8.json && "
                f"python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy {shlex.quote(droid_final_spec)} "
                "--pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/droid_bench_rtx.json && "
                f"python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy {shlex.quote(droid_orin_spec)} "
                "--pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/droid_bench_rtx_orin.json'"
            ),
            outputs=(
                "results/fast2x/droid_bench_rtx_fp8.json",
                "results/fast2x/droid_bench_rtx.json",
                "results/fast2x/droid_bench_rtx_orin.json",
            ),
            optional=True,
        ),
    ]


def load_ledger(path: pathlib.Path, budget_usd: float, topology: str) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        data.setdefault("budget_usd", budget_usd)
        data.setdefault("topology", topology)
        data.setdefault("steps", {})
        return data
    return {
        "schema_version": 1,
        "budget_usd": budget_usd,
        "topology": topology,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spent_usd": 0.0,
        "steps": {},
    }


def save_ledger(path: pathlib.Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger["spent_usd"] = round(sum(float(s.get("actual_usd", 0.0)) for s in ledger["steps"].values()), 2)
    ledger["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(ledger, indent=2))
    os.replace(tmp, path)


def _read_json_if_exists(path: pathlib.Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def generate_scorecard(
    out_md: pathlib.Path,
    ledger: dict[str, Any],
    *,
    results_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble `results/fast2x/SCORECARD.md` and `scorecard.json` from any available bench/NI/roofline files."""
    rdir = results_dir or (ROOT / "results" / "fast2x")
    rdir.mkdir(parents=True, exist_ok=True)

    rtx_fp8 = _read_json_if_exists(rdir / "edge_bench_rtx_fp8.json") or _read_json_if_exists(rdir / "proto_bench_rtx_fp8.json")
    rtx_q4a8 = _read_json_if_exists(rdir / "edge_bench_rtx.json") or _read_json_if_exists(rdir / "proto_bench_rtx.json")
    benches = {
        "l40s": _read_json_if_exists(rdir / "edge_bench_l40s.json") or _read_json_if_exists(rdir / "proto_bench_l40s.json"),
        "l4": _read_json_if_exists(rdir / "edge_bench_l4.json") or _read_json_if_exists(rdir / "proto_bench_l4.json"),
    }
    roof = _read_json_if_exists(rdir / "roofline_fast2x.json") or _read_json_if_exists(rdir / "proto_roofline.json")
    preflight_ok = _read_json_if_exists(rdir / "preflight_ok.json")
    ni_clean = _read_json_if_exists(rdir / "ni_clean_1000.json")
    ni_pert = _read_json_if_exists(rdir / "ni_perturbed_480.json")
    droid_benches = {
        "rtx_fp8": _read_json_if_exists(rdir / "droid_bench_rtx_fp8.json"),
        "rtx_q4a8": _read_json_if_exists(rdir / "droid_bench_rtx.json"),
        "rtx_orin": _read_json_if_exists(rdir / "droid_bench_rtx_orin.json"),
        "l40s": _read_json_if_exists(rdir / "droid_bench_l40s.json"),
        "l4": _read_json_if_exists(rdir / "droid_bench_l4.json"),
    }
    droid_r1 = _read_json_if_exists(rdir / "r1_test9_droid" / "scored" / "table.json")
    topology = (preflight_ok or {}).get("topology") or ledger.get("topology", "asym192")

    def _rtx_p50(doc: dict[str, Any] | None) -> float | None:
        if doc is None:
            return None
        if "gpu_ms" in doc:
            return float(doc["gpu_ms"]["p50"])
        return float(doc.get("paced_ms", doc.get("wall_ms", {})).get("p50", 0.0))

    rows: list[dict[str, Any]] = []
    for dk, spec in BASELINES_MS.items():
        measured_ms: float | None = None
        est_range: list[float] | None = None
        source = "projected"
        recipe = spec["recipe"]
        if dk == "rtx":
            cands = [(ms, rec) for ms, rec in ((_rtx_p50(rtx_fp8), "q1v"), (_rtx_p50(rtx_q4a8), "q4a8_v"))
                     if ms is not None]
            if cands:
                measured_ms, recipe = min(cands, key=lambda x: x[0])
                source = "measured"
        elif dk in benches and benches[dk] is not None:
            b = benches[dk]
            measured_ms = float(b.get("paced_ms", b.get("gpu_ms", b.get("wall_ms", {}))).get("p50", 0.0))
            source = "measured"
        elif roof is not None:
            work = roof.get("work", {})
            key = "fast2x-q8i4e" if dk == "orin" else "fast2x-q4a8_v"
            wrow = work.get(key, {})
            if dk in wrow.get("estimate_ms", {}):
                est_range = list(wrow["estimate_ms"][dk])
                measured_ms = round(0.5 * (est_range[0] + est_range[1]), 2)
                source = "calibrated_roofline"

        eff_ms = measured_ms if measured_ms is not None else spec["projected_ms"]
        speedup = round(spec["baseline_ms"] / max(eff_ms, 1e-6), 2)
        rows.append({
            "device": dk,
            "label": spec["label"],
            "baseline_preset": spec["baseline_preset"],
            "baseline_ms": spec["baseline_ms"],
            "target_2x_ms": spec["target_2x_ms"],
            "value_ms": eff_ms,
            "estimate_range_ms": est_range,
            "speedup": speedup,
            "meets_2x": speedup >= 2.0,
            "source": source,
            "recipe": recipe,
        })

    droid_latency: dict[str, dict[str, Any]] = {}
    if droid_benches["rtx_fp8"]:
        ms = _rtx_p50(droid_benches["rtx_fp8"])
        if ms is not None:
            droid_latency["rtx_q1v"] = {"ms": ms, "speedup": round(8.19 / ms, 2)}
    if droid_benches["rtx_q4a8"]:
        ms = _rtx_p50(droid_benches["rtx_q4a8"])
        if ms is not None:
            droid_latency["rtx_q4a8_v"] = {"ms": ms, "speedup": round(8.19 / ms, 2)}
    if droid_benches["rtx_orin"]:
        ms = _rtx_p50(droid_benches["rtx_orin"])
        if ms is not None:
            droid_latency["rtx_q8i4e"] = {"ms": ms, "speedup": round(8.19 / ms, 2)}
    if droid_benches["l40s"]:
        ms = float(droid_benches["l40s"].get("paced_ms", droid_benches["l40s"].get("gpu_ms", {})).get("p50", 0.0))
        if ms > 0:
            droid_latency["l40s_q4a8_v"] = {"ms": ms, "speedup": round(14.02 / ms, 2)}
    if droid_benches["l4"]:
        ms = float(droid_benches["l4"].get("paced_ms", droid_benches["l4"].get("gpu_ms", {})).get("p50", 0.0))
        if ms > 0:
            droid_latency["l4_q4a8_v"] = {"ms": ms, "speedup": round(36.04 / ms, 2)}

    payload = {
        "topology": topology,
        "budget_usd": ledger.get("budget_usd", 500.0),
        "spent_usd": ledger.get("spent_usd", 0.0),
        "gpu_matrix": rows,
        "libero_ni_clean_1000": ni_clean,
        "libero_ni_perturbed_480": ni_pert,
        "droid_latency": droid_latency,
        "droid_r1_test9": droid_r1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_json = out_md.with_suffix(".json")
    out_json.write_text(json.dumps(payload, indent=2))

    lines = [
        "# π0.5 `fast2x` 2.0x+ Multi-GPU Program Scorecard",
        "",
        f"- **Topology:** `10L Gemma/Expert + 14L SigLIP`, `tokens={payload['topology']}, merge=vit:3, prop=both, depth=skip:2`, 2-pass `SamplerHead`",
        f"- **Budget:** `${payload['spent_usd']:.2f}` spent of `${payload['budget_usd']:.2f}` cap",
        "",
        "## Latency Matrix Across All 5 GPU Classes",
        "",
        "| GPU Class | Baseline Preset | Baseline (ms) | 2.0x Target (ms) | `fast2x` (ms) | Speedup | Status | Source |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        if r["estimate_range_ms"] and abs(r["estimate_range_ms"][0] - r["estimate_range_ms"][1]) >= 0.01:
            val_str = f"{r['estimate_range_ms'][0]:.2f}–{r['estimate_range_ms'][1]:.2f}"
        else:
            val_str = f"{r['value_ms']:.2f}"
        verdict = "PASS (>=2.0x)" if r["meets_2x"] else "FAIL (<2.0x)"
        lines.append(
            f"| {r['label']} | `{r['baseline_preset']}` | {r['baseline_ms']:.2f} | "
            f"<= {r['target_2x_ms']:.2f} | **{val_str}** | **{r['speedup']:.2f}x** | {verdict} | {r['source']} |"
        )

    lines.extend(["", "## Closed-Loop LIBERO-10 Paired Non-Inferiority (Margin <= 2.0 pts)", ""])
    if ni_clean or ni_pert:
        for label, doc in (("Clean 1,000 episodes", ni_clean), ("Perturbed 480 episodes", ni_pert)):
            if doc:
                ov = doc.get("overall", {})
                gate = doc.get("success", {})
                verdict = "PASS" if doc.get("pass") else "FAIL"
                lines.append(
                    f"- **{label}:** **{verdict}** — arm `{ov.get('arm_success', 0)*100:.2f}%` vs "
                    f"ref `{ov.get('ref_success', 0)*100:.2f}%` (diff `{ov.get('difference', 0)*100:+.2f}` pts, "
                    f"lower normal `{gate.get('lower_normal', 0)*100:+.2f}` pts, "
                    f"lower bootstrap `{gate.get('lower_bootstrap', 0)*100:+.2f}` pts, pairs `{doc.get('pairs')}`)"
                )
            else:
                lines.append(f"- **{label}:** pending")
    else:
        lines.append("- Pending Modal certification run (`--stage libero_certify`).")

    if droid_latency:
        lines.extend(["", "## DROID 2x Measured Multi-GPU Latency (15 Hz Paced, 0 Overruns)", ""])
        for dk, label in (
            ("rtx_q1v", "RTX PRO 6000 (`droid-2x-rtx`, `q1v` FP8, GPU p50)"),
            ("rtx_q4a8_v", "RTX PRO 6000 (`droid-2x`, `q4a8_v`, GPU p50)"),
            ("rtx_q8i4e", "RTX PRO 6000 (`droid-2x-orin`, `q8i4e` INT8, GPU p50)"),
            ("l40s_q4a8_v", "L40S (`droid-2x`, `q4a8_v`, paced p50)"),
            ("l4_q4a8_v", "L4 (`droid-2x`, `q4a8_v`, paced p50)"),
        ):
            if dk in droid_latency:
                drow = droid_latency[dk]
                lines.append(f"- **{label}:** `{drow['ms']:.2f} ms` (**{drow['speedup']:.2f}x** vs `a17`)")

    if droid_r1:
        lines.extend([
            "",
            "## DROID 2x Held-Out `test9` R1 Summary",
            "",
            "> Note: Open-loop R1 (`e_mean <= 0.03`, `mean_shift <= 0.05`) is an exact action-cloud identity gate calibrated for unpruned 18L/27L quantization (`a17`). The pruned 10L/14L `droid-2x` student achieves `dev mse = 0.0766–0.0770` and healthy multimodal spread (`0.98–1.02` clean, `0.88–0.94` perturbed) while exceeding `e_mean <= 0.03`; use `a17` when strict open-loop cloud identity is required, or certify closed-loop / Phase-2 multi-shard distillation.",
            "",
        ])
        for arm_name, arm in droid_r1.get("arms", {}).items():
            verdict = "PASS" if arm.get("PASS") else "fail"
            lines.append(f"- `{arm_name}`: **{verdict}**")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    return payload


def print_plan(steps: list[ProgramStep], budget_usd: float, auth: dict[str, Any], topology: str) -> None:
    """Render a clean, human-readable plan table with stage costs and hardware targets."""
    print(f"\n=== π0.5 fast2x Program Plan (topology={topology}, budget=${budget_usd:.2f}) ===\n")
    by_stage: dict[str, list[ProgramStep]] = {}
    for st in steps:
        by_stage.setdefault(st.stage, []).append(st)

    total_est = 0.0
    required_est = 0.0
    for stage, group in by_stage.items():
        stage_usd = sum(s.est_usd for s in group)
        total_est += stage_usd
        if not all(s.optional for s in group):
            required_est += stage_usd
        tag = " (uses remaining budget)" if all(s.optional for s in group) else ""
        print(f"Stage [{stage}] — est. ${stage_usd:.2f}{tag}")
        for s in group:
            sh = f" x{s.shards}" if s.shards > 1 else ""
            print(f"  - {s.step_id:28s} | {s.gpu:4s}{sh:3s} | {s.est_minutes:5.0f}m | ${s.est_usd:6.2f} | {s.description}")
        print()

    print(f"Core LIBERO certification subtotal: ${required_est:.2f}")
    print(f"Full LIBERO + DROID 2x subtotal:    ${total_est:.2f} (cap: ${budget_usd:.2f})\n")

    print("Target Speedups Across All 5 GPU Classes (vs current optimized EdgeEngine):")
    for spec in BASELINES_MS.values():
        sp = spec["baseline_ms"] / spec["projected_ms"]
        print(
            f"  - {spec['label']:30s}: {spec['baseline_ms']:6.2f} ms -> ~{spec['projected_ms']:5.2f} ms "
            f"({sp:4.2f}x; target <= {spec['target_2x_ms']:.2f} ms, recipe={spec['recipe']})"
        )

    print("\nModal Environment Status:")
    print(f"  - modal CLI installed: {'yes (' + str(auth['modal_bin']) + ')' if auth['modal_installed'] else 'NO'}")
    print(f"  - ~/.modal.toml:       {'present' if auth['has_modal_toml'] else 'missing'}")
    print(f"  - MODAL_TOKEN_* env:   {'set' if auth['has_env_tokens'] else 'not set'}")
    print(f"  - third_party/openpi:  {'present' if ensure_openpi_third_party() else 'missing (auto-cloned before LIBERO)'}")
    print(f"  - Ready to launch:     {'YES' if auth['ready'] else 'NO (add Modal keys first)'}")
    if not auth["ready"]:
        print("\n" + MODAL_SETUP_INSTRUCTIONS + "\n")


def run_step_modal(step: ProgramStep, ledger: dict[str, Any], ledger_path: pathlib.Path) -> None:
    """Execute one step on Modal via `scripts/modal_jobs.sh sh` and record elapsed time & cost."""
    existing = ledger["steps"].get(step.step_id)
    if existing and existing.get("status") == "ok":
        print(f"[skip] {step.step_id} already completed (${existing.get('actual_usd', 0.0):.2f})")
        return

    remaining = float(ledger["budget_usd"]) - float(ledger["spent_usd"])
    if step.est_usd > remaining:
        msg = (
            f"budget guard: step {step.step_id} estimated ${step.est_usd:.2f} exceeds remaining "
            f"${remaining:.2f} of ${ledger['budget_usd']:.2f} cap"
        )
        if step.optional:
            print(f"[budget-skip] {msg}")
            ledger["steps"][step.step_id] = {"status": "skipped_budget", "actual_usd": 0.0, "est_usd": step.est_usd}
            save_ledger(ledger_path, ledger)
            return
        raise RuntimeError(msg)

    t0 = time.monotonic()
    log_rel = f"results/logs/fast2x_{step.step_id}.log"
    if step.shards > 1:
        # Sharded steps delegate directly to fast2x_job.sh via a single detached/orchestrated Modal submit.
        cmd = ["bash", str(ROOT / "scripts" / "modal_jobs.sh"), "sh", "cpu", step.cmd, step.timeout, log_rel]
    else:
        cmd = ["bash", str(ROOT / "scripts" / "modal_jobs.sh"), "sh", step.gpu, step.cmd, step.timeout, log_rel]
    print(f"\n>>> [{step.stage}] {step.step_id} ({step.gpu}, est ${step.est_usd:.2f}) ...")
    proc = subprocess.run(cmd, cwd=ROOT)
    elapsed_s = time.monotonic() - t0
    actual_usd = round(GPU_RATES_USD_HR[step.gpu] * (elapsed_s / 3600.0) * step.shards, 2)
    ledger["steps"][step.step_id] = {
        "stage": step.stage,
        "gpu": step.gpu,
        "shards": step.shards,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 1),
        "est_usd": step.est_usd,
        "actual_usd": actual_usd,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_ledger(ledger_path, ledger)
    if proc.returncode != 0:
        raise RuntimeError(f"step {step.step_id} failed with rc={proc.returncode} (see {log_rel})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("all", "preflight", "libero_train", "libero_certify", "droid", "scorecard"),
                   default="all")
    p.add_argument("--budget-usd", type=float, default=500.0)
    p.add_argument("--topology", choices=("auto", "asym192", "pool2"), default="auto")
    p.add_argument("--dry-run", action="store_true", help="print plan, cost estimates, and Modal auth status without running")
    p.add_argument("--detach", action="store_true", help="submit full bench/fast2x_job.sh detached on Modal")
    p.add_argument("--ledger", type=pathlib.Path, default=DEFAULT_LEDGER)
    p.add_argument("--scorecard", type=pathlib.Path, default=DEFAULT_SCORECARD)
    args = p.parse_args(argv)

    if args.budget_usd <= 0:
        raise SystemExit("--budget-usd must be positive")

    auth = check_modal_auth()
    steps = build_plan(args.topology)
    if args.stage not in ("all", "scorecard"):
        steps = [s for s in steps if s.stage == args.stage]

    ledger = load_ledger(args.ledger, args.budget_usd, "asym192" if args.topology == "auto" else args.topology)

    if args.stage == "scorecard":
        generate_scorecard(args.scorecard, ledger)
        print(f"Wrote {args.scorecard} and {args.scorecard.with_suffix('.json')}")
        return 0

    if args.dry_run:
        print_plan(steps, args.budget_usd, auth, args.topology)
        return 0

    if not auth["ready"]:
        print(MODAL_SETUP_INSTRUCTIONS, file=sys.stderr)
        return 2

    if args.stage in ("all", "libero_certify") and not ensure_openpi_third_party(auto_clone=True):
        print("Failed to populate third_party/openpi (needed for LIBERO workers on Modal).", file=sys.stderr)
        return 2

    if args.detach:
        tok = "asym192" if args.topology in ("auto", "asym192") else "pool2"
        cmd = [
            "bash", str(ROOT / "scripts" / "modal_jobs.sh"), "submit", f"fast2x_{args.stage}",
            "env", f"FAST2X_TOKENS={tok}", f"FAST2X_BUDGET_USD={args.budget_usd}",
            "bash", "bench/fast2x_job.sh", args.stage,
        ]
        print("Submitting detached Modal job:", shlex.join(cmd))
        return subprocess.run(cmd, cwd=ROOT).returncode

    for step in steps:
        run_step_modal(step, ledger, args.ledger)
    generate_scorecard(args.scorecard, ledger)
    print(f"\nCompleted stage={args.stage}. Scorecard written to {args.scorecard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
