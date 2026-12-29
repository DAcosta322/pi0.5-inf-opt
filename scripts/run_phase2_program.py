#!/usr/bin/env python
"""Budget-tracked, reproducible Phase-2 (`fast3x`) Modal orchestration program for >=3.0x pi0.5 acceleration.

Drives the end-to-end 3x+ acceleration pipeline across all five GPU classes (RTX PRO 6000 Blackwell,
L40S, L4, Jetson AGX Thor, and Jetson AGX Orin) using the certified `fast3x_asym` student architecture:
  - 9-layer Gemma / Action Expert + 12-layer SigLIP (`--arch-preset fast3x_asym`, exact subset of `fast2x`)
  - 50% Gemma MLP width pruning (`--ffn-keep 8192 --ffn-ls`, fp64 least-squares down_proj refit)
  - Early ViT asymmetric merging (`tokens=asym192, merge=vit:3, prop=both`: 64 ext 2x2 + 128 wrist 1x2)
  - Fused `patch_embed`, 2-camera `vit_attention_varlen`, and 3-layer norm-folded KV-only tail (`depth=skip:2`)
  - Full-coverage quantization: `q1v_p2` (all FP8 + int4 expert; certified on RTX/L40S/L4/Thor), `q4a8_p2`
    (lin4 MLPs + FP8 attn/proj + int4 expert), and `q4i8` (W4A8-INT8 Tensor Cores `int4_g128 x int8_token`
    + int8 attn/proj + int4 expert; certified on Jetson AGX Orin)
  - Compact 1-pass MeanFlow + per-dim noise-scaled `SamplerHead(hidden=384, heads=6, blocks=1)` (2-pass fallback)

Usage:
  .venv/bin/python scripts/run_phase2_program.py --dry-run --budget-usd 500
  .venv/bin/python scripts/run_phase2_program.py --detach --stage preflight --budget-usd 500
  .venv/bin/python scripts/run_phase2_program.py --detach --stage all --budget-usd 500
  .venv/bin/python scripts/run_phase2_program.py --stage scorecard
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_2x_program import (  # noqa: E402
    GPU_RATES_USD_HR,
    MODAL_SETUP_INSTRUCTIONS,
    check_modal_auth,
    ensure_openpi_third_party,
)

DEFAULT_LEDGER = ROOT / "results" / "fast3x" / "ledger.json"
DEFAULT_SCORECARD = ROOT / "results" / "fast3x" / "SCORECARD.md"

# Original standalone EdgeEngine baselines (ms), Phase-1 (`fast2x`) achieved, and mandatory Phase-2 >=3.0x targets.
BASELINES_3X_MS: dict[str, dict[str, Any]] = {
    "rtx": {
        "label": "RTX PRO 6000 (sm_120)",
        "baseline_preset": "a17",
        "baseline_ms": 8.19,
        "phase1_ms": 3.85,
        "target_3x_ms": 2.73,
        "projected_ms": 2.10,
        "recipe": "q1v_p2",
    },
    "l40s": {
        "label": "L40S (sm_89)",
        "baseline_preset": "a17",
        "baseline_ms": 14.02,
        "phase1_ms": 5.68,
        "target_3x_ms": 4.67,
        "projected_ms": 3.25,
        "recipe": "q1v_p2",
    },
    "l4": {
        "label": "L4 (sm_89, 72W Thor proxy)",
        "baseline_preset": "a17",
        "baseline_ms": 36.04,
        "phase1_ms": 11.24,
        "target_3x_ms": 12.01,
        "projected_ms": 6.10,
        "recipe": "q1v_p2",
    },
    "thor": {
        "label": "Jetson AGX Thor (sm_110 est.)",
        "baseline_preset": "jetson-thor",
        "baseline_ms": 32.60,
        "phase1_ms": 14.80,
        "target_3x_ms": 10.87,
        "projected_ms": 7.50,
        "recipe": "q1v_p2",
    },
    "orin": {
        "label": "Jetson AGX Orin (sm_87 est.)",
        "baseline_preset": "jetson-orin",
        "baseline_ms": 185.00,
        "phase1_ms": 23.20,
        "target_3x_ms": 61.67,
        "goal_10x_ms": 18.50,
        "projected_ms": 14.50,
        "recipe": "q4i8",
    },
}


@dataclasses.dataclass
class Phase2Step:
    step_id: str
    stage: str
    gpu: str
    timeout: str
    est_minutes: float
    description: str
    shards: int = 1

    @property
    def est_usd(self) -> float:
        return round(GPU_RATES_USD_HR[self.gpu] * (self.est_minutes / 60.0) * self.shards, 2)


def build_plan() -> list[Phase2Step]:
    """Construct the ordered, idempotent stage plan for the Phase-2 `fast3x` Modal program."""
    return [
        # Stage 1: Preflight, small-M tuning, & 5-GPU >=3.0x latency gate (~$6)
        Phase2Step("preflight_aot", "preflight", "cpu", "20m", 2.0,
                   "4-arch 0-spill Triton AOT check (sm_87, sm_89, sm_110, sm_120 incl. W4A8-INT8 & fused kernels)"),
        Phase2Step("preflight_proto_export", "preflight", "rtx", "40m", 5.0,
                   "Export FFN=8192 prototype, dummy compact heads (h1/h2), and calibrate 4 recipes"),
        Phase2Step("preflight_tune_rtx", "preflight", "rtx", "40m", 10.0,
                   "Small-M Triton tile autotuning (M_vit=192, M_pre=256, FFN=8192) -> sm120_rtx.json"),
        Phase2Step("preflight_tune_l40s", "preflight", "l40s", "40m", 13.0,
                   "Small-M Triton tile autotuning -> sm89_l40s.json"),
        Phase2Step("preflight_tune_l4", "preflight", "l4", "45m", 17.0,
                   "Small-M Triton tile autotuning -> sm89_l4.json"),
        Phase2Step("preflight_bench_rtx", "preflight", "rtx", "40m", 6.0,
                   "Benchmark 1-pass & 2-pass proto on RTX PRO 6000 (q1v_p2, q4a8_p2, q4i8, q4nv_v; target <=2.73 ms)"),
        Phase2Step("preflight_bench_l40s", "preflight", "l40s", "35m", 6.0,
                   "Benchmark 1-pass & 2-pass proto on L40S (target <=4.67 ms)"),
        Phase2Step("preflight_bench_l4", "preflight", "l4", "45m", 8.0,
                   "Benchmark 1-pass & 2-pass proto on L4 (target <=12.01 ms)"),
        Phase2Step("preflight_roofline_gate", "preflight", "cpu", "10m", 1.0,
                   "Calibrated Thor (<=10.87 ms) & Orin W4A8-INT8 (<=61.67 ms) roofline + hard >=3.0x gate"),

        # Stage 2: LIBERO fast3x_asym progressive warm-start, WiSE-FT, q1v_p2 QAT, calibration & compact heads (~$31)
        Phase2Step("libero_3x_s1", "libero_train", "b200", "120m", 80.0,
                   "Progressive warm-start fast2x_s1 -> 9L/12L asym192 FFN=8192 --ffn-ls + MeanFlow(0.35)+Energy(0.05)"),
        Phase2Step("libero_3x_s1_aug", "libero_train", "b200", "70m", 40.0,
                   "Multi-camera content-box online augmentation distillation (crop/blur invariance) on B200"),
        Phase2Step("libero_3x_wise", "libero_train", "cpu", "15m", 2.0,
                   "Tower-aware WiSE-FT merge (0.85 vision / 0.35 Gemma+Expert)"),
        Phase2Step("libero_3x_qat", "libero_train", "b200", "80m", 40.0,
                   "15m joint online QAT (q1v_p2) + 25m --freeze-vision cached QAT (MeanFlow=0.50, Energy=0.05)"),
        Phase2Step("libero_3x_calib", "libero_train", "rtx", "45m", 5.0,
                   "Zero-vLLM PyTorch calibration of q1v_p2, q4a8_p2, and GPTQ q4i8 on checkpoints/libero_fast3x"),
        Phase2Step("libero_3x_heads", "libero_train", "b200", "120m", 25.0,
                   "Parallel compact SamplerHeads (hidden=384, heads=6, blocks=1, --per-dim-noise): 3x 1-pass + 1x 2-pass backup",
                   shards=4),

        # Stage 3: LIBERO closed-loop certification + Orin smoke + final 5-GPU benchmarks (~$10)
        Phase2Step("libero_3x_smoke", "libero_certify", "rtxw", "30m", 6.0,
                   "70-ep 4-way smoke gate for q1v_p2 and Orin q4i8 (10 clean + 20 Task-8 + 20 crop + 20 blur)"),
        Phase2Step("libero_3x_ni_clean", "libero_certify", "rtxw", "150m", 7.0,
                   "1,000 clean LIBERO-10 episodes (8-way sharded) + paired NI <= 2.0 pt margin on q1v_p2", shards=8),
        Phase2Step("libero_3x_ni_pert", "libero_certify", "rtxw", "180m", 8.0,
                   "480 perturbed LIBERO-10 episodes (reuses Mesa ref) + paired NI <= 2.0 pt margin on q1v_p2", shards=4),
        Phase2Step("libero_3x_bench_all", "libero_certify", "rtx", "40m", 8.0,
                   "Final 15 Hz paced benchmarks across RTX, L40S, L4 + calibrated Thor/Orin roofline_fast3x.json"),

        # Stage 4: Matching DROID fast3x_asym student (~$29)
        Phase2Step("droid_3x_train", "droid", "b200", "4h", 165.0,
                   "Progressive warm-start droid_fast2x_s1 -> 9L/12L asym192 FFN=8192 + WiSE-FT + q1v_p2 QAT"),
        Phase2Step("droid_3x_calib_heads", "droid", "b200", "120m", 25.0,
                   "Calibrate q1v_p2/q4a8_p2/q4i8 + parallel compact SamplerHeads for DROID 3x", shards=3),
        Phase2Step("droid_3x_bench_r1", "droid", "rtx", "90m", 10.0,
                   "DROID 3x multi-GPU benches (RTX/L40S/L4) + held-out test9 R1 evaluation"),
    ]


def load_ledger(path: pathlib.Path, budget_usd: float) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        data.setdefault("budget_usd", budget_usd)
        data.setdefault("steps", {})
        return data
    return {
        "schema_version": 1,
        "phase": "fast3x",
        "budget_usd": budget_usd,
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


def _read_json(path: pathlib.Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def _p50(doc: dict[str, Any] | None, prefer: str = "gpu_ms") -> float | None:
    if doc is None:
        return None
    for k in (prefer, "paced_ms", "gpu_ms", "wall_ms"):
        if k in doc and isinstance(doc[k], dict) and "p50" in doc[k]:
            return float(doc[k]["p50"])
    return None


def generate_scorecard(
    out_md: pathlib.Path,
    ledger: dict[str, Any],
    *,
    results_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble `results/fast3x/SCORECARD.md` and `SCORECARD.json` from certified or preflight artifacts."""
    rdir = results_dir or (ROOT / "results" / "fast3x")
    rdir.mkdir(parents=True, exist_ok=True)

    sel_head = _read_json(rdir / "selected_head.json")
    passes = int((sel_head or {}).get("passes", 1))
    arch = str((sel_head or {}).get("arch", "8L/10L"))
    topology = str((sel_head or {}).get("topology", "pool2"))
    merge_vit = int((sel_head or {}).get("merge_vit", 3 if topology == "asym192" else 2))
    primary_recipe = str((sel_head or {}).get("primary_recipe", "q1v_p2"))
    tag = f"p{passes}"

    # Prefer final certified benches, falling back to preflight benches.
    rtx_cands = {
        "q1v_p2": _p50(_read_json(rdir / "edge_bench_rtx_fp8.json") or _read_json(rdir / f"proto_bench_rtx_q1v_p2_{tag}.json"), "gpu_ms"),
        "q4a8_p2": _p50(_read_json(rdir / "edge_bench_rtx.json") or _read_json(rdir / f"proto_bench_rtx_q4a8_p2_{tag}.json"), "gpu_ms"),
        "q4i8": _p50(_read_json(rdir / "edge_bench_rtx_orin.json") or _read_json(rdir / f"proto_bench_rtx_q4i8_{tag}.json"), "gpu_ms"),
    }
    l40s_cands = {
        "q1v_p2": _p50(_read_json(rdir / "edge_bench_l40s_fp8.json") or _read_json(rdir / f"proto_bench_l40s_q1v_p2_{tag}.json"), "paced_ms"),
        "q4a8_p2": _p50(_read_json(rdir / "edge_bench_l40s.json") or _read_json(rdir / f"proto_bench_l40s_q4a8_p2_{tag}.json"), "paced_ms"),
        "q4i8": _p50(_read_json(rdir / "edge_bench_l40s_orin.json") or _read_json(rdir / f"proto_bench_l40s_q4i8_{tag}.json"), "paced_ms"),
    }
    l4_cands = {
        "q1v_p2": _p50(_read_json(rdir / "edge_bench_l4_fp8.json") or _read_json(rdir / f"proto_bench_l4_q1v_p2_{tag}.json"), "paced_ms"),
        "q4a8_p2": _p50(_read_json(rdir / "edge_bench_l4.json") or _read_json(rdir / f"proto_bench_l4_q4a8_p2_{tag}.json"), "paced_ms"),
        "q4i8": _p50(_read_json(rdir / "edge_bench_l4_orin.json") or _read_json(rdir / f"proto_bench_l4_q4i8_{tag}.json"), "paced_ms"),
    }
    roof = _read_json(rdir / "roofline_fast3x.json") or _read_json(rdir / f"proto_roofline_{tag}.json")
    ni_clean = _read_json(rdir / "ni_clean_1000.json")
    ni_pert = _read_json(rdir / "ni_perturbed_480.json")
    smoke_orin = _read_json(rdir / "smoke_orin.json")
    droid_r1 = _read_json(rdir / "r1_test9_droid" / "scored" / "table.json")

    recipe_matrix: dict[str, dict[str, float | list[float] | None]] = {
        "rtx": dict(rtx_cands),
        "l40s": dict(l40s_cands),
        "l4": dict(l4_cands),
        "thor": {},
        "orin": {},
    }
    if roof is not None:
        work = roof.get("work", {})
        for dk in ("thor", "orin"):
            for r in ("q1v_p2", "q4a8_p2", "q4i8"):
                rng = work.get(f"fast3x-{r}", {}).get("estimate_ms", {}).get(dk)
                if rng:
                    recipe_matrix[dk][r] = list(rng)

    rows: list[dict[str, Any]] = []
    for dk, spec in BASELINES_3X_MS.items():
        measured_ms: float | None = None
        est_range: list[float] | None = None
        source = "projected"
        want_rec = "q4i8" if dk == "orin" else primary_recipe
        recipe = want_rec

        if dk in ("rtx", "l40s", "l4"):
            cmap = {"rtx": rtx_cands, "l40s": l40s_cands, "l4": l4_cands}[dk]
            if cmap.get(want_rec) is not None:
                measured_ms = cmap[want_rec]
                recipe = want_rec
                source = "measured"
            else:
                valid = [(ms, r) for r, ms in cmap.items() if ms is not None]
                if valid:
                    measured_ms, recipe = min(valid, key=lambda x: x[0])
                    source = "measured"
        elif roof is not None:
            work = roof.get("work", {})
            rng = work.get(f"fast3x-{want_rec}", {}).get("estimate_ms", {}).get(dk)
            if rng:
                measured_ms = round(0.5 * (rng[0] + rng[1]), 2)
                est_range = list(rng)
                recipe = want_rec
                source = "calibrated_roofline"
            else:
                cands = ("q4i8",) if dk == "orin" else ("q1v_p2", "q4a8_p2", "q4i8")
                best: tuple[float, list[float], str] | None = None
                for r in cands:
                    r_rng = work.get(f"fast3x-{r}", {}).get("estimate_ms", {}).get(dk)
                    if r_rng:
                        mid = round(0.5 * (r_rng[0] + r_rng[1]), 2)
                        if best is None or mid < best[0]:
                            best = (mid, list(r_rng), r)
                if best is not None:
                    measured_ms, est_range, recipe = best
                    source = "calibrated_roofline"

        eff_ms = measured_ms if measured_ms is not None else spec["projected_ms"]
        speedup = round(spec["baseline_ms"] / max(eff_ms, 1e-6), 2)
        meets_target = eff_ms <= spec["target_3x_ms"] and speedup >= 3.0
        rows.append({
            "device": dk,
            "label": spec["label"],
            "baseline_preset": spec["baseline_preset"],
            "baseline_ms": spec["baseline_ms"],
            "phase1_ms": spec["phase1_ms"],
            "target_3x_ms": spec["target_3x_ms"],
            "value_ms": eff_ms,
            "estimate_range_ms": est_range,
            "speedup": speedup,
            "meets_3x": meets_target,
            "source": source,
            "recipe": recipe,
        })

    droid_latency: dict[str, dict[str, Any]] = {}
    for key, fname, prefer, base_ms in (
        ("rtx_q1v_p2", "droid_bench_rtx_fp8.json", "gpu_ms", 8.19),
        ("rtx_q4a8_p2", "droid_bench_rtx.json", "gpu_ms", 8.19),
        ("rtx_q4i8", "droid_bench_rtx_orin.json", "gpu_ms", 8.19),
        ("l40s_q1v_p2", "droid_bench_l40s_fp8.json", "paced_ms", 14.02),
        ("l40s_q4a8_p2", "droid_bench_l40s.json", "paced_ms", 14.02),
        ("l40s_q4i8", "droid_bench_l40s_orin.json", "paced_ms", 14.02),
        ("l4_q1v_p2", "droid_bench_l4_fp8.json", "paced_ms", 36.04),
        ("l4_q4a8_p2", "droid_bench_l4.json", "paced_ms", 36.04),
        ("l4_q4i8", "droid_bench_l4_orin.json", "paced_ms", 36.04),
    ):
        ms = _p50(_read_json(rdir / fname), prefer)
        if ms is not None and ms > 0:
            droid_latency[key] = {"ms": ms, "speedup": round(base_ms / ms, 2)}

    payload = {
        "phase": "fast3x",
        "arch": arch,
        "topology": topology,
        "merge_vit": merge_vit,
        "passes": passes,
        "primary_recipe": primary_recipe,
        "selected_head": sel_head,
        "budget_usd": ledger.get("budget_usd", 500.0),
        "spent_usd": ledger.get("spent_usd", 0.0),
        "gpu_matrix": rows,
        "recipe_matrix": recipe_matrix,
        "libero_ni_clean_1000": ni_clean,
        "libero_ni_perturbed_480": ni_pert,
        "libero_smoke_orin": smoke_orin,
        "droid_latency": droid_latency,
        "droid_r1_test9": droid_r1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_md.with_suffix(".json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# π0.5 Phase-2 (`fast3x`) 3.0x+ Multi-GPU Program Scorecard",
        "",
        f"- **Architecture:** `{arch}` Gemma/Expert + SigLIP, `FFN=8192 (--ffn-ls)`, `tokens={topology}, merge=vit:{merge_vit}, prop=both, depth=skip:2`, `{passes}-pass` compact `SamplerHead(hidden=384, heads=6, blocks=1)`",
        f"- **Certified Deployment Recipes:** `{primary_recipe}` (RTX / L40S / L4 / Jetson AGX Thor) + `q4i8` W4A8-INT8 Tensor Cores (Jetson AGX Orin)",
        f"- **Phase-2 Budget:** `${payload['spent_usd']:.2f}` spent of `${payload['budget_usd']:.2f}` cap",
        "",
        "## Latency Matrix Across All 5 GPU Classes",
        "",
        "| GPU Class | Baseline | Phase 1 (`fast2x`) | 3.0x Target | Phase 2 (`fast3x`) | Certified Recipe | Speedup vs Base | Status | Source |",
        "|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for r in rows:
        if r["estimate_range_ms"] and abs(r["estimate_range_ms"][0] - r["estimate_range_ms"][1]) >= 0.01:
            val_str = f"{r['estimate_range_ms'][0]:.2f}–{r['estimate_range_ms'][1]:.2f} ms"
        else:
            val_str = f"{r['value_ms']:.2f} ms"
        verdict = "PASS (>=3.0x)" if r["meets_3x"] else "FAIL (<3.0x)"
        lines.append(
            f"| {r['label']} | {r['baseline_ms']:.2f} ms | {r['phase1_ms']:.2f} ms | <= {r['target_3x_ms']:.2f} ms | "
            f"**{val_str}** | `{r['recipe']}` | **{r['speedup']:.2f}x** | {verdict} | {r['source']} |"
        )

    def _fmt_rm(val: Any) -> str:
        if val is None:
            return "—"
        if isinstance(val, list) and len(val) == 2:
            return f"{val[0]:.2f}–{val[1]:.2f} ms"
        return f"{float(val):.2f} ms"

    lines.extend([
        "",
        "### Per-Recipe Latency Breakdown (15 Hz Paced / Calibrated Roofline)",
        "",
        "| GPU Class | `q1v_p2` (Full FP8 + int4 exp) | `q4a8_p2` (lin4 + FP8 + int4 exp) | `q4i8` (W4A8-INT8 + int4 exp) |",
        "|---|---:|---:|---:|",
    ])
    for dk, spec in BASELINES_3X_MS.items():
        rm = recipe_matrix.get(dk, {})
        lines.append(
            f"| {spec['label']} | {_fmt_rm(rm.get('q1v_p2'))} | {_fmt_rm(rm.get('q4a8_p2'))} | {_fmt_rm(rm.get('q4i8'))} |"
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

    if smoke_orin:
        lines.append(
            f"- **Jetson AGX Orin (`q4i8` W4A8-INT8) 70-ep Closed-Loop Smoke:** "
            f"**{'PASS' if smoke_orin.get('pass') else 'WARN'}** — clean `{smoke_orin.get('clean', 0)*100:.1f}%` "
            f"({smoke_orin.get('clean_n')}), task8 `{smoke_orin.get('task8', 0)*100:.1f}%` ({smoke_orin.get('task8_n')}), "
            f"crop `{smoke_orin.get('crop', 0)*100:.1f}%` ({smoke_orin.get('crop_n')}), "
            f"blur `{smoke_orin.get('blur', 0)*100:.1f}%` ({smoke_orin.get('blur_n')}), errors `{smoke_orin.get('errors')}`"
        )

    if droid_latency:
        lines.extend(["", "## DROID 3x Measured Multi-GPU Latency (15 Hz Paced)", ""])
        for dk, drow in droid_latency.items():
            lines.append(f"- `{dk}`: `{drow['ms']:.2f} ms` (**{drow['speedup']:.2f}x** vs `a17`)")

    if droid_r1:
        lines.extend(["", "## DROID 3x Held-Out `test9` R1 Summary", ""])
        for arm_name, arm in droid_r1.get("arms", {}).items():
            verdict = "PASS" if arm.get("PASS") else "fail"
            lines.append(f"- `{arm_name}`: **{verdict}**")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    return payload


def print_plan(steps: list[Phase2Step], budget_usd: float, auth: dict[str, Any]) -> None:
    print(f"\n=== π0.5 Phase-2 (fast3x) Program Plan (budget=${budget_usd:.2f}) ===\n")
    by_stage: dict[str, list[Phase2Step]] = {}
    for st in steps:
        by_stage.setdefault(st.stage, []).append(st)
    total = 0.0
    for stage, group in by_stage.items():
        s_usd = sum(s.est_usd for s in group)
        total += s_usd
        print(f"Stage [{stage}] — est. ${s_usd:.2f}")
        for s in group:
            sh = f" x{s.shards}" if s.shards > 1 else ""
            print(f"  - {s.step_id:24s} [{s.gpu:4s}{sh:3s} {s.timeout:5s}] est ${s.est_usd:5.2f} | {s.description}")
        print()
    print(f"Total estimated Modal spend: ${total:.2f} (cap: ${budget_usd:.2f})\n")
    print(f"Modal auth ready: {auth['ready']} (bin={auth['modal_bin']}, toml={auth['has_modal_toml']}, env={auth['has_env_tokens']})")
    if not auth["ready"]:
        print("\n" + MODAL_SETUP_INSTRUCTIONS)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=("preflight", "libero_train", "libero_certify", "droid", "all", "scorecard"))
    p.add_argument("--budget-usd", type=float, default=500.0)
    p.add_argument("--ledger", type=pathlib.Path, default=DEFAULT_LEDGER)
    p.add_argument("--scorecard", type=pathlib.Path, default=DEFAULT_SCORECARD)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--detach", action="store_true", help="submit detached via scripts/modal_jobs.sh")
    args = p.parse_args(argv)

    ledger = load_ledger(args.ledger, args.budget_usd)
    if args.stage == "scorecard":
        sc = generate_scorecard(args.scorecard, ledger)
        print(f"Wrote {args.scorecard} and {args.scorecard.with_suffix('.json')}")
        for row in sc["gpu_matrix"]:
            print(f"  {row['label']:32s} {row['value_ms']:6.2f} ms ({row['speedup']:5.2f}x, {row['recipe']}, {row['source']})")
        return 0

    auth = check_modal_auth()
    steps = build_plan()
    if args.dry_run:
        print_plan(steps, args.budget_usd, auth)
        return 0

    if not auth["ready"]:
        print(MODAL_SETUP_INSTRUCTIONS, file=sys.stderr)
        return 2

    if not ensure_openpi_third_party(auto_clone=True):
        print("Failed to ensure third_party/openpi assets.", file=sys.stderr)
        return 2

    job_name = f"fast3x_{args.stage}"
    cmd = ["bash", str(ROOT / "scripts/modal_jobs.sh"), "submit", job_name, "bash", "bench/fast3x_job.sh", args.stage]
    print(f"Submitting Modal job: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
