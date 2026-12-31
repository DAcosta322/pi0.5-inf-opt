#!/usr/bin/env python
"""Budget-tracked, reproducible Phase-3 (`fast5x` + `droid-r1-2x`) Modal orchestration program.

Drives both Phase-3 objectives across all five GPU classes (RTX PRO 6000 Blackwell, L40S, L4, Jetson AGX Thor,
and Jetson AGX Orin):
  A. `libero-5x*` & `droid-5x*` (5-GPU Speed Frontier, >=4.2x-4.6x+ RTX / >=5.1x-5.4x+ L40S / >=12.2x-13.3x+ Orin):
     - 7L Gemma/Expert + 11L SigLIP (`--arch-preset fast5x_asym`, automatic 8L/11L `fast5x_8l_asym` backup), FFN=6144
     - High-wrist-precision asymmetric merging (`tokens=asym192, merge=vit:3, prop=both`: 64 ext + 128 wrist)
     - Pinned in-graph 2-camera `GpuImageResizer` + `wait_mode="event"`
     - `euler1`-scored Greedy Tower-Aware Model Soup + Hadamard + `TreeWY64` offline-folded orthogonal rotations
     - Full blockwise-GPTQ (`q1v_p3`, `q4a8_p3` lin4 GPTQ, `q4i8_p3` W4A8-INT8 GPTQ) + `blocks=0`/`blocks=1` heads
     - Closed-loop certification: 1,000 clean + 480 perturbed LIBERO-10 paired NI (<=2.0 pt margin) + Orin smoke
  B. `droid-r1-2x*` (Strict Held-Out `test9` R1 Fast Track at >=2.0x across all 5 GPUs):
     - Hardware-selected `14l_p2`: 14L/15L FFN=8192 warm-started from `checkpoints/a14_s2` +
       `tokens=asym192,merge=vit:3,prop=both,depth=skip:2`, 2-pass (`--schedule euler2` Model Soup)
     - 535 DROID training shards (215 existing + 320 newly fetched non-gate shards) + R1 seed-std whitening +
       `r1_perturb` aug + Greedy Model Soup + `TreeWY64` + blockwise-GPTQ + dev spread/bias calibration.

Usage:
  .venv/bin/python scripts/run_phase3_program.py --dry-run --budget-usd 375
  .venv/bin/python scripts/run_phase3_program.py --detach --stage preflight --budget-usd 375
  .venv/bin/python scripts/run_phase3_program.py --detach --stage all --budget-usd 375
  .venv/bin/python scripts/run_phase3_program.py --stage scorecard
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

DEFAULT_LEDGER = ROOT / "results" / "fast5x" / "ledger.json"
DEFAULT_SCORECARD = ROOT / "results" / "fast5x" / "SCORECARD.md"

BASELINES_5X_MS: dict[str, dict[str, Any]] = {
    "rtx": {"label": "RTX PRO 6000 (sm_120)", "baseline_ms": 8.19, "phase2_ms": 2.28, "target_5x_ms": 1.82, "target_2x_ms": 4.09},
    "l40s": {"label": "L40S (sm_89)", "baseline_ms": 14.02, "phase2_ms": 3.78, "target_5x_ms": 3.11, "target_2x_ms": 7.01},
    "l4": {"label": "L4 (sm_89, 72W Thor proxy)", "baseline_ms": 36.04, "phase2_ms": 7.08, "target_5x_ms": 8.01, "target_2x_ms": 18.02},
    "thor": {"label": "Jetson AGX Thor (sm_110 est.)", "baseline_ms": 32.60, "phase2_ms": 7.93, "target_5x_ms": 7.24, "target_2x_ms": 16.30},
    "orin": {"label": "Jetson AGX Orin (sm_87 est.)", "baseline_ms": 185.00, "phase2_ms": 20.19, "target_5x_ms": 15.00, "target_2x_ms": 45.00},
}


@dataclasses.dataclass
class Phase3Step:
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


def build_plan() -> list[Phase3Step]:
    return [
        # Stage 1: Preflight (~$7.50)
        Phase3Step("preflight_aot", "preflight", "cpu", "20m", 2.0,
                   "4-arch 0-spill Triton AOT check (sm_87, sm_89, sm_110, sm_120)"),
        Phase3Step("preflight_proto", "preflight", "rtx", "45m", 8.0,
                   "Export fast5x (7L/10L FFN=6144 hier128) & droid_r1 (18L/16L kv18 & 14L/15L asym192) protos + RTN calib"),
        Phase3Step("preflight_tune_rtx", "preflight", "rtx", "45m", 10.0,
                   "Tune FFN=16384 (M=256) & FFN=6144 (M=192) small-M tiles -> sm120_rtx.json"),
        Phase3Step("preflight_tune_l40s", "preflight", "l40s", "45m", 12.0,
                   "Tune FFN=16384 (M=256) & FFN=6144 (M=192) small-M tiles -> sm89_l40s.json"),
        Phase3Step("preflight_tune_l4", "preflight", "l4", "55m", 15.0,
                   "Tune FFN=16384 (M=256) & FFN=6144 (M=192) small-M tiles -> sm89_l4.json"),
        Phase3Step("preflight_bench_5gpu", "preflight", "rtx", "45m", 10.0,
                   "5-GPU latency gate for fast5x (>=4.5x) & droid-r1-2x (>=2.0x) with pinned resize + event wait"),

        # Stage 2: LIBERO fast5x (~$48)
        Phase3Step("libero_5x_s1", "libero_fast5x", "b200", "130m", 85.0,
                   "Warm-start libero_fast3x -> 7L/11L asym192 FFN=6144 --ffn-ls + MeanFlow(0.40)+Energy(0.05)"),
        Phase3Step("libero_5x_specialists", "libero_fast5x", "b200", "75m", 38.0,
                   "3 parallel B200 specialists (multi_cam aug, r1_perturb, high-MeanFlow endpoint)", shards=3),
        Phase3Step("libero_5x_soup", "libero_fast5x", "rtx", "25m", 8.0,
                   "euler1-scored Greedy Tower-Aware Model Soup over all 4 co-initialized LIBERO specialists"),
        Phase3Step("libero_5x_treewy_qat", "libero_fast5x", "b200", "95m", 45.0,
                   "Hadamard + TreeWY64 STE QAT (20m joint online + 25m --freeze-vision cached MeanFlow)"),
        Phase3Step("libero_5x_calib_heads", "libero_fast5x", "b200", "90m", 22.0,
                   "GPTQ q1v_p3/q4a8_p3/q4i8_p3 + parallel blocks=0 & blocks=1 SamplerHeads", shards=6),
        Phase3Step("libero_5x_certify", "libero_fast5x", "rtxw", "180m", 9.0,
                   "70-ep smoke + 480 perturbed + 1,000 clean LIBERO-10 paired NI + Orin smoke + 5-GPU benches", shards=8),

        # Stage 3: DROID 535-shard expansion (~$18)
        Phase3Step("droid_fetch3", "droid_expand", "cpu", "90m", 25.0,
                   "Fetch 320 disjoint non-gate DROID 1.0.1 shards -> droid_train3{a,b,c,d}", shards=4),
        Phase3Step("droid_tcache3", "droid_expand", "b200", "90m", 24.0,
                   "4-way parallel B200 8-sample teacher cache -> teacher_cache/s8_t3{a,b,c,d}", shards=4),

        # Stage 4: Matching DROID fast5x (~$44)
        Phase3Step("droid_5x_train", "droid_fast5x", "b200", "140m", 155.0,
                   "535-shard R1-whitened droid-5x (asym192) + specialists + euler1 Soup + Hadamard/TreeWY64 QAT"),
        Phase3Step("droid_5x_calib_heads", "droid_fast5x", "b200", "100m", 28.0,
                   "GPTQ q1v_p3/q4a8_p3/q4i8_p3 + parallel --whiten --calibrate-dev SamplerHeads", shards=3),
        Phase3Step("droid_5x_bench_r1", "droid_fast5x", "rtx", "60m", 14.0,
                   "DROID 5x 5-GPU benches + held-out test9 R1 scoring"),

        # Stage 5: Strict R1 droid-r1-2x (~$48)
        Phase3Step("droid_r1_2x_train", "droid_r1_2x", "b200", "130m", 160.0,
                   "a14_s2 -> 14L/15L FFN=8192 asym192 depth=skip:2 (2-pass) + 535 shards + euler2 Soup + TreeWY64 QAT"),
        Phase3Step("droid_r1_2x_calib_heads", "droid_r1_2x", "b200", "100m", 30.0,
                   "GPTQ q1v_p3/q4a8_p3/q4i8_p3 + parallel --whiten --calibrate-dev 2-pass SamplerHeads", shards=3),
        Phase3Step("droid_r1_2x_certify", "droid_r1_2x", "rtx", "75m", 18.0,
                   "DROID R1-2x 5-GPU benches + held-out test9 R1 certification"),
    ]


def load_ledger(path: pathlib.Path, budget_usd: float) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        data.setdefault("budget_usd", budget_usd)
        data.setdefault("steps", {})
        return data
    return {
        "schema_version": 1,
        "phase": "fast5x",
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


def _ms(d: dict[str, Any] | None, key: str) -> float | None:
    if not d:
        return None
    sec = d.get(key) or d.get("gpu_ms") or d.get("wall_ms")
    return float(sec["p50"]) if isinstance(sec, dict) and "p50" in sec else None


def generate_scorecard(out_md: pathlib.Path, ledger_path: pathlib.Path) -> dict[str, Any]:
    """Assemble results/fast5x/SCORECARD.md and SCORECARD.json from certified Phase-3 artifacts."""
    f5 = ROOT / "results" / "fast5x"
    ledger = _read_json(ledger_path) or {}
    sel = _read_json(f5 / "selected_head.json") or {}
    ni_clean = _read_json(f5 / "ni_clean_1000.json")
    ni_pert = _read_json(f5 / "ni_perturbed_480.json")
    smoke_orin = _read_json(f5 / "smoke_orin.json")
    smoke_q4 = _read_json(f5 / "smoke_q4a8.json")
    roof5 = _read_json(f5 / "roofline_fast5x.json") or {}
    roof_r1 = _read_json(f5 / "roofline_droid_r1_2x.json") or {}
    r1_5x = _read_json(f5 / "r1_test9_droid5x" / "scored" / "table.json")
    r1_2x = _read_json(f5 / "r1_test9_droid_r1_2x" / "scored" / "table.json")

    # 5-GPU speed table for fast5x
    def _best_row(dev_k: str, key: str, fp8_p: pathlib.Path, q4_p: pathlib.Path, orin_p: pathlib.Path | None = None):
        cands = []
        v_fp8 = _ms(_read_json(fp8_p), key)
        if v_fp8 is not None:
            cands.append(("q1v_p3", v_fp8))
        v_q4 = _ms(_read_json(q4_p), key)
        if v_q4 is not None:
            cands.append(("q4a8_p3", v_q4))
        if orin_p is not None:
            v_o = _ms(_read_json(orin_p), key)
            if v_o is not None:
                cands.append(("q4i8_p3", v_o))
        return min(cands, key=lambda x: x[1]) if cands else (None, None)

    rows_5x = {}
    for dk, key, fp8_f, q4_f in (
        ("rtx", "gpu_ms", f5 / "edge_bench_rtx_fp8.json", f5 / "edge_bench_rtx.json"),
        ("l40s", "paced_ms", f5 / "edge_bench_l40s_fp8.json", f5 / "edge_bench_l40s.json"),
        ("l4", "paced_ms", f5 / "edge_bench_l4_fp8.json", f5 / "edge_bench_l4.json"),
    ):
        rec, ms = _best_row(dk, key, fp8_f, q4_f)
        base = BASELINES_5X_MS[dk]["baseline_ms"]
        rows_5x[dk] = {"recipe": rec, "ms": ms, "speedup": round(base / ms, 2) if ms else None}
    work5 = roof5.get("work") or {}
    thor_c = []
    for rec in ("q1v_p3", "q4a8_p3", "q4i8_p3"):
        rng = work5.get(f"fast5x-{rec}", {}).get("estimate_ms", {}).get("thor")
        if rng:
            thor_c.append((rec, round(0.5 * sum(rng), 2), rng))
    if thor_c:
        rec, mid, rng = min(thor_c, key=lambda x: x[1])
        rows_5x["thor"] = {"recipe": rec, "ms": mid, "range_ms": rng, "speedup": round(32.60 / mid, 2)}
    orin_rng = work5.get("fast5x-q4i8_p3", {}).get("estimate_ms", {}).get("orin")
    if orin_rng:
        mid = round(0.5 * sum(orin_rng), 2)
        rows_5x["orin"] = {"recipe": "q4i8_p3", "ms": mid, "range_ms": orin_rng, "speedup": round(185.00 / mid, 2)}

    # 5-GPU speed table for droid-r1-2x
    rows_r1 = {}
    for dk, key, fp8_f, q4_f in (
        ("rtx", "gpu_ms", f5 / "r1_2x_bench_rtx_fp8.json", f5 / "r1_2x_bench_rtx.json"),
        ("l40s", "paced_ms", f5 / "r1_2x_bench_l40s_fp8.json", f5 / "r1_2x_bench_l40s.json"),
        ("l4", "paced_ms", f5 / "r1_2x_bench_l4_fp8.json", f5 / "r1_2x_bench_l4.json"),
    ):
        rec, ms = _best_row(dk, key, fp8_f, q4_f)
        base = BASELINES_5X_MS[dk]["baseline_ms"]
        rows_r1[dk] = {"recipe": rec, "ms": ms, "speedup": round(base / ms, 2) if ms else None}
    work_r1 = roof_r1.get("work") or {}
    thor_r1 = []
    for rec in ("q1v_p3", "q4a8_p3", "q4i8_p3"):
        rng = work_r1.get(f"r1_2x-{rec}", {}).get("estimate_ms", {}).get("thor")
        if rng:
            thor_r1.append((rec, round(0.5 * sum(rng), 2), rng))
    if thor_r1:
        rec, mid, rng = min(thor_r1, key=lambda x: x[1])
        rows_r1["thor"] = {"recipe": rec, "ms": mid, "range_ms": rng, "speedup": round(32.60 / mid, 2)}
    orin_r1 = work_r1.get("r1_2x-q4i8_p3", {}).get("estimate_ms", {}).get("orin")
    if orin_r1:
        mid = round(0.5 * sum(orin_r1), 2)
        rows_r1["orin"] = {"recipe": "q4i8_p3", "ms": mid, "range_ms": orin_r1, "speedup": round(185.00 / mid, 2)}

    payload = {
        "phase": "fast5x",
        "selected_head": sel,
        "fast5x_5gpu": rows_5x,
        "droid_r1_2x_5gpu": rows_r1,
        "libero_ni_clean_1000": ni_clean,
        "libero_ni_perturbed_480": ni_pert,
        "libero_smoke_orin": smoke_orin,
        "libero_smoke_q4a8": smoke_q4,
        "droid_5x_test9_r1": r1_5x,
        "droid_r1_2x_test9_r1": r1_2x,
        "ledger": {"budget_usd": ledger.get("budget_usd"), "spent_usd": ledger.get("spent_usd")},
    }

    lines = [
        "# Phase-3 (`fast5x` + `droid-r1-2x`) Certification Scorecard",
        "",
        f"- **Selected `fast5x` architecture**: `{sel.get('arch', 'TBD')}` (`{sel.get('arch_preset', 'fast5x_asym')}`, "
        f"`tokens={sel.get('topology', 'asym192')}`, `FFN={sel.get('ffn_keep', 6144)}`, `blocks={sel.get('blocks', 'TBD')}`)",
        f"- **Modal spend recorded**: `${ledger.get('spent_usd', 0.0):.2f}` / `${ledger.get('budget_usd', 375.0):.2f}`",
        "",
        "## 1. Deliverable A — `libero-5x*` 5-GPU Speedup Matrix",
        "",
        "| GPU Class | Baseline (`a17`/`jetson-*`) | Phase-2 (`3x`) | Phase-3 (`5x`) | Best Recipe | Speedup |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for dk in ("rtx", "l40s", "l4", "thor", "orin"):
        b = BASELINES_5X_MS[dk]
        r = rows_5x.get(dk, {})
        ms_s = f"{r['range_ms'][0]:.2f}–{r['range_ms'][1]:.2f} ms (mid {r['ms']:.2f})" if "range_ms" in r else (
            f"{r['ms']:.2f} ms" if r.get("ms") is not None else "TBD"
        )
        sp_s = f"**{r['speedup']:.2f}x**" if r.get("speedup") is not None else "TBD"
        lines.append(f"| {b['label']} | {b['baseline_ms']:.2f} ms | {b['phase2_ms']:.2f} ms | {ms_s} | `{r.get('recipe') or '-'}` | {sp_s} |")

    lines += ["", "## 2. Closed-Loop LIBERO-10 Paired Non-Inferiority (`<= 2.0` pt margin)", ""]
    for label, d in (("Clean (1,000 episodes)", ni_clean), ("Perturbed (480 episodes)", ni_pert)):
        if d:
            ov = d.get("overall", {})
            suc = d.get("success", {})
            lb_s = ""
            if "lower_normal" in suc and "lower_bootstrap" in suc:
                lb_s = f"; lower 95% CI `{suc['lower_normal']*100:+.2f}` / `{suc['lower_bootstrap']*100:+.2f}` pts"
            lines.append(
                f"- **{label}**: `{'PASS' if d.get('pass') else 'FAIL'}` — "
                f"student `{ov.get('arm_success', 0)*100:.2f}%` vs ref `{ov.get('ref_success', 0)*100:.2f}%` "
                f"(delta `{(ov.get('arm_success', 0) - ov.get('ref_success', 0))*100:+.2f}` pts{lb_s})"
            )
        else:
            lines.append(f"- **{label}**: TBD")
    if smoke_orin:
        lines.append(
            f"- **Orin `q4i8_p3` 70-ep Smoke**: `{'PASS' if smoke_orin.get('pass') else 'FAIL'}` "
            f"(clean `{smoke_orin.get('clean', 0)*100:.1f}%`, task8 `{smoke_orin.get('task8', 0)*100:.1f}%`, "
            f"crop `{smoke_orin.get('crop', 0)*100:.1f}%`, blur `{smoke_orin.get('blur', 0)*100:.1f}%`)"
        )
    if smoke_q4:
        lines.append(
            f"- **`q4a8_p3` 70-ep Smoke**: `{'PASS' if smoke_q4.get('pass') else 'FAIL'}` "
            f"(clean `{smoke_q4.get('clean', 0)*100:.1f}%`, task8 `{smoke_q4.get('task8', 0)*100:.1f}%`, "
            f"crop `{smoke_q4.get('crop', 0)*100:.1f}%`, blur `{smoke_q4.get('blur', 0)*100:.1f}%`)"
        )

    lines += [
        "",
        "## 3. Deliverable B — `droid-r1-2x*` 5-GPU Speedup Matrix (14L/15L FFN=8192 `asym192`, 2-pass)",
        "",
        "| GPU Class | Baseline | `droid-r1-2x` | Best Recipe | Speedup |",
        "|---|---:|---:|---|---:|",
    ]
    for dk in ("rtx", "l40s", "l4", "thor", "orin"):
        b = BASELINES_5X_MS[dk]
        r = rows_r1.get(dk, {})
        ms_s = f"{r['range_ms'][0]:.2f}–{r['range_ms'][1]:.2f} ms (mid {r['ms']:.2f})" if "range_ms" in r else (
            f"{r['ms']:.2f} ms" if r.get("ms") is not None else "TBD"
        )
        sp_s = f"**{r['speedup']:.2f}x**" if r.get("speedup") is not None else "TBD"
        lines.append(f"| {b['label']} | {b['baseline_ms']:.2f} ms | {ms_s} | `{r.get('recipe') or '-'}` | {sp_s} |")

    # Section 4: DROID 5x measured latencies & held-out test9 R1 summary
    d5_rows = {}
    for dk, key, fp8_f, q4_f in (
        ("rtx", "gpu_ms", f5 / "droid_bench_rtx_fp8.json", f5 / "droid_bench_rtx.json"),
        ("l40s", "paced_ms", f5 / "droid_bench_l40s_fp8.json", f5 / "droid_bench_l40s.json"),
        ("l4", "paced_ms", f5 / "droid_bench_l4_fp8.json", f5 / "droid_bench_l4.json"),
    ):
        rec, ms = _best_row(dk, key, fp8_f, q4_f)
        if ms is not None:
            d5_rows[dk] = {"recipe": rec, "ms": ms, "speedup": round(BASELINES_5X_MS[dk]["baseline_ms"] / ms, 2)}
    payload["droid_5x_measured"] = d5_rows

    if d5_rows or r1_5x or r1_2x:
        lines += ["", "## 4. DROID `droid-5x*` & `droid-r1-2x*` Measured Latencies and Held-Out `test9` R1", ""]
        if d5_rows:
            d5_parts = [
                f"{dk.upper()} `{r['ms']:.2f} ms` (`{r['recipe']}`, **{r['speedup']:.2f}x**)"
                for dk, r in d5_rows.items()
            ]
            lines.append("- **`droid-5x*` measured (7L/11L FFN=6144 `asym192`, 1-pass)**: " + " · ".join(d5_parts))
            lines.append("")
        lines += [
            "| Track & Recipe | Subset | Worst Shift | `e_mean` | `e_p95` | Spread | Verdict |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for track, tbl in (("droid-5x", r1_5x), ("droid-r1-2x", r1_2x)):
            if not tbl:
                continue
            for arm_k, arm_v in tbl.get("arms", {}).items():
                rec = next((r for r in ("q1v_p3", "q4a8_p3", "q4i8_p3") if r in arm_k), arm_k.split("__", 1)[-1])
                for sub in ("clean", "perturbed"):
                    s = (arm_v.get("subsets") or {}).get(sub)
                    if not s:
                        continue
                    rows_s = s.get("rows", {})
                    sh = (rows_s.get("shift") or {}).get("bound") or {}
                    w_sh = max(sh, key=lambda x: abs(sh[x])) if sh else "-"
                    sh_s = f"`{w_sh} {sh[w_sh]:+.3f}`" if w_sh in sh else "-"
                    em = (rows_s.get("e_mean") or {}).get("bound")
                    ep = (rows_s.get("e_p95") or {}).get("bound")
                    sp = (rows_s.get("spread") or {}).get("point")
                    sp_ok = " (PASS)" if "spread" not in (s.get("fails") or []) else ""
                    verdict = "PASS" if arm_v.get("PASS") else f"fail ({len(s.get('fails') or [])}/7)"
                    lines.append(
                        f"| `{track}` (`{rec}`) | {sub} | {sh_s} | {em:.4f} | {ep:.4f} | {sp:.3f}{sp_ok} | {verdict} |"
                    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    out_md.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_md} and {out_md.with_suffix('.json')}")
    return payload


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=("preflight", "libero_fast5x", "droid_expand", "droid_fast5x", "droid_r1_2x", "all", "scorecard"))
    p.add_argument("--budget-usd", type=float, default=375.0)
    p.add_argument("--ledger", type=pathlib.Path, default=DEFAULT_LEDGER)
    p.add_argument("--scorecard", type=pathlib.Path, default=DEFAULT_SCORECARD)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--detach", action="store_true")
    args = p.parse_args()

    if args.stage == "scorecard":
        generate_scorecard(args.scorecard, args.ledger)
        return 0

    plan = build_plan()
    selected = plan if args.stage == "all" else [s for s in plan if s.stage == args.stage]
    est_total = round(sum(s.est_usd for s in selected), 2)
    print(f"Phase-3 (`fast5x` + `droid-r1-2x`) stage={args.stage}: {len(selected)} logical steps, "
          f"estimated ${est_total:.2f} (budget ${args.budget_usd:.2f})")
    for s in selected:
        sh = f" x{s.shards}" if s.shards > 1 else ""
        print(f"  - [{s.stage:13s}] {s.step_id:24s} {s.gpu:4s}{sh:3s} ~{s.est_minutes:5.1f}m  ~${s.est_usd:6.2f}  {s.description}")
    if args.dry_run:
        return 0

    if not check_modal_auth():
        print(MODAL_SETUP_INSTRUCTIONS, file=sys.stderr)
        return 2
    ensure_openpi_third_party()

    ledger = load_ledger(args.ledger, args.budget_usd)
    if ledger["spent_usd"] + est_total > args.budget_usd * 1.15:
        print(f"Warning: ledger spent ${ledger['spent_usd']:.2f} + est ${est_total:.2f} > budget ${args.budget_usd:.2f}",
              file=sys.stderr)

    job_name = f"fast5x_{args.stage}"
    cmd = ["bash", str(ROOT / "scripts/modal_jobs.sh"), "submit" if args.detach else "run",
           job_name, "bash", "bench/fast5x_job.sh", args.stage]
    print(f"Launching: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=str(ROOT))
    ledger["steps"][f"{job_name}_{int(t0)}"] = {
        "stage": args.stage,
        "launched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detached": bool(args.detach),
        "rc": rc,
        "est_usd": est_total,
        "actual_usd": 0.0 if args.detach else round(est_total, 2),
    }
    save_ledger(args.ledger, ledger)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
