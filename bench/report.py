#!/usr/bin/env python
"""Collect results/*.json and golden/*.json into one Markdown report (sections with missing inputs are skipped).

  python bench/report.py [--out results/REPORT.md]
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, GOLD = ROOT / "results", ROOT / "golden"

LADDER = [  # (label, file): each arm adds one optimization to the previous row (in-process, batch 1)
    ("torch.compile + piecewise CUDA graphs (prefix), one CUDA graph for the 10 steps", "phases_graph"),
    ("+ SigLIP encoder CUDA graph", "phases_encgraph"),
    ("+ fused gated residual + adaRMSNorm (Triton)", "phases_fused"),
    ("+ weight-streaming skinny GEMMs for the expert (Triton)", "phases_skinny"),
    ("+ Triton expert attention, vLLM fused GeluAndMul kernel (server-side resize)", "phases_gelu_srv"),
    ("same, images resized client-side (as the openpi DROID client does)", "phases_old"),
    ("+ gate_up GEMM and GeluAndMul fused in one skinny kernel", "phases_gelu"),
    ("+ programmatic dependent launch, L2 prefetch of each GEMM's weights before its wait", "phases_gelu_pdl"),
    ("+ side-stream L2 prefetch of the next layer's weights (default)", "phases_final"),
]


def load(path: pathlib.Path):
    return json.loads(path.read_text()) if path.exists() else None


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def latency_section() -> str | None:
    rows = []
    for label, name in LADDER:
        r = load(RES / f"{name}.json")
        if r is None:
            continue
        ph = r["phases_ms"]
        rows.append([label, r["wall_ms"]["p50"], r["wall_ms"]["p90"], ph.get("vision", {}).get("p50", "-"),
                     ph["prefix"]["p50"], ph["denoise"]["p50"], r["host_overhead_p50"]])
    fp8 = load(RES / "phases_fp8.json")
    if fp8:
        ph = fp8["phases_ms"]
        rows.append(["opt-in FP8 prefix (fp8_per_channel), fails the quality gate", fp8["wall_ms"]["p50"],
                     fp8["wall_ms"]["p90"], ph["vision"]["p50"], ph["prefix"]["p50"], ph["denoise"]["p50"],
                     fp8["host_overhead_p50"]])
    if not rows:
        return None
    return "## Latency per action chunk (in-process engine, batch 1, ms)\n\n" + table(
        ["configuration", "wall p50", "wall p90", "vision", "prefix", "denoise (10 steps)", "host"], rows)


def baseline_section() -> str | None:
    rows = []
    for label, name in [("openpi JAX (XLA)", "baseline_jax2"), ("openpi PyTorch (torch.compile max-autotune)", "baseline_pt")]:
        r = load(RES / f"{name}.json")
        if r:
            rows.append([label, r["infer_wall_ms"]["p50"], r["infer_wall_ms"]["p99"], r["model_only_ms"]["p50"],
                         r["first_call_s"]])
    if not rows:
        return None
    return "## Baselines on the same GPU (ms)\n\n" + table(
        ["implementation", "Policy.infer p50", "p99", "model only p50 (synced)", "first call (s)"], rows)


def serving_section() -> str | None:
    rows = []
    for name in ("e2e_ws", "e2e_http", "e2e_openpi"):
        r = load(RES / f"{name}.json")
        if r:
            rt = r["round_trip_ms"]
            rows.append([r["label"], rt["p50"], rt["p90"], rt["p99"], r["actions_per_s_p50"]])
    if not rows:
        return None
    return ("## Serving, client round trip (same node, 224x224 images sent, ms)\n\n"
            + table(["server", "p50", "p90", "p99", "actions/s at p50"], rows))


def parity_section() -> str | None:
    rows = []
    for label, name in [
        ("synthetic, bf16, Triton attention (vs the FA2 path: not bit-exact)", "parity_graph_attn_gelu"),
        ("synthetic, bf16 + fused GELU + PDL", "parity_graph_gelu_pdl"),
        ("synthetic, bf16, final default (+ side-stream prefetch)", "parity_final"),
        ("DROID frames, bf16", "parity_droid_bf16"),
        ("synthetic, FP8 prefix", "parity_fp8"),
        ("DROID frames, FP8 prefix", "parity_droid_fp8"),
    ]:
        r = load(GOLD / f"{name}.json")
        if r is None:
            continue
        s = r["summary"]
        rows.append([label, s["tokens_all_equal"], s["images_max_abs_diff"], f"{s['norm_rel_l2_mean']:.4f}",
                     f"{s['norm_rel_l2_max']:.4f}", f"{s['norm_cosine_min']:.5f}", f"{s['gripper_agree_mean']:.3f}",
                     f"{s.get('vs_ref_ours_rel_l2_mean', float('nan')):.4f}",
                     f"{s.get('vs_ref_jax_rel_l2_mean', float('nan')):.4f}", s.get("vs_base_all_bitexact", "-")])
    pt = load(RES / "baseline_pt_parity.json")
    if pt:
        p = pt["parity_vs_golden"]
        rows.append(["openpi PyTorch vs openpi JAX (reference gap)", "-", "-", f"{p['norm_rel_l2_mean']:.4f}",
                     f"{p['norm_rel_l2_max']:.4f}", "-", "-", "-", "-", "-"])
    if not rows:
        return None
    return ("## Parity with openpi JAX (same noise; normalized actions)\n\n"
            "vs fp32: distance of ours / of JAX bf16 to an fp32-compute JAX reference. bit-exact: identical "
            "actions to the configuration before it (the timing-only options must not change a bit).\n\n" + table(
                ["run", "tokens equal", "image max diff", "rel-L2 mean", "rel-L2 max", "cosine min", "gripper agree",
                 "ours vs fp32", "JAX bf16 vs fp32", "bit-exact"], rows))


def _gate(ref: np.ndarray, cand: np.ndarray) -> dict:
    nf, ns = ref.shape[:2]
    rel = lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)  # noqa: E731
    cos = lambda a, b: float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))  # noqa: E731
    err = [rel(cand[i, s], ref[i, s]) for i in range(nf) for s in range(ns)]
    spread = [np.mean([rel(ref[i, a], ref[i, b]) for a, b in itertools.permutations(range(ns), 2)]) for i in range(nf)]
    cs = [cos(cand[i, s], ref[i, s]) for i in range(nf) for s in range(ns)]
    grip = float(np.mean((cand[..., 7] > 0.5) == (ref[..., 7] > 0.5)))
    ratio = float(np.mean(err) / np.mean(spread))
    ok = ratio <= 0.25 and min(cs) >= 0.99 and grip >= 0.99
    return dict(n=nf * ns, mean=float(np.mean(err)), ratio=ratio, mincos=min(cs), grip=grip, ok=ok,
                low=int(np.sum(np.asarray(cs) < 0.99)), medcos=float(np.median(cs)))


def gate_section() -> str | None:
    pairs = [
        ("dev (76 frames x 4 seeds)", "gate_jax_fp32", "gate_jax_bf16", "openpi JAX bf16 (lossless reference)"),
        ("dev", "gate_jax_fp32", "gate_bf16", "ours bf16"),
        ("dev", "gate_jax_fp32", "gate_fp8", "ours FP8, all prefix linears"),
        ("dev", "gate_bf16", "gate_fp8", "ours FP8, all prefix linears"),
        ("dev", "gate_bf16", "gate_fp8_only_qkv", "FP8 qkv_proj only"),
        ("dev", "gate_bf16", "gate_fp8_only_o", "FP8 o_proj only"),
        ("dev", "gate_bf16", "gate_fp8_only_gateup", "FP8 gate_up_proj only"),
        ("dev", "gate_bf16", "gate_fp8_only_down", "FP8 down_proj only"),
        ("held-out (108 frames x 4 seeds)", "heldout_jax_bf16", "heldout_bf16", "ours bf16"),
        ("held-out", "heldout_jax_bf16", "heldout_fp8", "ours FP8, all prefix linears"),
        ("held-out", "heldout_bf16", "heldout_fp8", "ours FP8, all prefix linears"),
    ]
    rows = []
    for split, ref, cand, label in pairs:
        if not (GOLD / f"{ref}.npz").exists() or not (GOLD / f"{cand}.npz").exists():
            continue
        lat = np.load(GOLD / f"{cand}.npz")
        p50 = f"{np.median(lat['latency_ms']):.2f}" if "latency_ms" in lat else "-"
        g = _gate(np.load(GOLD / f"{ref}.npz")["robot"], np.load(GOLD / f"{cand}.npz")["robot"])
        rows.append([split, label, ref.replace("gate_", "").replace("heldout_", ""), f"{g['mean']:.4f}",
                     f"{g['ratio']:.3f}", f"{g['mincos']:.4f}", f"{g['low']}/{g['n']}", f"{g['medcos']:.5f}",
                     f"{g['grip']:.4f}", "PASS" if g["ok"] else "fail", p50])
    if not rows:
        return None
    return ("## FP8 validation gate (robot-space actions, identical noise; thresholds fixed in the plan)\n\n"
            "Pass iff mean rel-L2 <= 0.25 x the reference's seed-to-seed spread, min cosine >= 0.99 and gripper "
            "agreement >= 99%. Rows with a lossless candidate (JAX bf16, ours bf16) apply the same thresholds to two "
            "exact implementations: they calibrate the criterion itself.\n\n" + table(
                ["frames", "candidate", "reference", "mean rel-L2", "error / spread", "min cosine", "cos < 0.99",
                 "median cosine", "gripper", "gate", "encode p50 ms"], rows))


def micro_section() -> str | None:
    rows = []
    for name in ("microbench_step", "microbench_step_combos", "microbench_step_side"):
        r = load(RES / f"{name}.json")
        if r:
            for v, t in r["us_per_step"].items():
                rows.append([name.replace("microbench_", ""), v, t, r["dram_floor_us_per_step"]])
    if not rows:
        return None
    return ("## One denoise step in a CUDA graph (bench/microbench_step.py, us)\n\n"
            + table(["run", "variant", "us/step", "DRAM floor"], rows))


def fast_lane_section() -> str | None:
    """The fast lane and its levers: bench/ladder.py and bench/lossy_smoke.py (same stages, same GPU job family)."""
    old, new, smoke = load(RES / "ladder_unfused.json"), load(RES / "ladder.json"), load(RES / "phase3_smoke.json")
    lad = new if new and "latency" in new.get("rungs", {}).get("L1", {}) and "L0_vllm_plugin" in new else old
    if not lad or not smoke:
        return None
    rungs = {**(old or {}).get("rungs", {}), **lad["rungs"]}  # C1 was measured in the first ladder only
    st = lambda d: [f"{d[k]:.2f}" for k in ("vision_embed", "prefix", "denoise")]  # noqa: E731
    l0, rows = lad["L0_vllm_plugin"]["wall_ms"], []
    rows.append(["vLLM plugin, `LLM.encode` (reference)", "none", f"{l0['p50']:.2f}", f"{l0['p99']:.2f}", "-", "-", "-"])
    l1 = lad["rungs"]["L1"]
    w = l1["latency"]["wall_ms"]
    rows.append(["fast lane, one CUDA graph", "none", f"{w['p50']:.2f}", f"{w['p99']:.2f}", *st(l1["stages_ms"])])
    for spec, r in smoke["configs"].items():
        if spec != "lossless" and "wall_ms" in r:
            rows.append([f"fast lane, `{spec}`", "lossy", f"{r['wall_ms']['p50']:.2f}", f"{r['wall_ms']['p99']:.2f}",
                         *st(r["stages_ms"])])
    for name, r in rungs.items():
        if name != "L1" and "latency" in r:
            w = r["latency"]["wall_ms"]
            rows.append([f"{name}: `{r['config']['spec']}`", "lossy", f"{w['p50']:.2f}", f"{w['p99']:.2f}", *st(r["stages_ms"])])
    return ("## Fast lane and single levers, ms per action chunk (in-process, batch 1)\n\n"
            "Latency only: whether a lossy row may be used is decided by the R1 gate below. All rows keep bf16 weights "
            "unless the spec says otherwise.\n\n" + table(
                ["configuration", "output change", "wall p50", "wall p99", "vision", "prefix", "denoise"], rows))


def parallel_section() -> str | None:
    """bench/parallel_denoise.py: the parallel-in-time expert pass on the GPU."""
    d = load(RES / "parallel_denoise.json")
    if not d or "cost_untuned_ms" not in d:
        return None
    out = ["## Parallel-in-time expert passes on the GPU (bench/parallel_denoise.py)"]
    ex = d.get("exact") or {}
    if "nodes=10" in ex:
        out.append(f"One pass over 10 timesteps against `step()` one timestep at a time, same inputs: relative L2 "
                   f"{ex['nodes=10']['rel_l2']:.4f} (worst timestep {ex['nodes=10']['worst_node']:.4f}); timesteps "
                   f"independent: {ex.get('nodes_independent')}.")
    rows = []
    for key, label in (("cost_untuned_ms", "starting tiles"), ("cost_tuned_ms", "tuned tiles")):
        c = d.get(key)
        if isinstance(c, dict) and "step" in c:
            rows.append([label, c["step"], *[c.get(f"nodes={r}", "-") for r in (1, 2, 3, 5, 6, 8, 9, 10)]])
    if rows:
        out.append("GPU ms per pass in a CUDA graph, by timesteps per pass (15 rows each; `step()`: one Euler step on the "
                   "skinny kernels):\n\n" + table(["tiles", "step()", *[str(r) for r in (1, 2, 3, 5, 6, 8, 9, 10)]], rows))
    lanes = [[f"`{k}`", f"{v['wall_ms']['p50']:.2f}", f"{v['stages_ms']['denoise']:.2f}",
              f"{v['rel_l2_vs_euler10_same_noise']['p50']:.4f}"]
             for k, v in (d.get("lanes") or {}).items() if isinstance(v, dict) and "wall_ms" in v]
    if lanes:
        out.append("Whole chunks through the fast lane (bf16; distance: relative L2 to 10 Euler steps under the same "
                   "noise, median over dev frames):\n\n" + table(["schedule", "wall p50", "denoise", "distance"], lanes))
    failed = [k for k, v in d.items() if isinstance(v, dict) and "error" in v]
    failed += [f"lanes/{k}" for k, v in (d.get("lanes") or {}).items() if isinstance(v, dict) and "error" in v]
    if failed:
        out.append("Sections that failed: " + ", ".join(f"`{f}`" for f in failed) + ".")
    return "\n\n".join(out)


def rows_gemm_section() -> str | None:
    """bench/gemm_split_k.py: the expert's GEMMs at the row counts of parallel passes, cuBLAS and 8-bit."""
    d = load(RES / "gemm_split_k.json")
    if not d:
        return None
    names = ("expert_qkv", "expert_o", "expert_gate_up", "expert_down")
    if not all(n in d for n in names):
        return None
    ms = list(d[names[0]])
    rows = []
    for prov in ("torch_bf16", "torch_fp8", "vllm_fp8"):
        row = [prov]
        for m in ms:
            t = [d[n][m].get(prov, {}).get("us") for n in names]
            row.append("-" if None in t else f"{sum(t):.1f}")
        rows.append(row)
    return ("## Expert GEMMs by row count (bench/gemm_split_k.py)\n\n"
            "Sum over qkv, o, gate_up and down for one layer, us, weights streamed from DRAM (a parallel pass over R "
            "timesteps has 15 R rows; 18 layers per pass):\n\n"
            + table(["provider", *[f"{m[1:]} rows" for m in ms]], rows))


def gemm_section() -> str | None:
    d = load(RES / "phase0_gemm.json")
    if not d:
        return None
    classes = {"bf16": ("torch_bf16", "quack_bf16"), "8-bit": ("torch_fp8", "torch_fp8_rowwise", "quack_mxfp8", "vllm_fp8"),
               "4-bit": ("quack_nvfp4", "quack_mxfp4", "vllm_nvfp4")}
    layers, rows = {"prefix": 17, "siglip": 27}, []  # plus the prefix's last layer, which only runs qkv
    for group in ("prefix", "siglip"):
        for m in next(iter(d[group].values())):
            row = [f"{group}, {m[1:]} rows"]
            for provs in classes.values():
                best = {name: min(sh[m][p]["us"] for p in provs if "us" in sh[m].get(p, {}))
                        for name, sh in d[group].items()}
                total = sum(best.values()) * layers[group] + (best["qkv"] if group == "prefix" else 0)
                row.append(f"{sum(best.values()):.0f} us, {total / 1e3:.2f} ms")
            rows.append(row)
    return ("## Best measured GEMM time per layer, and per stage (bench/calib_gemm.py)\n\n"
            "Sum over qkv, o and the two MLP GEMMs of the fastest existing kernel for each, without attention, norms, "
            "activations or activation quantisation: a floor for each stage with today's kernels.\n\n"
            + table(["stage", *classes], rows))


def r1_section() -> str | None:
    t = load(RES / "r1/table.json")
    if not t:
        return None
    rows = []
    for key, a in t["arms"].items():
        if "subsets" not in a:
            continue
        c, q = a["subsets"]["clean"], a["subsets"]["perturbed"]
        pt = lambda sub, row: sub["rows"][row]["point"]  # noqa: E731
        shift = max(abs(v) for sub in (c, q) for v in pt(sub, "shift").values())
        fails = sorted(set(c["fails"]) | set(q["fails"]))
        want = a["anchor_expected"]
        anchor = "-" if want is None else f"must {'pass' if want else 'fail'}: " + ("ok" if a["anchor_ok"] else "**contradicted**")
        rows.append([f"`{key.split('__', 1)[1]}`", "PASS" if a["PASS"] else "fail",
                     f"{pt(c, 'e_mean'):.3f} / {pt(q, 'e_mean'):.3f}", f"{shift:.2f}", f"{pt(c, 'ooc'):.1f} / {pt(q, 'ooc'):.1f}",
                     f"{pt(c, 'spread'):.2f} / {pt(q, 'spread'):.2f}", ", ".join(fails) or "-", anchor])
    rows.sort(key=lambda r: (r[1] != "PASS", float(r[2].split(" / ")[0])))
    th = t["thresholds"]
    return ("## Quality gate R1 (scripts/dist_gate.py; clean / perturbed frames)\n\n"
            "Open loop and distributional: 512 clean DROID test frames from 128 episodes and 128 frames under each of six "
            f"perturbations, 64 chunks per frame. Pass: |mean shift| <= {th['mean_shift_abs_max']} seed-std in every action "
            f"dimension, energy distance <= {th['energy_mean_max']}, out-of-cloud excess <= {th['out_of_cloud_excess_max_points']:.0f} "
            f"points, spread ratio {th['spread_ratio'][0]}-{th['spread_ratio'][1]} ({th['spread_ratio_step_reduction'][0]}-"
            f"{th['spread_ratio_step_reduction'][1]} for fewer flow steps), gripper rows <= 1 point; each on the one-sided 95% "
            "episode-bootstrap bound. The table shows point estimates. R1 screens and ranks, it does not certify.\n\n" + table(
                ["arm", "R1", "energy distance", "largest shift", "out-of-cloud excess", "spread ratio", "failing rows", "anchor"],
                rows))


PROGRESS = [  # (ladder file, rung, what changed): the fastest gate-passing configuration, one GPU job after another
    ("ladder_base", "S6", "S6: 5 Euler steps, 8-bit MLPs (`kernels=best`), last full prefix layer K/V only (job 1353)"),
    ("ladder_tuned", "S6", "+ split-K expert GEMVs, tuned expert tiles (`PI05_SPLITK`, `PI05_TUNED_STEP`)"),
    ("ladder_vit", "S6", "+ Triton SigLIP GEMMs (`PI05_VIT_TRITON`, job 1354)"),
    ("ladder_base6", "S6", "same kernels, job 1358 (prefix Triton GEMMs off)"),
    ("ladder_rope", "S6", "+ RoPE and the K/V stash write in the split-K qkv GEMM (`PI05_SPLITK_ROPE`)"),
    ("ladder_rows0", "S6", "+ retuned expert attention tiles (`results/tuned_step_attn.json`, job 1361)"),
    ("ladder_vit2_off", "S6", "same kernels, job 1382"),
    ("ladder_vit2", "S6", "+ Triton SigLIP attention (`PI05_VIT_ATTN`)"),
    ("ladder_step4", "S6v", "+ FP8 SigLIP qkv projection (`weights=q1v`, job 1384)"),
    ("ladder_confirm", "C4a", "C4: 4 steps on the warped grid `warp4s070` from 1.03 x the noise (`noise=1.03`, job 1385)"),
]


def progress_section() -> str | None:
    """Wall time of the best gate-passing configuration as kernel work landed (bench/ladder.py, 1,000 calls each)."""
    rows = []
    for f, rung, what in PROGRESS:
        r = ((load(RES / f"{f}.json") or {}).get("rungs") or {}).get(rung) or {}
        w, st = (r.get("latency") or {}).get("wall_ms"), r.get("stages_ms")
        if not w or not st:
            continue
        rows.append([what, f"{w['p50']:.2f}", f"{w['p99']:.2f}", f"{st['vision_embed']:.2f}", f"{st['prefix']:.2f}",
                     f"{st['denoise']:.2f}"])
    if not rows:
        return None
    return ("## Toward 10 ms with frozen weights\n\n"
            "Each row is one ladder rung (`bench/ladder.py`: 1,000 calls, fresh noise per call) with the kernel flags "
            "`bench/lane_flags.py` chose in that job. Stages are CUDA-event times of each stage graph. Rebuilding the same "
            "configuration moves p50 by up to 0.15 ms (S6: 10.17 and 10.32 ms in job 1385).\n\n" + table(
                ["configuration", "p50 ms", "p99 ms", "vision", "prefix", "denoise"], rows))


R1_KERNEL_DIRS = [  # (results dir, what its arms ran on): the R1 arms sampled with real low-bit kernels, by GPU job
    ("r1_splitk", "job 1353: split-K expert step (PI05_SPLITK, tuned tiles)"),
    ("r1_vit", "job 1354: + Triton SigLIP GEMMs (PI05_VIT_TRITON)"),
    ("r1_q1b", "job 1355: as job 1354"),
    ("r1_parz", "job 1358: + RoPE in the split-K qkv GEMM (PI05_SPLITK_ROPE)"),
    ("r1_final", "job 1381: + split-K rows tiles (PI05_SPLITK_ROWS, PI05_SPLITK_ROWS_ROPE)"),
    ("r1_vit2", "jobs 1382-1383: + Triton SigLIP attention (PI05_VIT_ATTN), FP8 SigLIP qkv tiles"),
    ("r1_step4", "job 1384: as jobs 1382-1383"),
]


def r1_kernels_section() -> str | None:
    """Gate R1 for arms sampled with the lane's real kernels (kernels=best|group); the kernel flags differ per job."""
    rows = []
    for d, what in R1_KERNEL_DIRS:
        t = load(RES / d / "table.json")
        if not t:
            continue
        for key, a in t["arms"].items():
            if "subsets" not in a:
                continue
            c, q = a["subsets"]["clean"], a["subsets"]["perturbed"]
            pt = lambda sub, row: sub["rows"][row]["point"]  # noqa: E731
            shift = max(abs(v) for sub in (c, q) for v in pt(sub, "shift").values())
            fails = sorted(set(c["fails"]) | set(q["fails"]))
            rows.append([f"`{key.split('__', 1)[1]}`", what, "PASS" if a["PASS"] else "fail",
                         f"{pt(c, 'e_mean'):.3f} / {pt(q, 'e_mean'):.3f}", f"{shift:.3f}",
                         f"{pt(c, 'ooc'):.1f} / {pt(q, 'ooc'):.1f}", f"{pt(c, 'spread'):.2f} / {pt(q, 'spread'):.2f}",
                         ", ".join(fails) or "-"])
    if not rows:
        return None
    return ("## Gate R1 with the real kernels\n\n"
            "The same gate, for arms sampled on the fast lane's real 8-bit kernels instead of `kernels=fake`, one block per GPU "
            "job (each job ran the kernel flags of its date, so the same arm can appear twice). Point estimates as above; the "
            "verdict uses the bootstrap bounds.\n\n" + table(
                ["arm", "kernels", "R1", "energy distance", "largest shift", "out-of-cloud excess", "spread ratio",
                 "failing rows"], rows))


def study_section() -> str | None:
    """CPU studies on dev frames: bench/token_study.py (smoke runs excluded) and bench/sampler_study.py."""
    parts = []
    rows = []
    for f in sorted((RES / "token_study").glob("*.json")):
        if f.stem.startswith("smoke") or f.stem == "base":
            continue
        for v, r in load(f).items():
            rows.append([f"`{v}`", r["siglip_tokens"], f"{r['prefix_image_tokens']:.0f}", f"{r['energy_mean']:.3f}", f"{r['energy_p95']:.3f}",
                         f"{r['shift_max']:.2f}", f"{r['spread_ratio']:.2f}", f"{r['frames']} x {r['samples']}"])
    if rows:
        rows.sort(key=lambda r: float(r[3]))
        parts.append("## Token reductions, CPU study on dev frames (bench/token_study.py)\n\n"
                     "Same noise as the lossless run, so small samples resolve small effects; a screen for what to build, not a "
                     "gate result. Variants are `<siglip plan>/<prefix plan>`, explained in the script.\n\n" + table(
                         ["variant", "SigLIP tokens", "prefix image tokens", "energy distance", "p95", "largest shift",
                          "spread ratio", "frames x samples"], rows))
    rows = []
    for f in sorted((RES / "sampler_study").glob("*.json")):
        if f.stem.endswith("_fits") or f.stem.startswith("smoke"):
            continue
        for v, r in load(f).items():
            rows.append([f"`{v}`", r["passes"], f"{r['rel_l2_median']:.3f}", f"{r['energy_mean']:.4f}", f"{r['energy_p95']:.3f}",
                         f"{r['shift_max']:.3f}", f"{r['spread_ratio']:.3f}", f"{r['grip_switch_points']:+.2f}"])
    if rows:
        rows.sort(key=lambda r: (r[1], float(r[3])))
        parts.append("## Flow samplers, CPU study on dev frames (bench/sampler_study.py)\n\n"
                     "Distance to the 10-step output from the same noise. `passes` is the number of sequential expert passes. "
                     "A pass should cost about the same at 15 and 150 rows, because streaming the weights dominates; on the GPU "
                     "this is measured up to 64 rows only (bench/parallel_denoise.py measures the rest). `fitz:P` is the fast "
                     "lane's `schedule=parz<P>`, `fit:P` its `par<P>`.\n\n" + table(
                         ["sampler", "passes", "rel-L2 median", "energy distance", "p95", "largest shift", "spread ratio",
                          "gripper switch, points"], rows))
    rows = []
    for f in sorted((RES / "linear_study").glob("*.json")):
        if f.stem.startswith("smoke"):
            continue
        for v, r in load(f).items():
            rows.append([f"`{v}`", f"{r['energy_mean']:.3f}", f"{r['energy_p95']:.3f}", f"{r['shift_max']:.2f}",
                         f"{r['spread_ratio']:.2f}", r["fit_frames"]])
    if rows:
        rows.sort(key=lambda r: float(r[1]))
        parts.append("## Closed-form stand-ins for layers, CPU study on dev frames (bench/linear_study.py)\n\n"
                     "Ridge regressions fitted on frames of other episodes replace prefix or SigLIP MLPs (`lin`, `seq`, `prn`, "
                     "`vlin`) or the read-out of skipped layers (`cut`, `vcut`); `skip` is the unfitted version.\n\n" + table(
                         ["variant", "energy distance", "p95", "largest shift", "spread ratio", "fit frames"], rows))
    return "\n\n".join(parts) or None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(RES / "REPORT_generated.md"))
    p.add_argument("--force-overwrite", action="store_true",
                   help="allow overwriting the hand-maintained results/REPORT.md")
    args = p.parse_args()
    out_path = pathlib.Path(args.out).resolve()
    if out_path == (RES / "REPORT.md").resolve() and not args.force_overwrite:
        raise SystemExit("refusing to overwrite hand-maintained results/REPORT.md without --force-overwrite")
    parts = ["# pi0.5 (pi05_droid) on vLLM 0.31: results\n\nRTX PRO 6000 Blackwell Server Edition (SM120), batch 1."]
    for f in (latency_section, baseline_section, serving_section, parity_section, fast_lane_section, r1_section,
              progress_section, r1_kernels_section, study_section, parallel_section, gemm_section, rows_gemm_section, gate_section, micro_section):
        s = f()
        if s:
            parts.append(s)
    text = "\n\n".join(parts) + "\n"
    out_path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
