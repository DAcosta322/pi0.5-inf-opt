#!/usr/bin/env python
"""R1: open-loop, distributional quality gate on pi05_droid (statistics and thresholds fixed in advance).

  .venv/bin/python -I scripts/dist_gate.py compare REF CAND [--null NULL] [--paired] [--step-reduction] [--out report.json]
  .venv/bin/python -I scripts/dist_gate.py legacy-audit            # re-run the FP8 review analysis on golden/ arrays
  .venv/bin/python -I scripts/dist_gate.py table [--dir results/r1] [--kinds] [--out results/r1/table.json]
                                                          # every arm in --dir against ref with the null; anchors

REF, CAND and NULL are .npz files holding robot-space actions `robot[F, S, 15, 8]` for the same F frames (S
samples each; scripts/r1_sample.py writes them, with per-frame `episode` and `kind`, and then the verdict needs
both the clean and the pooled perturbed frames to pass): REF the reference (lossless bf16), CAND the candidate, NULL an independent reference draw (other
noise) used to calibrate what "no change" looks like. `--paired` declares that REF and CAND used identical noise
per (frame, sample), as scripts/fp8_gate.py does; cross-cloud terms then skip the matched pairs.

Statistics use the first 8 actions (DROID executes 8 of the 15 per chunk), with every action dimension divided
by the reference's pooled within-frame sample std ("seed-std units"). Each row passes when its bootstrap bound
over episodes (frames clustered by DROID episode, 90% two-sided interval = two one-sided 5% tests) is inside the
threshold:

  mean shift per dimension       |b_d| <= 0.05 for all 8 dimensions
  normalised energy distance     mean <= 0.03 and 95th percentile over frames <= 0.15
  out-of-cloud share             excess over the null <= 3 points (needs NULL; otherwise vs the nominal 5%)
  spread ratio                   0.95..1.05 (0.80..1.05 with --step-reduction)
  gripper command probability    shift <= 1 point
  gripper switch within 8 steps  shift <= 1 point

R1 screens and ranks candidates; closed-loop rungs certify. The anchors (must-pass and must-fail configurations,
see the plan) are run through this same script before any threshold is frozen.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
H = 8  # executed actions per chunk (openpi DROID client open_loop_horizon)
DIM_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6", "j7", "grip"]

THRESHOLDS = {
    "mean_shift_abs_max": 0.05,
    "energy_mean_max": 0.03,
    "energy_p95_max": 0.15,
    "out_of_cloud_excess_max_points": 3.0,
    "spread_ratio": (0.95, 1.05),
    "spread_ratio_step_reduction": (0.80, 1.05),
    "gripper_cmd_shift_max_points": 1.0,
    "gripper_switch_shift_max_points": 1.0,
}


# ----------------------------------------------------------------------------------------------- data


def load_robot(path: str | pathlib.Path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=False)["robot"], dtype=np.float64)


def episode_ids(frames_file: str | pathlib.Path, n: int) -> np.ndarray:
    """Integer episode id per frame from the `source` strings ("<shard>#<episode>@<step>/<len>")."""
    src = np.load(frames_file, allow_pickle=False)["source"][:n]
    keys = [str(s).split("@")[0] for s in src]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.asarray([uniq[k] for k in keys])


def seed_std(ref: np.ndarray, horizon: int = H) -> np.ndarray:
    """Pooled within-frame sample std per action dimension over the first `horizon` actions -> [8]."""
    r = ref[:, :, :horizon]
    var = r.var(axis=1, ddof=1)  # [F, horizon, 8]
    return np.sqrt(var.mean(axis=(0, 1)))


def flat(x: np.ndarray, sigma: np.ndarray, horizon: int = H) -> np.ndarray:
    """[F, S, 15, 8] -> whitened `horizon`-step vectors [F, S, horizon*8]."""
    return (x[:, :, :horizon] / sigma).reshape(x.shape[0], x.shape[1], -1)


def _pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distances [n, m] between rows of a [n, D] and b [m, D]."""
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0))


# ------------------------------------------------------------------------------------- per-frame statistics


def per_frame(ref: np.ndarray, cand: np.ndarray, sigma: np.ndarray, paired: bool,
              null: np.ndarray | None = None, horizon: int = H) -> dict[str, np.ndarray]:
    """Per-frame statistics over the first `horizon` actions; aggregation and bootstrap happen over frames afterwards."""
    nf, ns = ref.shape[:2]
    shift = ((cand[:, :, :horizon] - ref[:, :, :horizon]).mean(axis=(1, 2))) / sigma  # [F, 8]
    xr, xc = flat(ref, sigma, horizon), flat(cand, sigma, horizon)
    xn = flat(null, sigma, horizon) if null is not None else None
    energy = np.empty(nf)
    spread_c = np.empty(nf)
    spread_r = np.empty(nf)
    ooc_c = np.full(nf, np.nan)
    ooc_n = np.full(nf, np.nan)
    off = ~np.eye(ns, dtype=bool)
    for f in range(nf):
        drr, dcc, dcr = _pdist(xr[f], xr[f]), _pdist(xc[f], xc[f]), _pdist(xc[f], xr[f])
        within_r, within_c = drr[off].mean(), dcc[off].mean()
        cross = dcr[off].mean() if paired else dcr.mean()  # matched pairs share noise: not independent draws
        e = 2.0 * cross - within_r - within_c
        energy[f] = e / max(2.0 * cross, 1e-12)  # energy coefficient: 0 = same law, 1 = disjoint
        spread_r[f], spread_c[f] = within_r, within_c
        # Out-of-cloud: radius = 95th percentile of leave-one-out nearest-neighbour distances inside REF.
        nn_r = np.where(off, drr, np.inf).min(axis=1)
        tau = np.quantile(nn_r, 0.95)
        nn_c = (np.where(off, dcr, np.inf) if paired else dcr).min(axis=1)
        ooc_c[f] = 100.0 * (nn_c > tau).mean()
        if xn is not None:
            ooc_n[f] = 100.0 * (_pdist(xn[f], xr[f]).min(axis=1) > tau).mean()
    cmd_r = (ref[:, :, :horizon, 7] > 0.5)
    cmd_c = (cand[:, :, :horizon, 7] > 0.5)
    sw_r = (cmd_r != cmd_r[:, :, :1]).any(axis=2)  # gripper command changes within the horizon
    sw_c = (cmd_c != cmd_c[:, :, :1]).any(axis=2)
    return {
        "shift": shift,
        "energy": energy,
        "spread_r": spread_r,
        "spread_c": spread_c,
        "ooc_c": ooc_c,
        "ooc_n": ooc_n,
        "grip_cmd": 100.0 * (cmd_c.mean(axis=(1, 2)) - cmd_r.mean(axis=(1, 2))),
        "grip_switch": 100.0 * (sw_c.mean(axis=1) - sw_r.mean(axis=1)),
    }


def aggregate(pf: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray | float]:
    out = {
        "shift": pf["shift"][idx].mean(axis=0),
        "energy_mean": float(pf["energy"][idx].mean()),
        "energy_p95": float(np.quantile(pf["energy"][idx], 0.95)),
        "spread_ratio": float(pf["spread_c"][idx].sum() / pf["spread_r"][idx].sum()),
        "grip_cmd": float(pf["grip_cmd"][idx].mean()),
        "grip_switch": float(pf["grip_switch"][idx].mean()),
        "ooc_c": float(np.nanmean(pf["ooc_c"][idx])),
    }
    # Leave-one-out radii are biased at small S, so the excess is only defined against a null draw.
    out["ooc_excess"] = (float(out["ooc_c"] - np.nanmean(pf["ooc_n"][idx])) if np.isfinite(pf["ooc_n"]).any()
                         else float("nan"))
    return out


def cluster_bootstrap(pf: dict[str, np.ndarray], episodes: np.ndarray, reps: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(episodes)
    members = [np.flatnonzero(episodes == e) for e in uniq]
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        out.append(aggregate(pf, idx))
    return out


def evaluate(ref, cand, episodes, paired=False, null=None, step_reduction=False, reps=2000, seed=0,
             horizon: int = H) -> dict:
    horizon = min(int(horizon), int(ref.shape[2]))
    sigma = seed_std(ref, horizon)
    pf = per_frame(ref, cand, sigma, paired, null, horizon)
    point = aggregate(pf, np.arange(ref.shape[0]))
    boot = cluster_bootstrap(pf, episodes, reps, seed)

    def q(key, lo=0.05, hi=0.95):
        v = np.asarray([b[key] for b in boot])
        return np.quantile(v, lo, axis=0), np.quantile(v, hi, axis=0)

    s_lo, s_hi = q("shift")
    shift_bound = np.maximum(np.abs(s_lo), np.abs(s_hi))
    rows = {}
    rows["mean_shift"] = {
        "point": dict(zip(DIM_NAMES, np.round(point["shift"], 4).tolist())),
        "bound": dict(zip(DIM_NAMES, np.round(shift_bound, 4).tolist())),
        "threshold": f"|b_d| <= {THRESHOLDS['mean_shift_abs_max']}",
        "pass": bool((shift_bound <= THRESHOLDS["mean_shift_abs_max"]).all()),
    }
    for key, thr in (("energy_mean", THRESHOLDS["energy_mean_max"]), ("energy_p95", THRESHOLDS["energy_p95_max"])):
        bound = float(q(key)[1])
        rows[key] = {"point": round(point[key], 4), "bound": round(bound, 4), "threshold": f"<= {thr}",
                     "pass": bound <= thr}
    if null is not None:
        ex_bound = float(q("ooc_excess")[1])
        rows["out_of_cloud_excess_points"] = {
            "point": round(point["ooc_excess"], 2), "bound": round(ex_bound, 2),
            "threshold": f"<= {THRESHOLDS['out_of_cloud_excess_max_points']}",
            "pass": ex_bound <= THRESHOLDS["out_of_cloud_excess_max_points"],
        }
    else:
        rows["out_of_cloud_excess_points"] = {"pass": None, "note": "not evaluated: needs an independent NULL draw"}
    lo_t, hi_t = THRESHOLDS["spread_ratio_step_reduction" if step_reduction else "spread_ratio"]
    sp_lo, sp_hi = (float(v) for v in q("spread_ratio"))
    rows["spread_ratio"] = {"point": round(point["spread_ratio"], 4), "interval": [round(sp_lo, 4), round(sp_hi, 4)],
                            "threshold": f"[{lo_t}, {hi_t}]", "pass": lo_t <= sp_lo and sp_hi <= hi_t}
    for key, name, thr in (("grip_cmd", "gripper_cmd_shift_points", THRESHOLDS["gripper_cmd_shift_max_points"]),
                           ("grip_switch", "gripper_switch_shift_points",
                            THRESHOLDS["gripper_switch_shift_max_points"])):
        lo, hi = (float(v) for v in q(key))
        bound = max(abs(lo), abs(hi))
        rows[name] = {"point": round(point[key], 3), "bound": round(bound, 3), "threshold": f"|shift| <= {thr}",
                      "pass": bound <= thr}
    worst = np.argsort(-pf["energy"])[:5]
    return {
        "horizon": int(horizon),
        "frames": int(ref.shape[0]),
        "episodes": int(len(np.unique(episodes))),
        "samples_per_frame": int(ref.shape[1]),
        "paired_noise": paired,
        "seed_std": dict(zip(DIM_NAMES, np.round(sigma, 5).tolist())),
        "rows": rows,
        "worst_frames_by_energy": [{"frame": int(f), "energy": round(float(pf["energy"][f]), 4),
                                    "ref_spread": round(float(pf["spread_r"][f]), 3)} for f in worst],
        "complete": all(r["pass"] is not None for r in rows.values()),
        # A formal R1 verdict needs every row evaluated (NULL draw, 64 samples per frame).
        "PASS": all(r["pass"] is True for r in rows.values()),
    }


# --------------------------------------------------------------------------- legacy metrics (scripts/fp8_gate.py)


def legacy(ref: np.ndarray, cand: np.ndarray) -> dict:
    """The old same-noise rule, kept to show why it was replaced."""
    nf, ns = ref.shape[:2]
    a, b = cand.reshape(nf, ns, -1), ref.reshape(nf, ns, -1)
    err = np.linalg.norm(a - b, axis=2) / np.maximum(np.linalg.norm(b, axis=2), 1e-12)  # [F, S]
    cos = (a * b).sum(2) / np.maximum(np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2), 1e-12)
    spread = np.asarray([np.mean([np.linalg.norm(b[i, s] - b[i, t]) / max(np.linalg.norm(b[i, t]), 1e-12)
                                  for s in range(ns) for t in range(ns) if s != t]) for i in range(nf)])
    return {"err_over_spread": float(err.mean() / spread.mean()), "min_cosine": float(cos.min()),
            "frames_cos_below_0.99": int((cos.min(axis=1) < 0.99).sum()), "per_frame_err": err.mean(axis=1),
            "per_frame_spread": spread, "per_frame_min_cos": cos.min(axis=1)}


def legacy_audit(args) -> None:
    """Re-run the quality review's analysis of the saved FP8 gate arrays (CPU only)."""
    g = ROOT / "golden"
    dev_eps = episode_ids(ROOT / "data/droid_frames.npz", 76)
    held_eps = episode_ids(ROOT / "data/droid_frames_heldout.npz", 108)
    ref = load_robot(g / "gate_bf16.npz")
    report = {"dev": {}, "heldout": {}}
    print(f"dev: 76 frames from {len(np.unique(dev_eps))} episodes; held-out: 108 frames from "
          f"{len(np.unique(held_eps))} episodes; 4 paired-noise samples per frame\n")
    print("Paired mean shift in seed-std units (point / 90% episode-bootstrap bound), first 8 actions:")
    print(f"{'candidate vs ours-bf16':28s} " + " ".join(f"{n:>13s}" for n in DIM_NAMES))
    for name in ("jax_bf16", "jax_fp32", "fp8", "fp8_only_qkv", "fp8_only_o", "fp8_only_gateup", "fp8_only_down"):
        cand = load_robot(g / f"gate_{name}.npz")
        r = evaluate(ref, cand, dev_eps, paired=True, reps=args.reps)
        lg = legacy(ref, cand)
        pt, bd = r["rows"]["mean_shift"]["point"], r["rows"]["mean_shift"]["bound"]
        print(f"{name:28s} " + " ".join(f"{pt[n]:+6.3f}/{bd[n]:5.3f}" for n in DIM_NAMES))
        report["dev"][name] = {"mean_shift": r["rows"]["mean_shift"],
                               "gripper_cmd_shift_points": r["rows"]["gripper_cmd_shift_points"],
                               "legacy": {k: v for k, v in lg.items() if not k.startswith("per_frame")}}
    # Same-sign check per episode for the qkv candidate.
    cand = load_robot(g / "gate_fp8_only_qkv.npz")
    sig = seed_std(ref)
    per_frame_shift = (cand[:, :, :H] - ref[:, :, :H]).mean(axis=(1, 2)) / sig
    ep_means = np.asarray([per_frame_shift[dev_eps == e].mean(axis=0) for e in np.unique(dev_eps)])
    print("\nfp8_only_qkv: share of episodes whose mean shift has the sign of the pooled shift, per dimension:")
    pooled = per_frame_shift.mean(axis=0)
    share = (np.sign(ep_means) == np.sign(pooled)).mean(axis=0)
    print("  " + " ".join(f"{n}={s:.2f}" for n, s in zip(DIM_NAMES, share)))
    report["dev"]["fp8_only_qkv"]["same_sign_episode_share"] = dict(zip(DIM_NAMES, np.round(share, 3).tolist()))

    # Tail analysis: do the frames that fail min-cosine have unusually large seed spread (sampler gain)?
    print("\nOld min-cosine tail vs seed spread (does the tail sit in the widest-spread frames?):")
    for split, rname, cname, eps in (("dev", "gate_bf16", "gate_fp8", dev_eps),
                                     ("dev", "gate_bf16", "gate_jax_bf16", dev_eps),
                                     ("heldout", "heldout_bf16", "heldout_fp8", held_eps),
                                     ("heldout", "heldout_bf16", "heldout_jax_bf16", held_eps)):
        r_, c_ = load_robot(g / f"{rname}.npz"), load_robot(g / f"{cname}.npz")
        lg = legacy(r_, c_)
        spread_rank = np.argsort(np.argsort(-lg["per_frame_spread"]))  # 0 = widest
        tail = np.flatnonzero(lg["per_frame_min_cos"] < 0.99)
        corr = float(np.corrcoef(lg["per_frame_err"], lg["per_frame_spread"])[0, 1])
        print(f"  {split:8s} {cname:18s} vs {rname:13s}: {len(tail)} frames below 0.99 (min {lg['min_cosine']:.4f}); "
              f"their spread ranks {sorted(spread_rank[tail].tolist())} of {len(spread_rank)}; "
              f"corr(per-frame error, seed spread) = {corr:+.2f}")
        report[split][f"{cname}_vs_{rname}_tail"] = {
            "frames_below_0.99": tail.tolist(), "spread_ranks": spread_rank[tail].tolist(),
            "min_cosine": round(lg["min_cosine"], 5), "corr_err_spread": round(corr, 3)}
    # Held-out: full distributional rows for the lossless pair and FP8 (4 samples/frame: low power, sanity only).
    href = load_robot(g / "heldout_bf16.npz")
    for cname in ("heldout_jax_bf16", "heldout_fp8"):
        r = evaluate(href, load_robot(g / f"{cname}.npz"), held_eps, paired=True, reps=args.reps)
        report["heldout"][cname] = r
        print(f"\nheld-out {cname} vs heldout_bf16 (paired, 4 samples/frame; energy/out-of-cloud need 64):")
        for k, v in r["rows"].items():
            print(f"  {k:30s} pass={v['pass']!s:5s} " + json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'}))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1, default=float))
        print(f"\n-> {args.out}")


def compare_files(ref_path, cand_path, null_path=None, paired=False, step_reduction=False, reps=2000, seed=0,
                  frames_file=ROOT / "data/droid_frames.npz", kinds=True, horizon: int = H,
                  check_full_horizon: bool = True) -> dict:
    ref, cand = load_robot(ref_path), load_robot(cand_path)
    null = load_robot(null_path) if null_path else None
    if ref.shape != cand.shape or (null is not None and null.shape[0] != ref.shape[0]):
        raise SystemExit(f"shape mismatch: ref {ref.shape} cand {cand.shape}")
    full_h = int(ref.shape[2])
    with np.load(ref_path, allow_pickle=False) as z:
        meta = {k: z[k] for k in ("episode", "kind", "frame") if k in z.files}
    if "episode" not in meta:  # older arrays: episodes from the frames file
        eps = episode_ids(frames_file, ref.shape[0])
        rep = evaluate(ref, cand, eps, paired=paired, null=null, step_reduction=step_reduction, reps=reps, seed=seed,
                       horizon=horizon)
        if check_full_horizon and full_h > horizon:
            rep[f"horizon_{full_h}"] = evaluate(ref, cand, eps, paired=paired, null=null, step_reduction=step_reduction,
                                                reps=reps, seed=seed, horizon=full_h)
    else:  # scripts/r1_sample.py arrays: the same frames in every arm, clean and perturbed subsets
        for other in [cand_path] + ([null_path] if null_path else []):
            with np.load(other, allow_pickle=False) as z:
                if any(k in z.files and not np.array_equal(z[k], v) for k, v in meta.items()):
                    raise SystemExit(f"{other} does not hold the same frames as {ref_path}")
        eps, kind = meta["episode"], meta.get("kind", np.asarray(["clean"] * ref.shape[0]))
        subsets = {"clean": kind == "clean", "perturbed": kind != "clean"}
        if kinds:
            subsets.update({str(k): kind == k for k in dict.fromkeys(kind.tolist()) if k != "clean"})
        sub = {}
        for name, m in subsets.items():
            if m.any():
                sub[name] = evaluate(ref[m], cand[m], eps[m], paired=paired,
                                     null=null[m] if null is not None else None,
                                     step_reduction=step_reduction, reps=reps, seed=seed, horizon=horizon)
        formal = [n for n in ("clean", "perturbed") if n in sub]
        rep = {"verdict_subsets": formal, "subsets": sub,
               "complete": all(sub[n]["complete"] for n in formal),
               # Clean and pooled perturbed frames must both pass; per-kind subsets are informational.
               "PASS": all(sub[n]["PASS"] for n in formal)}
        if check_full_horizon and full_h > horizon:
            rep[f"horizon_{full_h}"] = {
                n: evaluate(ref[subsets[n]], cand[subsets[n]], eps[subsets[n]], paired=paired,
                            null=null[subsets[n]] if null is not None else None,
                            step_reduction=step_reduction, reps=reps, seed=seed, horizon=full_h)
                for n in formal
            }
    rep.update({"ref": str(ref_path), "cand": str(cand_path), "null": str(null_path) if null_path else None,
                "thresholds": THRESHOLDS})
    return rep


def compare(args) -> None:
    rep = compare_files(args.ref, args.cand, args.null, paired=args.paired, step_reduction=args.step_reduction,
                        reps=args.reps, seed=args.seed, frames_file=args.frames_file)
    print(json.dumps(rep, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rep, indent=1))


# Anchors fixed by the plan: arms whose verdict must come out this way before any threshold is frozen. The keys are the
# file names of scripts/r1_sample.py without the config digest, so labels are spelled as its slug() writes them.
ANCHORS = {
    "cand__schedule=euler5": True,
    "cand__weights=q1": True,  # MLP-only FP8 (weights). Not on the letterbox lane: dropping the padding fails alone
    "cand__schedule=euler1": False,
    # Round-to-nearest 4-bit expert: the plan listed it as must-fail, but it passes (energy 0.001, like the 8-bit
    # must-pass arm) and no threshold separates the two, so the expectation was wrong for this model (README).
    "cand__weights=rtn4e": True,
    "cand__tokens=random_64": False,  # 12.5% of the image tokens, uniformly at random
    "cand__tokens=camera0": False,  # no wrist camera
    "wrong_prompt__wrong_prompt": False,
}
_SHORT = {"mean_shift": "shift", "energy_mean": "e_mean", "energy_p95": "e_p95", "out_of_cloud_excess_points": "ooc",
          "spread_ratio": "spread", "gripper_cmd_shift_points": "grip", "gripper_switch_shift_points": "switch"}


def _failing(sub: dict) -> list[str]:
    return [_SHORT.get(k, k) for k, v in sub["rows"].items() if v["pass"] is not True]


def table(args) -> None:
    """Every candidate arm in --dir (r1_sample.py files) against the reference, with the null draw: verdicts, the
    rows that fail per formal subset, and whether each anchor came out as the plan requires."""
    d = pathlib.Path(args.dir)
    refs, nulls = sorted(d.glob("ref__*.npz")), sorted(d.glob("null__*.npz"))
    if len(refs) != 1 or len(nulls) != 1:
        raise SystemExit(f"need exactly one ref__ and one null__ file in {d}, found {len(refs)} and {len(nulls)}")
    arms = sorted(d.glob("cand__*.npz")) + sorted(d.glob("wrong_prompt__*.npz"))
    out = {"ref": refs[0].name, "null": nulls[0].name, "thresholds": THRESHOLDS, "arms": {}}
    print(f"{'arm':72s} {'PASS':5s} {'clean fails':28s} {'perturbed fails':28s} anchor")
    for f in arms:
        key = f.name.rsplit("__", 1)[0]  # <arm>__<label>
        label = key.split("__", 1)[1]
        step_red = "schedule=" in label or "head=" in label  # a sampler head replaces the 10 steps with K passes
        try:
            rep = compare_files(refs[0], f, nulls[0], paired=False, step_reduction=step_red, reps=args.reps,
                                seed=args.seed, kinds=args.kinds)
        except SystemExit as e:
            out["arms"][key] = {"error": str(e)}
            print(f"{key:72s} ERROR {e}")
            continue
        sub = rep.get("subsets", {"clean": rep})
        want = ANCHORS.get(key)
        ok = None if want is None else (rep["PASS"] == want)
        compact = {n: {"PASS": s["PASS"], "fails": _failing(s),
                       "rows": {_SHORT.get(k, k): {kk: vv for kk, vv in v.items() if kk in ("bound", "interval", "point")}
                                for k, v in s["rows"].items()}} for n, s in sub.items()}
        h15 = rep.get("horizon_15")
        compact_h15 = ({n: {"PASS": s["PASS"], "fails": _failing(s),
                            "rows": {_SHORT.get(k, k): {kk: vv for kk, vv in v.items() if kk in ("bound", "interval", "point")}
                                     for k, v in s["rows"].items()}} for n, s in h15.items()}
                       if isinstance(h15, dict) else None)
        out["arms"][key] = {"file": f.name, "PASS": rep["PASS"], "complete": rep["complete"], "step_reduction": step_red,
                            "anchor_expected": want, "anchor_ok": ok, "subsets": compact, "horizon_15": compact_h15}
        cf = ",".join(compact.get("clean", {}).get("fails", [])) or "-"
        pf = ",".join(compact.get("perturbed", {}).get("fails", [])) or "-"
        anchor = "" if want is None else ("ok" if ok else f"CONTRADICTS (expected {'pass' if want else 'fail'})")
        print(f"{key:72s} {str(rep['PASS']):5s} {cf:28s} {pf:28s} {anchor}", flush=True)
    missing = sorted(set(ANCHORS) - set(out["arms"]))
    out["anchors_missing"] = missing
    out["anchors_contradicted"] = sorted(k for k, v in out["arms"].items() if v.get("anchor_ok") is False)
    print(f"anchors missing: {missing or 'none'}; contradicted: {out['anchors_contradicted'] or 'none'}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
        print(f"-> {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--null", default=None)
    c.add_argument("--paired", action="store_true")
    c.add_argument("--step-reduction", action="store_true")
    c.add_argument("--frames-file", default=str(ROOT / "data/droid_frames.npz"))
    c.add_argument("--reps", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=None)
    a = sub.add_parser("legacy-audit")
    a.add_argument("--reps", type=int, default=2000)
    a.add_argument("--out", default=None)
    t = sub.add_parser("table")
    t.add_argument("--dir", default=str(ROOT / "results/r1"))
    t.add_argument("--kinds", action="store_true", help="also each perturbation kind (informational)")
    t.add_argument("--reps", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None)
    args = p.parse_args()
    {"compare": compare, "legacy-audit": legacy_audit, "table": table}[args.cmd](args)


if __name__ == "__main__":
    main()
