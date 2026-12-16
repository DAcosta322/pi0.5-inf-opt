#!/usr/bin/env python
"""R2 analysis, fixed before any closed-loop data: paired non-inferiority of a candidate arm against the reference.

Inputs are bench/polaris/polaris_eval.py outputs (one JSON line per episode). Episodes pair on (environment, episode,
perturbation): the same initial condition and, when both arms used the same --seed-base, the same policy noise.

  compare   candidate vs reference. Primary endpoint: rubric progress, margin 0.05; secondary: success, margin 0.10.
            Estimate = mean over environments of the per-environment mean paired difference (cand - ref), so each
            environment weighs the same whatever its pair count. One-sided 95% lower bounds from the normal
            approximation and from a stratified bootstrap (pairs resampled within environments); an endpoint passes
            when both bounds are above -margin. Non-binding futility: stop at a look (120 or 300 pairs) when the
            progress estimate itself is below -margin.
  pilot     A/A: two lossless arms with different seed bases. The SD of paired differences per environment gives the
            pairs per environment needed for the chosen power at the margin (true difference 0).

  python bench/ni_analysis.py compare results/r2/ref/episodes.jsonl results/r2/<arm>/episodes.jsonl
  python bench/ni_analysis.py pilot results/r2/ref/episodes.jsonl results/r2/aa/episodes.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from statistics import NormalDist

import numpy as np

ENDPOINTS = {"progress": 0.05, "success": 0.10}
LOOKS = (120, 300)


def load(path: str | pathlib.Path) -> dict[tuple, dict]:
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            key = (r["environment"], int(r["episode"]), r.get("perturb"))
            if key in out:
                raise SystemExit(f"{path}: duplicate episode {key}")
            out[key] = r
    return out


def paired(ref: dict, cand: dict, endpoint: str) -> dict[str, np.ndarray]:
    """{environment: cand - ref per paired episode} for the episodes present in both arms."""
    by_env: dict[str, list[float]] = {}
    for key in sorted(set(ref) & set(cand)):
        by_env.setdefault(key[0], []).append(float(cand[key][endpoint]) - float(ref[key][endpoint]))
    return {e: np.asarray(v, dtype=np.float64) for e, v in by_env.items()}


def stratified(diffs: dict[str, np.ndarray]) -> tuple[float, float]:
    """Equal-weight mean of per-environment means, and its standard error."""
    envs = [e for e, d in diffs.items() if len(d)]
    means = [diffs[e].mean() for e in envs]
    var = [diffs[e].var(ddof=1) / len(diffs[e]) if len(diffs[e]) > 1 else float("nan") for e in envs]
    return float(np.mean(means)), float(math.sqrt(np.sum(var)) / len(envs))


def bootstrap_lower(diffs: dict[str, np.ndarray], alpha: float, reps: int = 10_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    envs = [e for e, d in diffs.items() if len(d)]
    stats = np.zeros(reps)
    for e in envs:
        d = diffs[e]
        stats += d[rng.integers(0, len(d), (reps, len(d)))].mean(axis=1)
    return float(np.quantile(stats / len(envs), alpha))


def compare(ref: dict, cand: dict, alpha: float = 0.05, margins: dict[str, float] | None = None,
            reps: int = 10_000) -> dict:
    margins = margins or ENDPOINTS
    z = NormalDist().inv_cdf(1 - alpha)
    out = {"pairs": len(set(ref) & set(cand)), "alpha": alpha, "endpoints": {}}
    for endpoint, margin in margins.items():
        diffs = paired(ref, cand, endpoint)
        est, se = stratified(diffs)
        lo_normal, lo_boot = est - z * se, bootstrap_lower(diffs, alpha, reps)
        out["endpoints"][endpoint] = {
            "margin": margin, "estimate": est, "se": se, "lower_normal": lo_normal, "lower_bootstrap": lo_boot,
            "pass": bool(lo_normal > -margin and lo_boot > -margin),
            "per_environment": {e: {"n": int(len(d)), "mean_diff": float(d.mean()),
                                    "ref_mean": float(np.mean([ref[k][endpoint] for k in ref if k[0] == e
                                                                and k in cand]))}
                                for e, d in diffs.items()},
        }
    prog = out["endpoints"].get("progress")
    out["futility_stop"] = bool(prog and out["pairs"] >= LOOKS[0] and prog["estimate"] < -prog["margin"])
    out["pass"] = all(v["pass"] for v in out["endpoints"].values())
    return out


def pilot(ref: dict, aa: dict, alpha: float = 0.05, power: float = 0.9,
          margins: dict[str, float] | None = None) -> dict:
    margins = margins or ENDPOINTS
    za, zb = NormalDist().inv_cdf(1 - alpha), NormalDist().inv_cdf(power)
    out = {"pairs": len(set(ref) & set(aa)), "alpha": alpha, "power": power, "endpoints": {}}
    for endpoint, margin in margins.items():
        diffs = paired(ref, aa, endpoint)
        envs = [e for e, d in diffs.items() if len(d) > 1]
        sd = {e: float(diffs[e].std(ddof=1)) for e in envs}
        # Equal-weight estimator over E environments with n pairs each: SE = sqrt(mean_e sd_e^2 / n) / sqrt(E).
        mean_var = float(np.mean([s * s for s in sd.values()]))
        n_per_env = math.ceil(((za + zb) ** 2) * mean_var / (len(envs) * margin**2)) if envs else None
        est, se = stratified(diffs)
        out["endpoints"][endpoint] = {"margin": margin, "aa_estimate": est, "aa_se": se, "sd_by_environment": sd,
                                      "pairs_per_environment_needed": n_per_env}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("compare", "pilot"):
        s = sub.add_parser(name)
        s.add_argument("ref")
        s.add_argument("other")
        s.add_argument("--alpha", type=float, default=0.05)
        s.add_argument("--perturb", default="all", help='keep one perturbation kind ("none" for clean) or "all"')
        s.add_argument("--out", default=None)
    sub.choices["pilot"].add_argument("--power", type=float, default=0.9)
    args = p.parse_args()
    ref, other = load(args.ref), load(args.other)
    if args.perturb != "all":
        want = None if args.perturb == "none" else args.perturb
        ref = {k: v for k, v in ref.items() if k[2] == want}
        other = {k: v for k, v in other.items() if k[2] == want}
    res = compare(ref, other, args.alpha) if args.cmd == "compare" else pilot(ref, other, args.alpha, args.power)
    res.update(ref_file=args.ref, other_file=args.other, perturb=args.perturb)
    text = json.dumps(res, indent=1)
    if args.out:
        pathlib.Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
