#!/usr/bin/env python
"""Paired non-inferiority of a LIBERO arm against the reference arm (bench/libero/libero_eval.py outputs).

Uses the estimator of bench/ni_analysis.py, with the 40 (suite, task) pairs as strata:
- the estimate is the equal-weight mean over strata of the mean paired difference (arm - ref) in success;
- its one-sided 95% lower bounds come from the normal approximation and from a bootstrap of pairs within strata;
- an arm passes when both bounds are above -margin.

Pairs match on (suite, task, trial, perturbation). Both arms use the same request seeds.

Fixed on 2026-12-13, before any perturbed LIBERO data existed:
- clean arms: 2,000 pairs (50 trials per task), margin 2 points (the plan's LIBERO margin). The clean data of job 1468
  were collected before this script; on them it repeats the analysis recorded in results/REPORT.md.
- perturbed arms: the six pi05_vllm/perturb.py kinds x 40 tasks x trials 0-9 = 2,400 pairs, margin 2 points. Each
  task's stratum pools its six kinds, which have equal counts.
- Differences per perturbation kind and per suite are descriptive only.

  python bench/libero/ni_libero.py results/r2_libero/ref results/r2_libero/<arm> [--margin 0.02] [--out f.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # bench/, for ni_analysis
import ni_analysis as ni  # noqa: E402


def load(arm_dir: str | pathlib.Path) -> dict[tuple, dict]:
    """{(suite/task, trial, perturb): episode} with success as 0.0 / 1.0."""
    out: dict[tuple, dict] = {}
    for path in sorted(pathlib.Path(arm_dir).glob("episodes*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (f'{r["suite"]}/{r["task_id"]}', int(r["trial"]), r.get("perturb"))
            if key in out:
                raise SystemExit(f"{arm_dir}: duplicate episode {key}")
            out[key] = {"success": float(bool(r["success"])), "steps": int(r["steps"])}
    if not out:
        raise SystemExit(f"{arm_dir}: no episodes")
    return out


def describe(ref: dict, arm: dict) -> dict:
    """Success of both arms, the stratified difference and the discordant pairs, on the common pairs."""
    common = set(ref) & set(arm)
    if not common:
        return {"pairs": 0}
    r = {k: ref[k] for k in common}
    a = {k: arm[k] for k in common}
    est, se = ni.stratified(ni.paired(r, a, "success"))
    return {
        "pairs": len(common),
        "ref_success": sum(v["success"] for v in r.values()) / len(common),
        "arm_success": sum(v["success"] for v in a.values()) / len(common),
        "difference": est,
        "se": se,
        "only_ref_succeeds": sum(r[k]["success"] > a[k]["success"] for k in common),
        "only_arm_succeeds": sum(a[k]["success"] > r[k]["success"] for k in common),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref")
    p.add_argument("arm")
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    ref, arm = load(args.ref), load(args.arm)
    res = ni.compare(ref, arm, args.alpha, {"success": args.margin})
    gate = res["endpoints"]["success"]
    gate.pop("per_environment", None)
    by_kind, by_suite = defaultdict(set), defaultdict(set)
    for k in set(ref) & set(arm):
        by_kind[str(k[2])].add(k)
        by_suite[k[0].split("/")[0]].add(k)
    pick = lambda d, ks: {k: d[k] for k in ks}  # noqa: E731
    out = {
        "ref": args.ref,
        "arm": args.arm,
        "pairs": res["pairs"],
        "unpaired": {"ref": len(set(ref) - set(arm)), "arm": len(set(arm) - set(ref))},
        "alpha": args.alpha,
        "margin": args.margin,
        "success": gate,
        "pass": gate["pass"],
        "overall": describe(ref, arm),
        "by_perturbation": {kind: describe(pick(ref, ks), pick(arm, ks)) for kind, ks in sorted(by_kind.items())},
        "by_suite": {suite: describe(pick(ref, ks), pick(arm, ks)) for suite, ks in sorted(by_suite.items())},
    }
    text = json.dumps(out, indent=1)
    if args.out:
        pathlib.Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
