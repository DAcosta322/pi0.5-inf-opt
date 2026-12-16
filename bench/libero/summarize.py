#!/usr/bin/env python3
"""Summarise one LIBERO arm (bench/libero/libero_eval.py output), or pair two arms.

  python3 -I bench/libero/summarize.py results/r2_libero/<arm>                 # success per suite and task
  python3 -I bench/libero/summarize.py results/r2_libero/<A> results/r2_libero/<B>   # paired difference B - A

The single-arm summary is also written to <arm>/summary.json. The paired view matches episodes on
(suite, task, trial, perturb) and reports the success difference B - A with a 95% interval from a bootstrap over
(suite, task) clusters, plus the discordant pairs. It is descriptive: the frozen analysis of the gate lives in
bench/ni_analysis.py. Standard library only.
"""

from __future__ import annotations

import json
import pathlib
import random
import statistics
import sys
from collections import defaultdict


def load(arm_dir: pathlib.Path) -> list[dict]:
    rows = []
    for path in sorted(arm_dir.glob("episodes*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def summary(rows: list[dict]) -> dict:
    by_suite: dict = defaultdict(list)
    by_task: dict = defaultdict(list)
    for r in rows:
        by_suite[r["suite"]].append(r)
        by_task[(r["suite"], r["task_id"])].append(r)
    out = {
        "episodes": len(rows),
        "success": sum(r["success"] for r in rows) / max(1, len(rows)),
        "errors": sum(r.get("error") is not None for r in rows),
        "seed_bases": sorted({r["seed_base"] for r in rows}),
        "perturb": sorted({str(r.get("perturb")) for r in rows}),
        "server": rows[0]["server"] if rows else None,
        "wall_s_mean": statistics.mean(r["wall_s"] for r in rows) if rows else None,
        "rtt_ms_p50_median": statistics.median(r["rtt_ms_p50"] for r in rows if r.get("rtt_ms_p50")) if rows else None,
        "server_ms_p50_median": (statistics.median(r["server_ms_p50"] for r in rows if r.get("server_ms_p50"))
                                 if rows else None),
        "suites": {},
    }
    for suite, rs in sorted(by_suite.items()):
        tasks = {str(t): {"n": len(v), "success": sum(r["success"] for r in v) / len(v)}
                 for (s, t), v in sorted(by_task.items()) if s == suite}
        out["suites"][suite] = {"n": len(rs), "success": sum(r["success"] for r in rs) / len(rs), "tasks": tasks}
    return out


def paired(a_rows: list[dict], b_rows: list[dict], boot: int = 4000, seed: int = 0) -> dict:
    key = lambda r: (r["suite"], r["task_id"], r["trial"], str(r.get("perturb")))  # noqa: E731
    a = {key(r): r["success"] for r in a_rows}
    b = {key(r): r["success"] for r in b_rows}
    common = sorted(set(a) & set(b))
    clusters: dict = defaultdict(list)
    for k in common:
        clusters[k[:2]].append(int(b[k]) - int(a[k]))
    if not common:
        return {"pairs": 0}
    diffs = [d for v in clusters.values() for d in v]
    keys = sorted(clusters)
    rng = random.Random(seed)
    stats = []
    for _ in range(boot):
        sample = [clusters[keys[rng.randrange(len(keys))]] for _ in keys]
        tot = sum(len(s) for s in sample)
        stats.append(sum(sum(s) for s in sample) / tot)
    stats.sort()
    return {
        "pairs": len(common),
        "a_success": sum(a[k] for k in common) / len(common),
        "b_success": sum(b[k] for k in common) / len(common),
        "diff_b_minus_a": sum(diffs) / len(diffs),
        "ci95": [stats[int(0.025 * boot)], stats[int(0.975 * boot) - 1]],
        "lower_one_sided_95": stats[int(0.05 * boot)],
        "b_only_success": sum(d > 0 for d in diffs),
        "a_only_success": sum(d < 0 for d in diffs),
        "clusters": len(keys),
    }


def main() -> None:
    dirs = [pathlib.Path(p) for p in sys.argv[1:]]
    if len(dirs) == 1:
        s = summary(load(dirs[0]))
        (dirs[0] / "summary.json").write_text(json.dumps(s, indent=1))
        print(f"{dirs[0].name}: {s['episodes']} episodes, success {s['success']:.4f}, errors {s['errors']}, "
              f"wall {s['wall_s_mean']}, rtt p50 {s['rtt_ms_p50_median']} ms, server {s['server_ms_p50_median']} ms")
        for suite, v in s["suites"].items():
            worst = sorted(v["tasks"].items(), key=lambda kv: kv[1]["success"])[:3]
            print(f"  {suite}: n {v['n']} success {v['success']:.4f}; lowest tasks "
                  + ", ".join(f"{t} {x['success']:.2f}" for t, x in worst))
    elif len(dirs) == 2:
        print(json.dumps(paired(load(dirs[0]), load(dirs[1])), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
