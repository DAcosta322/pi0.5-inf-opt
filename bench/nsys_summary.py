#!/usr/bin/env python
"""Per-stage kernel tables from an Nsight Systems report of bench/nsys_stages.py (CPU only).

For each NVTX range "<config>|<stage>|<iters>": the kernels that ran inside it, per replay of the stage graph:
  span     first kernel start to last kernel end, divided by the replays (the stage's GPU time under the tracer)
  busy     union of all kernel intervals (any stream); main = the same on the stream with the most kernel time
  kernels  kernel launches per replay; by name: calls and microseconds per replay, mean duration
plus the first replay's kernel sequence on the main stream (name, duration, idle gap before it) in the JSON output.

  python bench/nsys_summary.py results/nsys/lane.nsys-rep [--out results/nsys/lane_summary.json] [--top 25]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sqlite3
import subprocess


def export_sqlite(rep: pathlib.Path) -> pathlib.Path:
    db = rep.with_suffix(".sqlite")
    if not db.exists() or db.stat().st_mtime < rep.stat().st_mtime:
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "--output", str(db),
                        str(rep)], check=True)
    return db


def columns(con, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def load(db: pathlib.Path):
    con = sqlite3.connect(str(db))
    strings = dict(con.execute("SELECT id, value FROM StringIds"))
    ncols = columns(con, "NVTX_EVENTS")
    text = "COALESCE(text, (SELECT value FROM StringIds WHERE id = textId))" if "textId" in ncols else "text"
    ranges = [(t, s, e) for t, s, e in con.execute(
        f"SELECT {text}, start, end FROM NVTX_EVENTS WHERE end IS NOT NULL AND eventType = 59 ORDER BY start")
        if t and t.count("|") == 2]
    kcols = columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
    name_col = "shortName" if "shortName" in kcols else "demangledName"
    kernels = con.execute(
        f"SELECT start, end, streamId, {name_col}, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    return ranges, [(s, e, st, strings.get(n, str(n)), strings.get(d, str(d))) for s, e, st, n, d in kernels]


def union_ns(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def short(name: str, demangled: str) -> str:
    if name in ("Kernel2", "Kernel", "kernel") or len(name) < 4:
        name = demangled
    for cut in ("(", "<"):
        if cut in name and not name.startswith(("void cutlass", "cutlass")):
            name = name.split(cut)[0]
    return name.replace("void ", "")[:110]


def summarise(ranges, kernels, top: int):
    out = {}
    for label, r0, r1 in ranges:
        cfg, stage, iters = label.split("|")
        iters = int(iters)
        ks = [k for k in kernels if k[0] >= r0 and k[1] <= r1]
        if not ks:
            continue
        per_stream = collections.defaultdict(list)
        for k in ks:
            per_stream[k[2]].append((k[0], k[1]))
        main = max(per_stream, key=lambda st: sum(e - s for s, e in per_stream[st]))
        by_name = collections.defaultdict(lambda: [0, 0])
        for s, e, st, n, d in ks:
            agg = by_name[short(n, d)]
            agg[0] += 1
            agg[1] += e - s
        rows = sorted(by_name.items(), key=lambda kv: -kv[1][1])
        # first replay on the main stream: kernels until the per-replay count is reached
        mk = [k for k in ks if k[2] == main]
        n_main = len(mk) // iters
        seq, prev_end = [], None
        for s, e, st, n, d in mk[:n_main]:
            seq.append([short(n, d), round((e - s) / 1e3, 2), round((s - prev_end) / 1e3, 2) if prev_end else 0.0])
            prev_end = e
        out.setdefault(cfg, {})[stage] = {
            "span_us": round((ks[-1][1] - ks[0][0]) / iters / 1e3, 1),
            "busy_us": round(union_ns([(s, e) for s, e, *_ in ks]) / iters / 1e3, 1),
            "main_busy_us": round(union_ns(per_stream[main]) / iters / 1e3, 1),
            "kernels_per_replay": round(len(ks) / iters, 1),
            "main_kernels_per_replay": n_main,
            "streams": {str(st): round(sum(e - s for s, e in v) / iters / 1e3, 1) for st, v in per_stream.items()},
            "by_name": [{"name": n, "calls": round(c / iters, 1), "us": round(t / iters / 1e3, 1),
                         "mean_us": round(t / c / 1e3, 2)} for n, (c, t) in rows[: max(top, 1) * 4]],
            "first_replay_main": seq,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--out", default=None)
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()
    rep = pathlib.Path(args.report)
    db = export_sqlite(rep) if rep.suffix == ".nsys-rep" else rep
    summary = summarise(*load(db), args.top)
    out = pathlib.Path(args.out) if args.out else rep.with_name(rep.stem + "_summary.json")
    out.write_text(json.dumps(summary, indent=1))
    for cfg, stages in summary.items():
        for stage, s in stages.items():
            print(f"\n== {cfg} / {stage}: span {s['span_us']} us, busy {s['busy_us']} (main stream {s['main_busy_us']}), "
                  f"{s['kernels_per_replay']} kernels per replay ({s['main_kernels_per_replay']} on the main stream)")
            for r in s["by_name"][: args.top]:
                print(f"   {r['us']:9.1f} us  {r['calls']:6.1f} x {r['mean_us']:7.2f}  {r['name']}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
