#!/usr/bin/env python
"""Prepared track: can a cheap check on the two newest frames decide when the full model has to run instead (CPU, 2026-12-17)?

The prepared policy corrects a prefix computed on the frame 1/15 s earlier. It fails R1 when the image changes suddenly. The
check compares the newest images with the earlier ones (224 x 224 after resizing, 14 x 14 patches); frames above a threshold
take the full model, here the original model with other seeds (R1's null arm; H2 would add its own small error). For each
check and share of real (clean) frames sent to the full model: which R1 rows still fail, on clean frames, on frames whose
change lasts ("bridge") and on frames whose change starts with the newest frame ("news").

  python bench/fallback_probe.py --run results/r1_dev_b2 --ref results/r1_dev --data data/droid101_dev.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from pi05_vllm.change import change, sharpness  # noqa: E402


def changes(old: np.ndarray, new: np.ndarray) -> dict[str, float]:
    """Cheap measures of the change between [C, 224, 224, 3] uint8 images; the larger camera's value."""
    a, b = old.astype(np.float32).mean(-1), new.astype(np.float32).mean(-1)  # grey
    live = ~((a.max(-1) == 0) & (b.max(-1) == 0))  # not the letterbox rows
    out: dict[str, list[float]] = {}
    for c in range(a.shape[0]):
        rows = np.flatnonzero(live[c])
        lo, hi = rows[0] // 14 + (rows[0] % 14 > 0), (rows[-1] + 1) // 14
        p = [x[c, 14 * lo: 14 * hi].reshape(hi - lo, 14, 16, 14).transpose(0, 2, 1, 3).reshape(-1, 196) for x in (a, b)]
        d = p[1] - p[0]
        lap = [np.abs(4 * x[c, 1:-1, 1:-1] - x[c, :-2, 1:-1] - x[c, 2:, 1:-1] - x[c, 1:-1, :-2] - x[c, 1:-1, 2:])
               [14 * lo + 2: 14 * hi - 4] for x in (a, b)]
        sharp = [x[: len(x) // 14 * 14, :210].reshape(-1, 14, 15, 14).mean((1, 3)).ravel() + 0.5 for x in lap]
        mad, dc, sd = np.abs(d).mean(1), np.abs(d.mean(1)), [np.maximum(x.std(1), 1.0) for x in p]
        for k, v in {"mad": mad.mean(), "mad_med": np.median(mad), "mad_p25": np.quantile(mad, 0.25),
                     "dc_med": np.median(dc), "texture_med": np.median(np.abs(np.log(sd[1] / sd[0]))),
                     "sharp": abs(np.log(lap[1].mean() / max(lap[0].mean(), 1e-3))),
                     "sharp_med": np.median(np.abs(np.log(sharp[1] / sharp[0]))),
                     "sharp_shift": abs(np.median(np.log(sharp[1] / sharp[0]))),
                     "ac_med": np.median((d - d.mean(1, keepdims=True)).std(1))}.items():
            out.setdefault(k, []).append(float(v))
    return {k: max(v) for k, v in out.items()} | {"served": change(sharpness(new), sharpness(old))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="results/r1_dev_b2")
    p.add_argument("--ref", default="results/r1_dev")
    p.add_argument("--data", default="data/droid101_dev.npz")
    p.add_argument("--model", default="checkpoints/pi05_droid_vllm")
    p.add_argument("--shares", default="0,0.01,0.02,0.05,0.1,0.2,0.3")
    p.add_argument("--checks", default="", help="only these checks")
    p.add_argument("--out", default="")
    args = p.parse_args()
    from pi05_train.train_bridge import eval_pairs
    from scripts import dist_gate as g

    ref, null = (g.load_robot(next(pathlib.Path(args.ref).glob(f"{k}__*.npz"))) for k in ("ref", "null"))
    arms = {k: next(pathlib.Path(args.run).glob(f"cand__prepared_{k}__*.npz")) for k in ("bridge", "news")}
    with np.load(arms["bridge"]) as z:
        episode, kind = z["episode"], z["kind"].astype(str)
    clean = kind == "clean"
    stat, meas = {}, {}
    for k, f in arms.items():
        items = eval_pairs(args.data, args.model, int(clean.sum()), int((kind == kind[-1]).sum()), perturb_old=k != "news")
        assert [it["kind"] for it in items] == list(kind)
        m = [changes(it["old"], it["new"]) for it in items]
        meas[k] = {c: np.asarray([x[c] for x in m]) for c in m[0]}
        stat[k] = {}
        for name, sub in (("clean", clean), ("perturbed", ~clean)):
            s = g.seed_std(ref[sub])
            stat[k][name] = (g.per_frame(ref[sub], g.load_robot(f)[sub], s, False, null[sub]),
                             g.per_frame(ref[sub], null[sub], s, False, null[sub]))
    rows = []

    def gate(mine, full, use_full, ep):
        pf = {k: np.where(use_full.reshape(-1, *[1] * (v.ndim - 1)), full[k], v) for k, v in mine.items()}
        b = g.cluster_bootstrap(pf, ep, 1000, 0)
        hi = lambda k: float(np.quantile([x[k] for x in b], 0.95))
        sh = np.abs(np.quantile([x["shift"] for x in b], [0.05, 0.95], axis=0)).max()
        sp = np.quantile([x["spread_ratio"] for x in b], [0.05, 0.95])
        r = {"shift": float(sh), "e_mean": hi("energy_mean"), "e_p95": hi("energy_p95"), "ooc": hi("ooc_excess"),
             "spread_lo": float(sp[0]), "spread_hi": float(sp[1])}
        r["fails"] = [k for k, lim in (("shift", .05), ("e_mean", .03), ("e_p95", .15), ("ooc", 3)) if r[k] > lim]
        r["fails"] += ["spread"] if sp[0] < 0.8 or sp[1] > 1.05 else []
        return r

    # combined: the larger of two checks, each in ranks among the clean frames
    for a, b in (("dc_med", "sharp"), ("mad_p25", "sharp"), ("dc_med", "sharp_shift"), ("dc_med", "sharp_med")):
        rank = {c: np.sort(meas["bridge"][c][clean]) for c in (a, b)}
        for k in arms:
            meas[k][f"{a}|{b}"] = np.maximum(*(np.searchsorted(rank[c], meas[k][c]) / len(rank[c]) for c in (a, b)))
    only = args.checks.split(",") if args.checks else list(meas["news"]) + ["true error"]
    checks = [c for c in [*meas["news"], "true error"] if c in only]
    for c in checks:
        val = {k: (meas[k][c] if c != "true error" else None) for k in arms}
        if c == "true error":
            for k in arms:
                v = np.empty(len(kind))
                v[clean], v[~clean] = stat[k]["clean"][0]["energy"], stat[k]["perturbed"][0]["energy"]
                val[k] = v
        for share in map(float, args.shares.split(",")):
            thr = np.inf if share == 0 else float(np.quantile(val["bridge"][clean], 1 - share))
            row = {"check": c, "clean_share": share, "threshold": thr}
            for label, k, name, sub in (("clean", "bridge", "clean", clean), ("lasting", "bridge", "perturbed", ~clean),
                                        ("news", "news", "perturbed", ~clean)):
                use = val[k][sub] > thr
                row[label] = {"to_full": float(use.mean()), **gate(*stat[k][name], use, episode[sub])}
                if label == "news":
                    row["news_kinds"] = {q: float(use[kind[sub] == q].mean()) for q in dict.fromkeys(kind[sub])}
            rows.append(row)
            print(f"{c:12s} {share:4.0%} thr {thr:8.3f} | " + " | ".join(
                f"{n} full {row[n]['to_full']:4.0%} sh {row[n]['shift']:.3f} e {row[n]['e_mean']:.4f}/{row[n]['e_p95']:.3f} "
                f"ooc {row[n]['ooc']:+.2f} {'PASS' if not row[n]['fails'] else 'fails ' + ','.join(row[n]['fails'])}"
                for n in ("clean", "lasting", "news")), flush=True)
            if share in (0.05, 0.1):
                print("             news kinds sent to the full model:", {str(k): round(v, 2) for k, v in row["news_kinds"].items()})
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
