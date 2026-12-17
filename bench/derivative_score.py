#!/usr/bin/env python
"""Put the derivative policy's parts (scripts/r1_sample_derivative.py) together and score them with R1, on the CPU (2026-12-17).

  x = earlier frame's finished actions + cap(images' part + state's part);  frames whose images changed by more than --limit take H2's
  python bench/derivative_score.py results/deriv_lags_bridge --lags 1,4,7 --caps 0,3,5,8
--full: H2's samples on the same frames for the fallback (none: no fallback). --save DIR writes cand__*.npz for bench/score_r1_dir.sh.
The cap is in units of the original model's action std across noises on the dev frames (--sd-from), fixed for every set.
"""

from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(prefix: str) -> dict:
    parts = [np.load(f) for f in sorted(glob.glob(prefix + "_s*.npz"))]
    if not parts:
        raise SystemExit(f"no {prefix}_s*.npz")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if parts[0][k].ndim and k != "lags"}
    order = np.argsort(out["index"])
    return {k: v[order] for k, v in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefix", nargs="+", help="<out>_<arm> of one or more runs; a news run takes its clean frames from the first")
    p.add_argument("--ref", default=str(ROOT / "results/r1_dev"))
    p.add_argument("--sd-from", default=str(ROOT / "results/r1_dev"))
    p.add_argument("--full", default=str(ROOT / "results/r1_dev_b2_engine/cand__full__000000000000.npz"))
    p.add_argument("--lags", default="1")
    p.add_argument("--caps", default="0,5", help="0: no cap")
    p.add_argument("--limits", default="9,0.08", help="change limits; 9: no fallback")
    p.add_argument("--state", default="state", choices=("state", "grip", "none"), help="all 8 entries, the gripper's alone, or no state part")
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--save", default="")
    args = p.parse_args()
    from pi05_train.derivative import capped
    from pi05_vllm.openpi_compat import load_norm_stats
    from scripts import dist_gate as g

    ref, null = (g.load_robot(next(pathlib.Path(args.ref).glob(f"{k}__*.npz"))) for k in ("ref", "null"))
    full = g.load_robot(args.full) if args.full else None
    sd = g.seed_std(g.load_robot(next(pathlib.Path(args.sd_from).glob("ref__*.npz"))))
    stats = load_norm_stats(ROOT / "checkpoints/pi05_droid_vllm/norm_stats.json")["actions"]
    pad = len(stats.q01) - 8  # the stored actions hold the robot's 8 dims, the statistics all 32
    raw = lambda x: stats.unnormalize(np.pad(x.astype(np.float64), [(0, 0)] * (x.ndim - 1) + [(0, max(pad, 0))]))[..., :8]  # noqa: E731
    first = load(args.prefix[0])

    def show(tag, y, i, ep, clean):
        o = []
        for name, s in (("clean", clean), ("changed", ~clean)):
            if not s.any():
                continue
            r = g.evaluate(ref[i][s], y[s], ep[s], null=null[i][s], reps=args.reps)["rows"]
            b = r["mean_shift"]["bound"]
            k = max(b, key=lambda q: b[q])
            fails = [a for a, v in r.items() if not v["pass"]]
            o.append(f"{name}: {k} {b[k]:.3f} e {r['energy_mean']['bound']:.4f}/{r['energy_p95']['bound']:.3f} ooc "
                     f"{r['out_of_cloud_excess_points']['bound']:+.2f} spr {r['spread_ratio']['interval']} {'PASS' if not fails else fails}")
        print(f"{tag:46s} " + " | ".join(o), flush=True)

    for prefix in args.prefix:
        z = load(prefix)
        if prefix != args.prefix[0]:  # clean frames: the first run's
            keep = first["kind"].astype(str) == "clean"
            z = {k: np.concatenate([first[k][keep], z[k][z["kind"].astype(str) != "clean"]]) for k in z}
        i, ep, clean = z["index"], z["episode"], z["kind"].astype(str) == "clean"
        base = raw(z["base"])
        print(f"{prefix}: {clean.sum()} clean, {(~clean).sum()} changed", flush=True)
        show("the earlier frame's actions, same rows", base, i, ep, clean)
        for lag in args.lags.split(","):
            d = raw(z["base"] + z[f"lin{lag}"] + (0 if args.state == "none" else z[f"{args.state}{lag}"])) - base
            for cap in map(float, args.caps.split(",")):
                y = base + (capped(d, sd, cap) if cap else d)
                for limit in map(float, args.limits.split(",")):
                    use = z["change"] > limit
                    if use.any() or limit == 9:
                        out = np.where(use[:, None, None, None], full[i], y) if full is not None else y
                        name = f"lag {lag}, cap {cap:g}" + (f", {use[clean].mean():.1%}/{use[~clean].mean() if (~clean).any() else 0:.1%} to H2" if limit < 9 else "")
                        show(name, out, i, ep, clean)
                        if args.save:
                            pathlib.Path(args.save).mkdir(parents=True, exist_ok=True)
                            label = f"deriv_{pathlib.Path(prefix).name.split('_')[-1]}+lag={lag}+cap={cap:g}" + (f"+full@{limit:g}" if limit < 9 else "")
                            np.savez(pathlib.Path(args.save) / f"cand__{label}__000000000000.npz", robot=out.astype(np.float32), episode=ep,
                                     kind=z["kind"], label=label, digest="000000000000", seeds="B", samples=out.shape[1], change=z["change"])


if __name__ == "__main__":
    main()
