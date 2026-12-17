"""Pick a noise scale from a scored R1 table of one model's arms at several noise=<g> levers (bench/a4_job.sh).

Among arms whose spread points lie in [0.95, 1.05] and whose out-of-cloud excess bound is at most 3 points in every
subset, the one with the lowest worst-subset energy bound; else among arms with spread in range; else among all.
Prints the scale ("" when the unscaled arm wins) on stdout and one line per arm on stderr.
  python3 -I bench/pick_noise.py results/r1_dev_a1_k1/scored/table.json
"""
import json
import re
import sys


def main(path: str) -> None:
    try:
        arms = json.load(open(path))["arms"]
    except (OSError, ValueError, KeyError) as e:
        print(f"no table: {e}", file=sys.stderr)
        return
    rows = []
    for name, a in arms.items():
        if "error" in a:
            continue
        m = re.search(r"noise=([0-9.]+)", name)
        subs = list(a["subsets"].values())
        e = max(s["rows"]["e_mean"]["bound"] for s in subs)
        ooc = max(s["rows"]["ooc"]["bound"] for s in subs)
        spread = [s["rows"]["spread"]["point"] for s in subs]
        in_range = all(0.95 <= x <= 1.05 for x in spread)
        rows.append((m.group(1) if m else "1", e, in_range, in_range and ooc <= 3.0))
        print(f"noise {rows[-1][0]}: worst-subset e_mean bound {e:.4f}, ooc bound {ooc:+.2f}, spread points "
              f"{[round(x, 3) for x in spread]}", file=sys.stderr)
    pool = [r for r in rows if r[3]] or [r for r in rows if r[2]] or rows
    if pool:
        best = min(pool, key=lambda r: r[1])
        print("" if best[0] == "1" else best[0])


if __name__ == "__main__":
    main(sys.argv[1])
