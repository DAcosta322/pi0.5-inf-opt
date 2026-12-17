"""This project's Modal spend, from Modal's own billing report.

Counts apps whose names start with `pi05-`. The workspace also runs other people's apps, so its total is not this
project's spend. Modal reports whole hours only, so the hour in progress is missing.

  .venv/bin/python -I scripts/modal_spend.py                           # since the move to Modal
  .venv/bin/python -I scripts/modal_spend.py --since "2026-12-16 16:00"  # local time
"""
import argparse
import collections
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path


def summarise(rows, since_utc, prefix="pi05-"):
    """Total cost, cost per app and the last reported hour (UTC) of rows at or after since_utc."""
    total, by_app, last = 0.0, collections.Counter(), None
    for r in rows:
        if not r["description"].startswith(prefix):
            continue
        t = dt.datetime.fromisoformat(r["interval_start"])
        if t < since_utc:
            continue
        cost = float(r["cost"])
        total += cost
        by_app[r["description"]] += cost
        last = t if last is None or t > last else last
    return total, by_app, last


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2026-12-15 00:00", help="local time, YYYY-MM-DD[ HH:MM]")
    p.add_argument("--top", type=int, default=15, help="apps to list")
    a = p.parse_args()
    since_utc = dt.datetime.fromisoformat(a.since).astimezone(dt.timezone.utc).replace(tzinfo=None)
    modal = Path(sys.executable).with_name("modal")
    modal = str(modal) if modal.exists() else shutil.which("modal")
    out = subprocess.run([modal, "billing", "report", "--start", since_utc.date().isoformat(), "-r", "h", "--json"],
                         check=True, capture_output=True, text=True).stdout
    total, by_app, last = summarise(json.loads(out), since_utc)
    if last is None:
        print(f"no pi05- spend reported since {a.since}")
        return
    end_local = (last + dt.timedelta(hours=1)).replace(tzinfo=dt.timezone.utc).astimezone()
    print(f"pi05- apps since {a.since} (local), through {end_local:%Y-%m-%d %H:%M}: ${total:.2f}")
    for name, cost in by_app.most_common(a.top):
        print(f"  {cost:8.2f}  {name}")


if __name__ == "__main__":
    main()
