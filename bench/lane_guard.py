#!/usr/bin/env python
"""Exit non-zero unless the fast lane passed job 1213's checks (shared by the Phase 3+ GPU jobs).

The refactored lane (results/phase1_fast_new.json) must be as exact against the vLLM path as the frozen Phase 1 code
(results/phase1_fast.json), and every lever and plumbing check of results/phase3_smoke.json must have passed.
"""

import json
import sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"{path}: {e}")


def ok(v):
    return isinstance(v, dict) and "error" not in v


snap, new, smoke = (load(p) for p in ("results/phase1_fast.json", "results/phase1_fast_new.json",
                                      "results/phase3_smoke.json"))
a, b = snap.get("e2e", {}).get("parity_frames"), new.get("e2e", {}).get("parity_frames")
if not (ok(a) and ok(b)):
    sys.exit(f"parity_frames missing or failed: snapshot {a} new {b}")
if a["bitexact"] == a["n"] and b["bitexact"] != b["n"]:
    sys.exit(f"the refactored lane lost bit-exactness against the vLLM path: {b}")
if b["max_abs"] > a["max_abs"]:
    sys.exit(f"the refactored lane drifted from the vLLM path: {b['max_abs']} > {a['max_abs']}")
if smoke.get("status") != "ok":
    sys.exit(f"lossy smoke: {smoke.get('status')}")
failed = [k for k, v in smoke.get("configs", {}).items() if not ok(v) or not v.get("finite", True)]
checks = smoke.get("plumbing", {}).get("checks")
if not ok(checks):
    sys.exit(f"lossy smoke plumbing: {checks}")
failed += [k for k, v in checks.items() if isinstance(v, bool) and not v]
if failed:
    sys.exit(f"lossy smoke failed: {failed}")
print("guard ok:", b, {k: v for k, v in checks.items() if isinstance(v, bool)})
