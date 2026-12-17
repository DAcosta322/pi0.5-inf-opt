#!/usr/bin/env bash
# Phase 3 GPU work in one allocation: the few-step sampler fit, then R1 samples (reference, null, anchors, levers).
#   scripts/gpu_run.sh --time 03:00:00 bash bench/phase3_job.sh
# bash reads this file when the job starts: edit it atomically (write a copy, then mv) while the job is queued.
# Runs only if the previous job's checks pass: the refactored fast lane (results/phase1_fast_new.json) is as exact
# against the vLLM path as the frozen Phase 1 code (results/phase1_fast.json), and every lever and plumbing check
# of results/phase3_smoke.json passed. R1 verdicts (scripts/dist_gate.py compare) run afterwards on the CPU.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase3 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"

python - <<'EOF' || { echo "guard failed: Phase 3 steps not run"; exit 3; }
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
EOF

TAIL_LINES=25
. bench/job_common.sh   # run, finish

run 30m calibrate_sampler python scripts/calibrate_sampler.py --out results/phase3_sampler.json
run 30m r1_reference      python scripts/r1_sample.py --arms ref,null
run 50m r1_anchors        python scripts/r1_sample.py --wrong-prompt \
                            --configs "schedule=euler5;schedule=euler1;tokens=camera0;tokens=random:64"
LEVERS="patches=letterbox;schedule=euler3;schedule=euler2"
[ -f results/sampler_fits.json ] && LEVERS="patches=letterbox;schedule=fit3;schedule=fit2;schedule=euler3"
run 45m r1_levers         python scripts/r1_sample.py --configs "$LEVERS"
finish phase3
