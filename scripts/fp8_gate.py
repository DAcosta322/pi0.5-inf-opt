#!/usr/bin/env python
"""FP8 validation gate (thresholds fixed in advance, see the plan), on real DROID frames with identical noise.

  scripts/gpu_run.sh python scripts/fp8_gate.py run --tier bf16 --out golden/gate_bf16.npz
  scripts/gpu_run.sh python scripts/fp8_gate.py run --tier fp8 --out golden/gate_fp8.npz
  python scripts/fp8_gate.py compare golden/gate_bf16.npz golden/gate_fp8.npz

Other candidates: --tier <label> --quantization <vLLM online shorthand> [--quantization-config JSON], e.g.
  --tier fp8_nodown --quantization fp8_per_channel --quantization-config '{"ignore": ["*.down_proj"]}'

Pass iff, over all frames x seeds (robot-space actions [15, 8], what the robot executes):
  1. mean rel-L2(FP8, bf16 | same noise) <= 0.25 x mean bf16 seed-to-seed rel-L2 spread (same frame);
  2. min cosine(FP8, bf16) >= 0.99;
  3. gripper command agreement (action[:, 7] > 0.5, as openpi's DROID client binarizes) >= 99%.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TIERS = {"bf16": None, "fp8": "fp8_per_channel"}


def run(args) -> None:
    from pi05_vllm.engine import make_llm
    from pi05_vllm.samples import client_side, droid_frames, gate_noise

    frames = droid_frames(args.frames_file)[: args.frames]
    kw = {}
    quant = args.quantization or TIERS.get(args.tier)
    if quant:
        kw["quantization"] = quant
    if args.quantization_config:
        kw["quantization_config"] = json.loads(args.quantization_config)
    llm = make_llm(str(ROOT / "checkpoints/pi05_droid_vllm"), **kw)
    robot = np.zeros((len(frames), args.seeds, 15, 8))
    lat = []
    for i, obs in enumerate(frames):
        obs = client_side(obs)
        for s in range(args.seeds):
            t0 = time.perf_counter()
            out = llm.encode({"data": {**obs, "noise": gate_noise(i, s)}}, pooling_task="plugin", use_tqdm=False)
            lat.append((time.perf_counter() - t0) * 1e3)
            robot[i, s] = np.asarray(out[0].outputs["actions"])
    lat = np.asarray(lat[10:])  # first calls include warmup
    np.savez(args.out, robot=robot, tier=args.tier, prompts=np.asarray([f["prompt"] for f in frames]),
             latency_ms=lat, config=json.dumps(kw))
    print(f"{args.tier}: {robot.shape} -> {args.out}; encode p50 {np.median(lat):.2f} ms ({json.dumps(kw)})")


def rel_l2(a, b) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def cosine(a, b) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def compare(args) -> None:
    ref, cand = np.load(args.ref)["robot"], np.load(args.cand)["robot"]
    nf, ns = ref.shape[:2]
    err = [rel_l2(cand[i, s], ref[i, s]) for i in range(nf) for s in range(ns)]
    spread = [
        float(np.mean([rel_l2(ref[i, a], ref[i, b]) for a, b in itertools.permutations(range(ns), 2)]))
        for i in range(nf)
    ]
    cos = [cosine(cand[i, s], ref[i, s]) for i in range(nf) for s in range(ns)]
    grip = float(np.mean((cand[..., 7] > 0.5) == (ref[..., 7] > 0.5)))
    ratio = float(np.mean(err) / np.mean(spread))
    checks = {
        "error_vs_spread": {"value": round(ratio, 4), "threshold": "<= 0.25", "pass": ratio <= 0.25},
        "min_cosine": {"value": round(min(cos), 5), "threshold": ">= 0.99", "pass": min(cos) >= 0.99},
        "gripper_agreement": {"value": round(grip, 4), "threshold": ">= 0.99", "pass": grip >= 0.99},
    }
    lat = {k: round(float(np.median(np.load(f)["latency_ms"])), 2) for k, f in (("ref", args.ref), ("cand", args.cand))
           if "latency_ms" in np.load(f)}
    report = {
        "frames": nf,
        "encode_p50_ms": lat,
        "seeds": ns,
        "mean_rel_l2_cand_vs_ref": round(float(np.mean(err)), 5),
        "max_rel_l2_cand_vs_ref": round(float(np.max(err)), 5),
        "mean_seed_spread_ref": round(float(np.mean(spread)), 5),
        "checks": checks,
        "PASS": all(c["pass"] for c in checks.values()),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tier", required=True, help=f"label; {list(TIERS)} imply their quantization")
    r.add_argument("--quantization", default=None, help="vLLM online shorthand, e.g. fp8_per_channel, fp8_per_block")
    r.add_argument("--quantization-config", default=None, help="JSON QuantizationConfigArgs, e.g. ignore patterns")
    r.add_argument("--frames-file", default=None, help="default data/droid_frames.npz")
    r.add_argument("--frames", type=int, default=1000)
    r.add_argument("--seeds", type=int, default=4)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--out", default=None)
    args = p.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
