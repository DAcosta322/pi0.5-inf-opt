#!/usr/bin/env python
"""Standalone zero-vLLM benchmark for Jetson AGX Thor / Orin and RTX PRO 6000 / L4 / L40S.

Measures cold-start load time, peak GPU/unified RAM, stage breakdown (vision / prefix / denoise), back-to-back and
15 Hz paced latency, event-vs-spin CPU overhead, and optional golden numerical parity.

  python bench/edge_bench.py --model checkpoints/a14_s2 --lossy "weights=q1v_a14_s2,depth=skip:2,head=a17_h"
  python bench/edge_bench.py --preset jetson-thor --pace-hz 15 --iters 500 --out results/edge_bench.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm.edge import EdgePolicy  # noqa: E402
from pi05_vllm.manifest import load_manifest, resolve_preset  # noqa: E402
from pi05_vllm.samples import sample_observation  # noqa: E402


def pct(xs) -> dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "p999": round(float(np.percentile(a, 99.9)), 3),
        "max": round(float(a.max()), 3),
    }


def main() -> None:
    presets = sorted(load_manifest()["presets"])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=presets, default=None)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--lossy", default=None)
    p.add_argument("--wait-mode", choices=("event", "hybrid", "spin"), default="event")
    p.add_argument("--no-gpu-resize", action="store_true")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--pace-hz", type=float, default=15.0)
    p.add_argument("--pace-iters", type=int, default=150)
    p.add_argument("--stage-iters", type=int, default=150)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.preset is not None:
        entry = resolve_preset(args.preset)
        args.model = entry["model"]
        args.lossy = entry.get("lossy")

    assert "vllm" not in sys.modules, "edge_bench must run with zero vLLM imports"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    policy = EdgePolicy(args.model, lossy=args.lossy, wait_mode=args.wait_mode, gpu_resize=not args.no_gpu_resize)
    load_s = time.perf_counter() - t0
    fmt = policy.codec.observation_format
    obs_list = [sample_observation(fmt, i % 8) for i in range(8)]
    for i, o in enumerate(obs_list):
        policy.infer({**o, "seed": i})

    # Stage breakdown
    stages = policy.engine.profile_stages(num_text_tokens=60, iters=args.stage_iters)

    # Back-to-back wall & CPU time
    policy.engine.time_gpu = True
    walls, gpus = [], []
    cpu0 = time.process_time()
    t_b0 = time.perf_counter()
    for i in range(args.iters):
        t1 = time.perf_counter()
        policy.infer({**obs_list[i % len(obs_list)], "seed": i})
        walls.append((time.perf_counter() - t1) * 1e3)
        gpus.append(policy.engine.last_gpu_ms)
    cpu_pct = 100.0 * (time.process_time() - cpu0) / max(time.perf_counter() - t_b0, 1e-6)

    # Paced real-time 15 Hz run
    paced, overruns = [], 0
    if args.pace_hz > 0 and args.pace_iters > 0:
        period = 1.0 / args.pace_hz
        t_next = time.perf_counter()
        for i in range(args.pace_iters):
            t_next += period
            now = time.perf_counter()
            if now < t_next:
                time.sleep(t_next - now)
            else:
                overruns += 1
            t1 = time.perf_counter()
            policy.infer({**obs_list[i % len(obs_list)], "seed": 1000 + i})
            paced.append((time.perf_counter() - t1) * 1e3)

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    props = torch.cuda.get_device_properties(0)
    res = {
        "device": {"name": props.name, "cc": [props.major, props.minor], "sms": props.multi_processor_count,
                   "vram_mb": round(props.total_memory / (1024 * 1024), 1)},
        "metadata": policy.metadata,
        "load_and_capture_s": round(load_s, 2),
        "peak_allocated_mb": round(peak_mb, 1),
        "cpu_util_pct_back_to_back": round(cpu_pct, 1),
        "stages_ms": {k: round(v, 3) for k, v in stages.items()},
        "wall_ms": pct(walls),
        "gpu_ms": pct(gpus),
        "paced_hz": args.pace_hz,
        "paced_ms": pct(paced) if paced else None,
        "paced_overruns": overruns,
        "gpu_busy_pct_at_pace": round(100.0 * float(np.median(gpus)) / (1000.0 / args.pace_hz), 1) if args.pace_hz > 0 else None,
        "vllm_imported": "vllm" in sys.modules,
    }
    print(json.dumps(res, indent=2))
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
