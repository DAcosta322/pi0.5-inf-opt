#!/usr/bin/env python
"""Co-located GPU contention benchmark for real-time 15 Hz robot serving.

Simulates real robot deployments where π0.5 shares the GPU with other perception workloads (SLAM, depth, object
detection) consuming 0%, 20%, and 40% of the GPU on a background CUDA stream while π0.5 answers every frame at 15 Hz.

  python bench/contention_bench.py --model checkpoints/a14_s2 --lossy "weights=q4a8_a14_s2,depth=skip:2,head=j1_h_w4a8,head_dtype=bf16" \
      --loads 0.0,0.2,0.4 --iters 300 --out results/contention.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm.edge import EdgePolicy  # noqa: E402
from pi05_vllm.manifest import load_manifest, resolve_preset  # noqa: E402
from pi05_vllm.samples import sample_observation  # noqa: E402


class PerceptionLoad:
    """Background GPU workload (GEMM + Conv-like compute/bandwidth bursts) targeting `duty` fraction of GPU time."""

    def __init__(self, duty: float, device: torch.device):
        self.duty = float(duty)
        self.device_idx = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", self.device_idx)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.bursts = 0
        self.burst_ms = 0.0
        self.total_gpu_ms = 0.0
        self.error: BaseException | None = None

    def start(self) -> None:
        if self.duty <= 0.0:
            return
        dev = self.device
        dev_idx = self.device_idx
        stream = torch.cuda.Stream(device=dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True, blocking=True)
        a = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev)
        b = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev)
        c = torch.empty(2048, 2048, dtype=torch.bfloat16, device=dev)
        # Calibrate one burst duration
        with torch.cuda.stream(stream):
            for _ in range(5):
                torch.mm(a, b, out=c)
        stream.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            for _ in range(10):
                torch.mm(a, b, out=c)
        stream.synchronize()
        unit_s = (time.perf_counter() - t0) / 10.0
        reps = max(1, int(round(0.002 / max(unit_s, 1e-6))))  # ~2 ms bursts mimicking perception layers
        self.burst_ms = reps * unit_s * 1e3
        sleep_s = (reps * unit_s) * (1.0 - self.duty) / self.duty

        def loop():
            try:
                torch.cuda.set_device(dev_idx)
                while not self._stop.is_set():
                    with torch.cuda.stream(stream):
                        ev0.record(stream)
                        for _ in range(reps):
                            torch.mm(a, b, out=c)
                        ev1.record(stream)
                    ev1.synchronize()
                    self.bursts += 1
                    self.total_gpu_ms += float(ev0.elapsed_time(ev1))
                    if sleep_s > 0:
                        self._stop.wait(sleep_s)
            except BaseException as exc:
                self.error = exc

        self._thread = threading.Thread(target=loop, name="pi05-perception-sim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self.error is not None:
            raise RuntimeError(f"PerceptionLoad thread failed: {self.error}") from self.error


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
    p.add_argument("--model", default=str(ROOT / "checkpoints/a14_s2"))
    p.add_argument("--lossy", default="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h")
    p.add_argument("--loads", default="0.0,0.2,0.4", help="comma-separated competing GPU duty cycles")
    p.add_argument("--hz", type=float, default=15.0)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--wait-mode", choices=("event", "spin"), default="event")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.preset is not None:
        entry = resolve_preset(args.preset)
        args.model = entry["model"]
        args.lossy = entry.get("lossy")

    policy = EdgePolicy(args.model, lossy=args.lossy, wait_mode=args.wait_mode)
    fmt = policy.codec.observation_format
    obs_list = [sample_observation(fmt, i % 8) for i in range(8)]
    for i, o in enumerate(obs_list):
        policy.infer({**o, "seed": i})

    period = 1.0 / args.hz
    period_ms = period * 1e3
    props = torch.cuda.get_device_properties(0)
    out = {
        "device": {"name": props.name, "cc": [props.major, props.minor], "sms": props.multi_processor_count},
        "metadata": policy.metadata,
        "hz": args.hz,
        "period_ms": round(period_ms, 2),
        "runs": {},
    }
    for duty in [float(x) for x in args.loads.split(",") if x]:
        load = PerceptionLoad(duty, policy.engine.device)
        load.start()
        time.sleep(0.2)
        lat_ms, missed = [], 0
        t_win0 = time.perf_counter()
        try:
            t_next = time.perf_counter()
            for i in range(args.iters):
                t_next += period
                now = time.perf_counter()
                if now < t_next:
                    time.sleep(t_next - now)
                t0 = time.perf_counter()
                policy.infer({**obs_list[i % len(obs_list)], "seed": 2000 + i})
                dt_ms = (time.perf_counter() - t0) * 1e3
                lat_ms.append(dt_ms)
                if dt_ms > period_ms:
                    missed += 1
        finally:
            load.stop()
        win_ms = (time.perf_counter() - t_win0) * 1e3
        if duty > 0.0 and load.bursts == 0:
            raise RuntimeError(f"competing load duty={duty} executed 0 bursts!")
        out["runs"][f"duty_{duty:.2f}"] = {
            "competing_duty": duty,
            "competing_bursts": load.bursts,
            "competing_burst_ms": round(load.burst_ms, 3),
            "competing_gpu_ms": round(load.total_gpu_ms, 1),
            "competing_duty_actual_pct": round(100.0 * load.total_gpu_ms / max(win_ms, 1e-6), 1),
            "latency_ms": pct(lat_ms),
            "missed_deadlines": missed,
            "deadline_pass_rate": round(1.0 - missed / max(len(lat_ms), 1), 4),
        }
        print(f"duty={duty:.2f} (bursts={load.bursts}, actual={out['runs'][f'duty_{duty:.2f}']['competing_duty_actual_pct']}%): "
              f"p50={out['runs'][f'duty_{duty:.2f}']['latency_ms']['p50']} ms "
              f"p99={out['runs'][f'duty_{duty:.2f}']['latency_ms']['p99']} ms "
              f"max={out['runs'][f'duty_{duty:.2f}']['latency_ms']['max']} ms missed={missed}/{len(lat_ms)}", flush=True)

    if args.out:
        op = pathlib.Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
