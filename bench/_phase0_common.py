"""Shared helpers for the Phase 0 measurements (bench/calib_gemm.py, kernel_fixed_cost.py, stream_l2.py,
corun.py, capture_smoke.py): CUDA-graph timing with L2-busting operand rotation, incremental JSON results,
and a guard that records a failing measurement instead of aborting the job."""

from __future__ import annotations

import json
import os
import pathlib
import time
import traceback
from typing import Callable, Sequence

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
L2_BYTES = 128 * 2**20  # RTX PRO 6000 Blackwell; bench/stream_l2.py measures the knee


def env_info() -> dict:
    p = torch.cuda.get_device_properties(0)
    return {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sms": p.multi_processor_count,
        "mem_gb": round(p.total_memory / 2**30, 1),
        "l2_bytes": getattr(p, "L2_cache_size", None),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "mps_pct": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


class Results:
    """Nested dict persisted to JSON after every update, so a crash or timeout keeps what was measured."""

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self.data: dict = {"env": env_info()}
        self.flush()

    def put(self, keys: Sequence[str], value) -> None:
        d = self.data
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        self.flush()

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.path)


def guarded(res: Results, keys: Sequence[str], fn: Callable[[], object]):
    """Run fn; store its value, or the error (type, message, last frames) if it raises."""
    try:
        val = fn()
        res.put(keys, val)
        return val
    except Exception as e:  # noqa: BLE001 - every failure is a result here
        tb = traceback.format_exc(limit=6)
        res.put(keys, {"error": f"{type(e).__name__}: {str(e)[:400]}", "trace": tb[-1500:]})
        print(f"[{'/'.join(keys)}] FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
        return None


def n_copies(bytes_per_copy: int, factor: float = 3.0, minimum: int = 2, maximum: int = 400) -> int:
    """Distinct operand copies so one pass streams >= factor x L2 (no weight stays L2-resident)."""
    return int(min(maximum, max(minimum, factor * L2_BYTES // max(bytes_per_copy, 1) + 1)))


def graph_time_us(fn: Callable[[int], object], n: int, iters: int = 20, warmup: int = 2) -> float:
    """Mean us per call of fn(i) for i in range(n), from a CUDA graph holding one pass over all n calls."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            for i in range(n):
                fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(end) * 1e3 / (iters * n)
    del g
    return us


def eager_time_us(fn: Callable[[], object], iters: int = 50, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    out, ref = out.float(), ref.float()
    return float((out - ref).norm() / ref.norm().clamp_min(1e-12))
