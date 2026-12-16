#!/usr/bin/env python
"""End-to-end latency of a pi0.5 DROID policy server, as a robot client sees it.

  python bench/client.py --ws ws://HOST:8000                    # openpi websocket protocol (ours or openpi's)
  python bench/client.py --http http://HOST:8000 --model NAME   # `vllm serve` POST /pooling (JSON, base64 arrays)

Observations are resized to 224x224 on the client, as openpi's DROID client does. Requests are sequential
(one robot, batch 1). Reports round-trip p50/p90/p99, server-reported time, and the action rate
(15 actions per chunk; there is no autoregressive decode in pi0.5, so "decode tok/s" is an action rate).
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm import msgpack_numpy  # noqa: E402
from pi05_vllm.samples import client_side, droid_observation  # noqa: E402

HORIZON = 15


def stats(v):
    v = sorted(v)
    q = lambda f: round(v[min(len(v) - 1, int(f * (len(v) - 1)))], 3)  # noqa: E731
    return {"p50": round(statistics.median(v), 3), "p90": q(0.9), "p99": q(0.99), "min": round(v[0], 3), "n": len(v)}


def b64(arr: np.ndarray) -> dict:
    arr = np.ascontiguousarray(arr)
    return {"b64": base64.b64encode(arr.tobytes()).decode(), "shape": list(arr.shape), "dtype": arr.dtype.str}


def run_ws(url: str, observations, iters: int, warmup: int):
    from websockets.sync.client import connect

    rtt, server = [], []
    with connect(url, compression=None, max_size=None, open_timeout=600) as ws:
        metadata = msgpack_numpy.unpackb(ws.recv())
        packer = msgpack_numpy.Packer()
        for i in range(warmup + iters):
            obs = observations[i % len(observations)]
            t = time.perf_counter()
            ws.send(packer.pack(obs))
            reply = ws.recv()
            dt = (time.perf_counter() - t) * 1e3
            if isinstance(reply, str):
                raise RuntimeError(f"server error:\n{reply}")
            out = msgpack_numpy.unpackb(reply)
            assert np.asarray(out["actions"]).shape == (HORIZON, 8), np.asarray(out["actions"]).shape
            if i >= warmup:
                rtt.append(dt)
                if "server_timing" in out:
                    server.append(out["server_timing"]["infer_ms"])
    return metadata, rtt, server


def run_http(base: str, model: str, observations, iters: int, warmup: int):
    import urllib.request

    rtt = []
    for i in range(warmup + iters):
        obs = observations[i % len(observations)]
        data = {k: (b64(v) if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
        body = json.dumps({"model": model, "data": data}).encode()
        req = urllib.request.Request(f"{base}/pooling", data=body, headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read())
        dt = (time.perf_counter() - t) * 1e3
        assert np.asarray(out["data"]["actions"]).shape == (HORIZON, 8), out
        if i >= warmup:
            rtt.append(dt)
    return {}, rtt, []


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ws", help="ws://host:port (openpi protocol)")
    g.add_argument("--http", help="http://host:port (vllm serve, POST /pooling)")
    p.add_argument("--model", default=None, help="served model name for --http")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    observations = [client_side(droid_observation(i)) for i in range(8)]
    for i, o in enumerate(observations):
        o["observation/joint_position"] = np.asarray(o["observation/joint_position"], dtype=np.float64)
        o["observation/gripper_position"] = np.asarray(o["observation/gripper_position"], dtype=np.float64)
    if args.ws:
        metadata, rtt, server = run_ws(args.ws, observations, args.iters, args.warmup)
    else:
        metadata, rtt, server = run_http(args.http, args.model, observations, args.iters, args.warmup)
    r = stats(rtt)
    report = {
        "label": args.label,
        "endpoint": args.ws or args.http,
        "server_metadata": metadata,
        "round_trip_ms": r,
        "server_infer_ms": stats(server) if server else None,
        "chunks_per_s_p50": round(1e3 / r["p50"], 2),
        "actions_per_s_p50": round(HORIZON * 1e3 / r["p50"], 1),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
