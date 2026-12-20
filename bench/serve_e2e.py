#!/usr/bin/env python
"""End-to-end checks of scripts/serve_openpi_ws.py (2026-12-19, fix 9 of the plan of that day): what a client gets over the websocket is
what the lane computes in this process, and the latency a client in the same container sees.

  python bench/serve_e2e.py a17 --out results/check/serve_a17.json
      the server with --preset a17 in a subprocess; openpi's own client (openpi_client.WebsocketClientPolicy) sends --frames stream frames
      as plain openpi requests, each with its "noise"; then, the server gone, the same lane in this process (the server's FastPolicy and
      kernel flags) on the same requests. The [15, 8] actions must agree within --tol (bitwise equality is reported).
  python bench/serve_e2e.py derivative --out results/check/serve_derivative.json
      the server with --engine derivative; pi05_vllm/stream_client.StreamClient sends --frames consecutive frames of one episode with
      capture stamps at 15 Hz, paced slower in wall time (--pace-s) so that every prepare ends before the next frame arrives; a call
      every --every frames, a prepare on the frame before, every frame with its own noise. Then, in this process, DerivativeEngine with
      the same prepares and call_or_full() calls, written out as the R1 samples ran them (pair_item's states and prompts): every
      answer's reason must match, A17's actions agree within --tol, and the derivative's within --tol-derivative (their last bits
      follow each process's history; both are saved next to --out, .npz). Its 15 Hz pass must answer --min-share from the derivative.
Both then time --latency-frames more requests at the real 15 Hz pace (client round trip and the server's own timing; derivative: a call
every --latency-every frames, the stream's next frames, its episode boundaries giving "prompt" fallbacks), and check that
the metadata frame's kernel flags are the ones this process loads (bench/kernel_flags.sh, through the server's own kernel_flags()).
Exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
PERIOD = 1.0 / 15.0


def server_module():
    spec = importlib.util.spec_from_file_location("serve_openpi_ws", ROOT / "scripts/serve_openpi_ws.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def start_server(extra: list[str], port: int, log: pathlib.Path, timeout_s: float) -> subprocess.Popen:
    cmd = [sys.executable, str(ROOT / "scripts/serve_openpi_ws.py"), "--host", "127.0.0.1", "--port", str(port), *extra]
    print("server:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} (log {log}):\n" + log.read_text()[-3000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2) as r:
                if r.status == 200:
                    print(f"server up after {time.time() - t0:.0f} s", flush=True)
                    return proc
        except Exception:  # noqa: BLE001 - not listening yet
            time.sleep(2)
    proc.kill()
    raise TimeoutError(f"server not up after {timeout_s} s (log {log})")


def stop_server(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(30)


def segment(s: dict, frames: int) -> list[int]:
    """The first `frames` consecutive frames of one episode (the first episode long enough)."""
    for e in dict.fromkeys(s["episode"].tolist()):
        idx = np.flatnonzero(s["episode"] == e)
        if len(idx) >= frames:
            return idx[:frames].tolist()
    raise ValueError(f"no episode has {frames} frames")


def openpi_obs(s: dict, i: int) -> dict:
    return {"observation/exterior_image_1_left": s["images"][i, 0], "observation/wrist_image_left": s["images"][i, 1],
            "observation/joint_position": s["state"][i, :7].copy(), "observation/gripper_position": s["state"][i, 7:8].copy(),
            "prompt": s["prompt"][i]}


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return {"max_abs_diff": float(np.abs(a - b).max()), "bitwise_equal": bool(np.array_equal(a, b))}


def pct(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"n": int(len(x)), **{f"p{q:g}": round(float(np.percentile(x, q)), 3) for q in (50, 90, 99)}, "max": round(float(x.max()), 3)} \
        if len(x) else {"n": 0}


def flags_match(meta_flags: dict, flags: dict) -> bool:
    return {k: str(v) for k, v in meta_flags.items()} == {k: str(v) for k, v in flags.items()}


def run_edge(args, s: dict, res: dict) -> bool:
    """Test the standalone zero-vLLM edge server (--preset a17 or --preset a17-w4a8) against in-process EdgePolicy."""
    from pi05_vllm.edge import EdgePolicy
    from pi05_vllm.manifest import resolve_preset
    from pi05_vllm.stream_client import EdgeClient

    if args.model:
        model_dir, lossy_spec = args.model, args.lossy
        srv_args = ["--engine", "edge", "--model", model_dir] + (["--lossy", lossy_spec] if lossy_spec else [])
        tag = "custom"
    else:
        preset = args.preset or "a17"
        entry = resolve_preset(preset)
        model_dir, lossy_spec = entry["model"], entry.get("lossy")
        srv_args = ["--preset", preset]
        tag = preset
    idx = segment(s, args.frames)
    rng = np.random.default_rng(args.seed)
    reqs = [{**openpi_obs(s, i), "noise": rng.standard_normal((15, 32), dtype=np.float32)} for i in idx]
    proc = start_server(srv_args, args.port, args.log_dir / f"serve_e2e_{tag}.log", args.timeout_s)
    try:
        client = EdgeClient("127.0.0.1", args.port, timeout_s=5.0)
        meta = client.metadata
        served = [np.asarray(client.infer(r)["actions"], np.float64) for r in reqs]
        rtt, server_ms = [], []
        t_next = time.perf_counter()
        for k in range(args.latency_frames):
            t_next += PERIOD
            time.sleep(max(0.0, t_next - time.perf_counter()))
            t0 = time.perf_counter()
            out = client.infer({**reqs[k % len(reqs)]})
            rtt.append((time.perf_counter() - t0) * 1e3)
            server_ms.append(float(out.get("server_timing", {}).get("infer_ms", np.nan)))
        client.close()
    finally:
        stop_server(proc)
    policy = EdgePolicy(model_dir, lossy=lossy_spec)
    local = [np.asarray(policy.infer(dict(r))["actions"], np.float64) for r in reqs]
    cmp = [compare(a, b) for a, b in zip(served, local)]
    worst = max(c["max_abs_diff"] for c in cmp)
    res["edge"] = {"preset": tag, "model": model_dir, "lossy": lossy_spec, "frames": len(reqs),
                   "shape": list(served[0].shape), "max_abs_diff": worst,
                   "bitwise_equal": all(c["bitwise_equal"] for c in cmp), "metadata": meta,
                   "latency_at_15hz": {"client_rtt_ms": pct(rtt), "server_infer_ms": pct(server_ms)}}
    ok = worst <= args.tol and served[0].shape == (15, 8) and meta.get("engine") == "edge"
    print(json.dumps({k: v for k, v in res["edge"].items() if k != "metadata"}, indent=1), flush=True)
    return ok


def run_a17(args, s: dict, srv, flags: dict, res: dict) -> bool:
    sys.path.insert(0, str(ROOT / "third_party/openpi/packages/openpi-client/src"))
    from openpi_client import websocket_client_policy

    idx = segment(s, args.frames)
    rng = np.random.default_rng(args.seed)
    reqs = [{**openpi_obs(s, i), "noise": rng.standard_normal((15, 32), dtype=np.float32)} for i in idx]
    proc = start_server(["--preset", "a17-fast"], args.port, args.log_dir / "serve_e2e_a17.log", args.timeout_s)
    try:
        client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=args.port)
        meta = client.get_server_metadata()
        served = [np.asarray(client.infer(r)["actions"], np.float64) for r in reqs]
        rtt, server_ms = [], []
        t_next = time.perf_counter()
        for k in range(args.latency_frames):
            t_next += PERIOD
            time.sleep(max(0.0, t_next - time.perf_counter()))
            t0 = time.perf_counter()
            out = client.infer({**reqs[k % len(reqs)]})
            rtt.append((time.perf_counter() - t0) * 1e3)
            server_ms.append(float(out.get("server_timing", {}).get("infer_ms", np.nan)))
    finally:
        stop_server(proc)
    from pi05_vllm.engine import make_llm

    model = str(ROOT / "checkpoints/a14_s2")
    policy = srv.FastPolicy(make_llm(model), model, lossy=srv.A17_LEVERS, flags=flags)
    local = [np.asarray(policy.infer(dict(r))["actions"], np.float64) for r in reqs]
    cmp = [compare(a, b) for a, b in zip(served, local)]
    worst = max(c["max_abs_diff"] for c in cmp)
    res["a17"] = {"frames": len(reqs), "shape": list(served[0].shape), "max_abs_diff": worst,
                  "bitwise_equal": all(c["bitwise_equal"] for c in cmp), "metadata": meta,
                  "kernel_flags_match": flags_match(meta.get("kernel_flags", {}), flags),
                  "latency_at_15hz": {"client_rtt_ms": pct(rtt), "server_infer_ms": pct(server_ms)}}
    ok = worst <= args.tol and res["a17"]["kernel_flags_match"] and served[0].shape == (15, 8) and meta.get("lossy") == policy.fast.lossy.label()
    print(json.dumps({k: v for k, v in res["a17"].items() if k != "metadata"}, indent=1), flush=True)
    return ok


def run_derivative(args, s: dict, srv, flags: dict, res: dict) -> bool:
    from pi05_vllm.stream_client import StreamClient

    idx = segment(s, args.frames)
    rng = np.random.default_rng(args.seed)
    noise = rng.standard_normal((len(idx), 15, 32), dtype=np.float32)
    every = args.every
    sched = [(k % every == 0, k % every == every - 1) if every > 1 else (True, True) for k in range(len(idx))]
    proc = start_server(["--engine", "derivative", "--small", args.small, "--rules", "new"], args.port,
                        args.log_dir / "serve_e2e_derivative.log", args.timeout_s)
    served = {}
    try:
        client = StreamClient("127.0.0.1", args.port)
        meta = client.metadata
        # warm-up: one prepare per instruction of the stream, so that no graph capture (seconds, on an instruction's first prepare)
        # falls in the passes below; the answer after it comes back only once the prepare is done (one worker, in order). The
        # prepare frame goes alone first: a frame already waiting behind it would make the worker skip it ("newer").
        for j, q in enumerate(dict.fromkeys(s["prompt"])):
            i = s["prompt"].index(q) + 1
            base = -10_000 + 10 * j
            client.send(openpi_obs(s, i - 1), answer=False, prepare=False, t_capture=base * PERIOD, seq=base)
            client.send(openpi_obs(s, i), answer=False, prepare=True, t_capture=(base + 1) * PERIOD, seq=base + 1)
            time.sleep(0.5)
            client.send(openpi_obs(s, i), answer=True, prepare=False, t_capture=(base + 2) * PERIOD, seq=base + 2)
        t_next = time.perf_counter()
        for k, i in enumerate(idx):
            t_next += args.pace_s
            time.sleep(max(0.0, t_next - time.perf_counter()))
            answer, prepare = sched[k]
            out = client.send(openpi_obs(s, i), answer=answer, prepare=prepare, t_capture=k * PERIOD, seq=k,
                              noise=noise[k] if answer or prepare else None)
            if out is not None:
                served[k] = (np.asarray(out["actions"], np.float64), out["why"])
        # the real pace: the stream's next frames at 15 Hz (looping over its episodes), a call every --latency-every frames
        rtt, server_ms, whys = [], [], []
        k0, le = len(idx) + 10, args.latency_every  # a gap in the frame numbers: the first call is an "age" fallback
        t_next = time.perf_counter()
        for j in range(args.latency_frames):
            i = (idx[-1] + 1 + j) % s["n"]
            t_next += PERIOD
            time.sleep(max(0.0, t_next - time.perf_counter()))
            answer, prepare = (j % le == 0, j % le == le - 1) if le > 1 else (True, True)
            t0 = time.perf_counter()
            out = client.send(openpi_obs(s, i), answer=answer, prepare=prepare, t_capture=(k0 + j) * PERIOD, seq=k0 + j)
            if out is not None:
                rtt.append((time.perf_counter() - t0) * 1e3)
                server_ms.append(out["server_timing"]["total_ms"])
                whys.append(out["why"])
        client.close()
    finally:
        stop_server(proc)

    from pi05_vllm.derivative_serve import DerivativeEngine
    from pi05_vllm.openpi_compat import predict_state

    e = DerivativeEngine(ROOT / args.small, strict_levers=srv.A17_LEVERS)
    lane = e.lane
    for q in dict.fromkeys(s["prompt"][i] for i in idx):
        e.warm_prompt(q)
    local, prep_noise = {}, None
    for k, i in enumerate(idx):
        answer, prepare = sched[k]
        prompt, st = s["prompt"][i], s["state"][i]
        if answer:  # the service answers a frame first, then prepares on it
            prepped = lane.prep_seq is not None and k == lane.prep_seq + 1
            nz = prep_noise if prepped else noise[k]
            actions, why = lane.call_or_full(s["images"][i], e.norm(st), e.strict_ids(prompt, st), nz, e.strict, e.max_change, e.max_size,
                                             seq=k, t_capture=k * PERIOD, key=prompt, period=PERIOD, max_scene=e.max_scene, scene=e.scene)
            local[k] = (e.robot(actions, strict=bool(why)), why)
        if prepare and k >= 1:  # pair_item: the state predicted from this frame and the one before
            pred = predict_state(st, s["state"][idx[k - 1]])
            lane.prepare(s["images"][i], e.ids(prompt, pred), e.norm(st), e.norm(pred), noise[k], seq=k, t_capture=k * PERIOD, key=prompt)
            prep_noise = noise[k]
    keys = sorted(served)
    cmp = [compare(served[k][0], local[k][0]) for k in keys]
    why_s, why_l = [served[k][1] for k in keys], [local[k][1] for k in keys]
    # A17's answers must agree exactly; the derivative's within --tol-derivative: J's last bits follow the process's history (the FP8 prefix
    # backward; REPORT.md, "The lane's reproducibility"), and the two processes here have different ones (the server ran its calibration
    # prepares first). Seen: 0 (job clock), 1.2e-4 (job verify), 1.2e-3 (a re-run); a wrong noise or prep moves an answer by 0.05 or more.
    by = {w: [c["max_abs_diff"] for c, ws in zip(cmp, why_s) if (ws == "") == (w == "derivative")] for w in ("derivative", "a17")}
    np.savez(pathlib.Path(args.out).with_suffix(".npz"), seq=np.asarray(keys), served=np.stack([served[k][0] for k in keys]),
             local=np.stack([local[k][0] for k in keys]), why_served=np.asarray(why_s), why_local=np.asarray(why_l))
    res["derivative"] = {"answers": len(keys), "whys_served": why_s, "whys_local": why_l, "whys_match": why_s == why_l,
                         "max_abs_diff": max(c["max_abs_diff"] for c in cmp), "bitwise_equal": all(c["bitwise_equal"] for c in cmp),
                         "max_abs_diff_a17": max(by["a17"], default=0.0), "max_abs_diff_derivative": max(by["derivative"], default=0.0),
                         "metadata": meta, "kernel_flags_match": flags_match(meta.get("kernel_flags", {}), flags),
                         "latency_at_15hz": {"every": args.latency_every, "client_rtt_ms": pct(rtt), "server_total_ms": pct(server_ms),
                                             "why": {w or "derivative": whys.count(w) for w in sorted(set(whys))}}}
    # the 15 Hz pass must serve the derivative policy as the clock runs did (job clock: 92% of answers): on 2026-12-19 it answered 600 of
    # 600 calls on A17 (the deadline rule's median, pushed up by the seldom prepares of the pass above) and nothing checked it
    share = whys.count("") / max(1, len(whys))
    res["derivative"]["latency_at_15hz"]["derivative_share"] = round(share, 4)
    ok = (res["derivative"]["whys_match"] and res["derivative"]["max_abs_diff_a17"] <= args.tol
          and res["derivative"]["max_abs_diff_derivative"] <= args.tol_derivative and res["derivative"]["kernel_flags_match"]
          and "" in why_s and len(keys) == sum(a for a, _ in sched) and (args.latency_every > 1 or share >= args.min_share))
    print(json.dumps({k: v for k, v in res["derivative"].items() if k != "metadata"}, indent=1), flush=True)
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("edge", "a17", "derivative"))
    p.add_argument("--preset", default="a17", help="edge mode preset (e.g. a17, a17-w4a8, a17-nvfp4)")
    p.add_argument("--model", default=None, help="edge mode: explicit checkpoint override instead of --preset")
    p.add_argument("--lossy", default=None, help="edge mode: explicit LossyConfig spec when --model is set")
    p.add_argument("--stream", default=str(ROOT / "data/droid100_stream.npz"))
    p.add_argument("--small", default="checkpoints/i7")
    p.add_argument("--frames", type=int, default=97, help="derivative: 97 frames = 13 calls at --every 8")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--pace-s", type=float, default=0.2, help="derivative: wall-clock seconds between frames in the equality pass")
    p.add_argument("--latency-frames", type=int, default=600)
    p.add_argument("--tol-derivative", type=float, default=0.01, help="derivative: the derivative's answers, server against in-process "
                   "(robot units; their last bits follow each process's history)")
    p.add_argument("--min-share", type=float, default=0.8, help="derivative: the 15 Hz pass's least share of derivative answers (a call "
                   "every frame; job clock: 0.92)")
    p.add_argument("--latency-every", type=int, default=1, help="derivative: a call every n-th frame in the 15 Hz pass (1: every frame)")
    p.add_argument("--tol", type=float, default=1e-3, help="largest difference allowed (robot units)")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--timeout-s", type=float, default=1800.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.log_dir = ROOT / "results/logs"
    args.log_dir.mkdir(parents=True, exist_ok=True)
    srv = server_module()
    if args.mode == "edge":
        from derivative_clock import load_stream

        s = load_stream(args.stream)
        res = {"args": {k: str(v) for k, v in vars(args).items()}}
        ok = run_edge(args, s, res)
    else:
        flags = srv.kernel_flags()
        os.environ.update(flags)  # this process's lanes run with the flags the server loads
        sys.setswitchinterval(2e-4)
        from derivative_clock import load_stream

        s = load_stream(args.stream)
        res = {"args": {k: str(v) for k, v in vars(args).items()}, "kernel_flags": flags}
        ok = run_a17(args, s, srv, flags, res) if args.mode == "a17" else run_derivative(args, s, srv, flags, res)
    res["pass"] = bool(ok)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
