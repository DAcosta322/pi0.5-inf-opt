#!/usr/bin/env python
"""openpi-compatible WebSocket (& optional zero-copy POSIX SHM) policy server for π0.5.

Speaks openpi's protocol (openpi/serving/websocket_policy_server.py): metadata frame on connect, then one
msgpack-numpy observation -> one action dict per round trip, `server_timing` included, GET /healthz & GET /readyz.
`openpi_client.WebsocketClientPolicy`, `pi05_vllm.stream_client.EdgeClient`, and `ShmClient` all work directly.

Production engines:
  --engine edge (default for --preset a17 / a17-w4a8 / a17-nvfp4 / jetson-thor / jetson-orin):
      Standalone zero-vLLM PyTorch + Triton + CUDA-graph engine (pi05_vllm/edge/). ARM64/JetPack friendly, low VRAM
      (~1.7-3.2 GB), architecture-aware tile profiles (ArchProfile), GIL-releasing event sync, GPU image resize, and
      dedicated GPU worker thread with latest-frame-wins staleness dropping.
  --engine fast:
      Legacy vLLM-loaded fast lane (pi05_vllm/fastpath.py).
  --engine vllm:
      Lossless reference path through vLLM's LLM.encode.
  --engine derivative (DEPRECATED / EXPERIMENTAL, RTX PRO 6000 ONLY):
      Quarantined speculative derivative opt-in (pi05_vllm/derivative_serve.py). Fixed for bounded memory, session
      isolation, FIFO staleness, --max-change propagation, and prompt-switch freeze protection.
  --engine libero-derivative:
      Closed-loop LIBERO exact-derivative test harness (not a fast server).

Security & single-robot defaults:
  - Binds 127.0.0.1 by default (pass --host 0.0.0.0 explicitly for LAN serving).
  - Enforces a single active control WebSocket connection (rejects a second client with WS close code 1013).
  - Caps message payloads at --max-msg-mb (default 8 MB).
  - Hides raw Python stack traces from clients unless --debug-tracebacks is set.
  - Exposes /healthz (process alive) and /readyz (503 until warmup finishes, then 200).
"""

from __future__ import annotations

import argparse
import asyncio
import http
import json
import logging
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm import msgpack_numpy  # noqa: E402
from pi05_vllm.derivative_rules import MAX_SCENE, SCENE_STAT  # noqa: E402
from pi05_vllm.manifest import load_manifest, resolve_preset, verify_preset_files  # noqa: E402

logger = logging.getLogger("pi05.ws")

A17_LEVERS = "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"


def kernel_flags() -> dict[str, str]:
    """Legacy RTX PRO 6000 PI05_* flags from bench/kernel_flags.sh (used only by --engine fast / derivative)."""
    env = dict(os.environ, KF_PYTHON=sys.executable)
    script = 'python() { "$KF_PYTHON" "$@"; }; source bench/kernel_flags.sh >/dev/null 2>&1 && env -0'
    out = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, capture_output=True, check=True).stdout
    flags = {}
    for item in out.split(b"\0"):
        k, _, v = item.decode(errors="replace").partition("=")
        if k.startswith("PI05_"):
            flags[k] = str(ROOT / v) if k.startswith("PI05_TUNED") and v and (ROOT / v).exists() else v
    if "PI05_SPLITK" not in flags:
        raise RuntimeError("bench/kernel_flags.sh did not set PI05_SPLITK: bench/lane_flags.py failed")
    return flags


class VllmPolicy:
    def __init__(self, llm, model: str):
        self.llm = llm
        cfg = llm.llm_engine.model_config.hf_config
        self.metadata = {"server": "pi05_vllm", "engine": "vllm", "model": model,
                         "action_horizon": cfg.action_horizon, "action_dim": cfg.robot_action_dim}

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        out = self.llm.encode({"data": obs}, pooling_task="plugin", use_tqdm=False)
        actions = np.asarray(out[0].outputs["actions"], dtype=np.float64)
        return {"actions": actions, "policy_timing": {"infer_ms": (time.perf_counter() - t) * 1e3}}


class FastPolicy:
    """VllmPolicy's contract through the legacy vLLM-backed fast lane."""

    def __init__(self, llm, model: str, capture_all: bool = True, lossy: str | None = None, flags: dict | None = None):
        from pi05_vllm.codec import Pi05DroidCodec
        from pi05_vllm.fastpath import TEXT_BUCKET_STEP, FastDroidPolicy, Pi05FastPath

        self.fast = Pi05FastPath.from_llm(llm, lossy=lossy)
        self.policy = FastDroidPolicy(self.fast, Pi05DroidCodec(model, llm.llm_engine.model_config.hf_config))
        if capture_all:
            self.fast.capture(list(range(TEXT_BUCKET_STEP, self.fast.max_text + 1, TEXT_BUCKET_STEP)))
        cfg = llm.llm_engine.model_config.hf_config
        self.metadata = {"server": "pi05_vllm", "engine": "fast", "model": model, "action_horizon": cfg.action_horizon,
                         "action_dim": cfg.robot_action_dim, "lossy": self.fast.lossy.label(),
                         "lossy_digest": self.fast.lossy.digest(), "kernel_flags": flags or {}}

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        actions = np.asarray(self.policy.infer(obs), dtype=np.float64)
        return {"actions": actions, "policy_timing": {"infer_ms": (time.perf_counter() - t) * 1e3}}


class StrictService:
    """Dedicated GPU worker thread for strict policies (`EdgePolicy`, `FastPolicy`, `VllmPolicy`).

    Keeps the asyncio event loop responsive for /healthz, /readyz, and single-client rejection, and optionally
    drops superseded queued requests (latest-frame-wins) to prevent head-of-line blocking after transient stalls.
    """

    def __init__(self, policy, *, drop_stale: bool = True):
        self.policy = policy
        self.metadata = policy.metadata
        self.drop_stale = bool(drop_stale)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.stats = {"answered": 0, "dropped_stale": 0, "errors": 0}
        self._thread = threading.Thread(target=self._run, name="pi05-strict-gpu", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            batch = [self.q.get()]
            while True:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            stop = any(item is None for item in batch)
            items = [item for item in batch if item is not None]
            if self.drop_stale and len(items) > 1:
                for _, _, reply in items[:-1]:
                    self.stats["dropped_stale"] += 1
                    reply({"dropped_stale": True, "why": "stale_queue"})
                items = items[-1:]
            for obs, arrived, reply in items:
                try:
                    t0 = time.perf_counter()
                    res = self.policy.infer(obs)
                    t1 = time.perf_counter()
                    self.stats["answered"] += 1
                    res.setdefault("server_timing", {}).update({
                        "wait_ms": (t0 - arrived) * 1e3,
                        "infer_ms": (t1 - t0) * 1e3,
                        "total_ms": (t1 - arrived) * 1e3,
                    })
                    reply(res)
                except Exception as e:  # noqa: BLE001
                    self.stats["errors"] += 1
                    reply({"_exc": e, "_tb": traceback.format_exc()})
            if stop:
                return

    async def handle(self, msg: dict, session_id: int = 0) -> dict:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        arrived = time.perf_counter()
        self.q.put((msg, arrived, lambda r: loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(r))))
        return await fut

    def close(self) -> None:
        self.q.put(None)
        self._thread.join(timeout=5.0)


class DerivativePolicy:
    """DEPRECATED / RTX PRO 6000 experimental opt-in: every GPU call on the service's worker thread."""

    def __init__(self, args, flags: dict):
        from pi05_vllm.derivative_serve import DerivativeEngine, DerivativeService

        logger.warning("EXPERIMENTAL: --engine derivative (i7) is deprecated as a production default; "
                       "RTX PRO 6000 only (54+ ms GPU prepare per frame). Prefer --preset a17-w4a8 or --preset a17.")
        self.engine = DerivativeEngine(
            ROOT / args.small,
            full_model=args.model,
            strict_model=args.strict_model,
            strict_levers=args.strict_levers,
            max_change=args.max_change,  # fixed: now forwarded cleanly!
            max_size=args.max_size,
            max_scene=args.max_scene,
            scene=args.scene,
        )
        # Fixed: keep_log=False in long-running server to eliminate unbounded memory growth.
        self.service = DerivativeService(
            self.engine,
            margin_s=args.margin_ms / 1e3,
            rules=args.rules,
            keep_log=False,
            drop_stale_answers=not args.no_drop_stale,
            inline_prompt_capture=not args.no_inline_capture,
        )
        self.metadata = {
            "server": "pi05_vllm", "engine": "derivative", "deprecated": True,
            "model": args.model, "action_horizon": self.engine.full.horizon,
            "action_dim": 8, "stream_rows": 8, "derivative": self.engine.meta, "rules": args.rules,
            "margin_ms": args.margin_ms, "kernel_flags": flags,
        }

    def calibrate(self, frames) -> list[float]:
        return self.service.calibrate(frames)

    def reset_session(self, session_id: int | None = None) -> None:
        self.service.reset_session(session_id)

    async def handle(self, msg: dict, session_id: int = 0) -> dict | None:
        from pi05_vllm.derivative_serve import Frame, frame_from_message

        loop = asyncio.get_running_loop()
        arrived = time.perf_counter()
        if "stream" in msg:
            fr = frame_from_message(msg, arrived)
            fr.session_id = session_id
            if not fr.answer:
                self.service.submit(fr)
                return None
        else:
            fr = Frame(-1, 0.0, arrived, True, False, "", None, None, plain=msg, session_id=session_id)
        fut = loop.create_future()
        fr.reply = lambda r: loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(r))
        self.service.submit(fr)
        return await fut


class ReadyFlag:
    def __init__(self, ready: bool = True):
        self.ready = ready


async def serve(
    policy,
    host: str,
    port: int,
    *,
    max_msg_bytes: int = 8 * 1024 * 1024,
    debug_tracebacks: bool = False,
    ready_flag: ReadyFlag | None = None,
    single_session: bool = True,
) -> None:
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames

    ready = ready_flag or ReadyFlag(True)
    active_lock = asyncio.Lock()
    active_session = {"busy": False, "id": 0}

    def health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        if request.path == "/readyz":
            if ready.ready:
                return connection.respond(http.HTTPStatus.OK, "READY\n")
            return connection.respond(http.HTTPStatus.SERVICE_UNAVAILABLE, "WARMING\n")
        return None

    async def handler(websocket):
        async with active_lock:
            if single_session and active_session["busy"]:
                logger.warning("rejecting concurrent client %s (single-robot server busy)", websocket.remote_address)
                await websocket.close(code=1013, reason="Server busy: single-robot server already has an active client")
                return
            active_session["busy"] = True
            active_session["id"] += 1
            sid = active_session["id"]

        if hasattr(policy, "reset_session"):
            policy.reset_session(sid)
        logger.info("connection %d from %s", sid, websocket.remote_address)
        packer = msgpack_numpy.Packer()
        try:
            await websocket.send(packer.pack(policy.metadata))
            prev_total = None
            while True:
                try:
                    start = time.monotonic()
                    obs = msgpack_numpy.unpackb(await websocket.recv())
                    t = time.monotonic()
                    if hasattr(policy, "handle"):
                        result = await policy.handle(obs, session_id=sid)
                        if result is None:
                            continue
                        if "_exc" in result:
                            raise RuntimeError(result["_tb"] if debug_tracebacks else str(result["_exc"]))
                        if "error" in result:
                            raise RuntimeError(result["error"])
                        result.setdefault("server_timing", {})["handler_ms"] = (time.monotonic() - t) * 1e3
                    else:
                        result = policy.infer(obs)
                        result["server_timing"] = {"infer_ms": (time.monotonic() - t) * 1e3}
                    if prev_total is not None and isinstance(result.get("server_timing"), dict):
                        result["server_timing"]["prev_total_ms"] = prev_total * 1e3
                    await websocket.send(packer.pack(result))
                    prev_total = time.monotonic() - start
                except websockets.ConnectionClosed:
                    logger.info("connection %d from %s closed", sid, websocket.remote_address)
                    break
                except Exception as e:
                    logger.exception("connection %d error", sid)
                    err_payload = (traceback.format_exc() if debug_tracebacks
                                   else packer.pack({"error": type(e).__name__, "message": str(e)}))
                    try:
                        await websocket.send(err_payload)
                        await websocket.close(
                            code=websockets.frames.CloseCode.INTERNAL_ERROR,
                            reason="Internal server error",
                        )
                    except websockets.ConnectionClosed:
                        pass
                    break
        finally:
            if hasattr(policy, "reset_session"):
                policy.reset_session(None)
            async with active_lock:
                active_session["busy"] = False

    async with ws_server.serve(handler, host, port, compression=None, max_size=max_msg_bytes,
                               process_request=health) as s:
        logger.info("serving on ws://%s:%d (max_msg=%d B, single_session=%s)",
                    host, port, max_msg_bytes, single_session)
        await s.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    presets = sorted(load_manifest()["presets"])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; pass 0.0.0.0 for LAN)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-msg-mb", type=float, default=8.0, help="maximum WebSocket message size in MB")
    p.add_argument("--debug-tracebacks", action="store_true", help="send full Python tracebacks to clients on error")
    p.add_argument("--allow-multi-client", action="store_true", help="disable single-session guard (testing only)")
    p.add_argument("--no-drop-stale", action="store_true", help="disable latest-frame-wins queue dropping")
    p.add_argument("--shm-sock", default=None, help="optional UNIX socket path for zero-copy POSIX SHM edge IPC")
    p.add_argument("--wait-mode", choices=("event", "spin"), default="event",
                   help="edge engine GPU sync: event (0%% CPU, releases GIL) or spin (legacy busy-wait)")
    p.add_argument("--no-gpu-resize", action="store_true", help="edge engine: resize non-224 images via PIL on CPU")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--quantization", default=None, help="vllm engine only: e.g. fp8_per_channel")
    p.add_argument("--lossy", default=None, help="edge/fast engine: LossyConfig spec")
    p.add_argument("--engine", choices=("edge", "vllm", "fast", "derivative", "libero-derivative"), default="edge")
    p.add_argument("--preset", choices=presets, default=None, help="named production preset from results/manifest.json")
    p.add_argument("--verify-manifest", action="store_true", help="verify SHA-256 artifact digests before startup")
    p.add_argument("--no-kernel-flags", action="store_true", help="fast/derivative: skip sourcing bench/kernel_flags.sh")
    p.add_argument("--small", default="checkpoints/i7", help="derivative: small student checkpoint")
    p.add_argument("--strict-model", default=str(ROOT / "checkpoints/a14_s2"), help="derivative: fallback checkpoint")
    p.add_argument("--strict-levers", default=A17_LEVERS, help="derivative: fallback levers (A17)")
    p.add_argument("--max-size", type=float, default=1.85, help="derivative / libero-derivative: size limit")
    p.add_argument("--max-change", type=float, default=0.05, help="derivative / libero-derivative: sharpness limit")
    p.add_argument("--fallback-levers", default=None, help="libero-derivative: fallback levers (default C4L)")
    p.add_argument("--scene", default=SCENE_STAT, help="derivative: scene statistic")
    p.add_argument("--max-scene", type=float, default=MAX_SCENE, help="derivative: scene limit (inf to disable)")
    p.add_argument("--margin-ms", type=float, default=2.0, help="derivative: PrepClock deadline margin (ms)")
    p.add_argument("--rules", choices=("new", "old"), default="new", help="derivative: new vs old rules")
    p.add_argument("--no-inline-capture", action="store_true",
                   help="derivative: skip uncached prompt lengths instead of capturing inline (prevents stalls)")
    p.add_argument("--warm-prompts", default=None, help="derivative: semicolon-separated prompts to pre-warm at startup")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.preset is not None:
        if args.verify_manifest:
            errs = verify_preset_files(args.preset)
            if errs:
                raise SystemExit("manifest verification failed:\n  " + "\n  ".join(errs))
        entry = resolve_preset(args.preset)
        args.model = entry["model"]
        args.engine = entry["engine"]
        args.lossy = entry.get("lossy")
        logger.info("preset %s -> engine=%s model=%s lossy=%s", args.preset, args.engine, args.model, args.lossy)

    max_msg_bytes = int(args.max_msg_mb * 1024 * 1024)
    single_session = not args.allow_multi_client

    if args.engine == "edge":
        from pi05_vllm.edge import EdgePolicy
        from pi05_vllm.samples import sample_observation

        policy = EdgePolicy(args.model, lossy=args.lossy, wait_mode=args.wait_mode, gpu_resize=not args.no_gpu_resize)
        fmt = getattr(policy.codec, "observation_format", "droid")
        for i in range(6):
            policy.infer({**sample_observation(fmt, i % 8), "seed": i})
        logger.info("edge engine ready: %s (%.1f MB weights, profile=%s)",
                    policy.metadata["lossy"], policy.metadata["weight_mb"], policy.metadata["arch_profile"]["name"])
        service = StrictService(policy, drop_stale=not args.no_drop_stale)
        shm_srv = None
        if args.shm_sock:
            from pi05_vllm.ipc_shm import ShmServer

            shm_srv = ShmServer(policy.infer, policy.metadata, args.shm_sock)
            shm_srv.start()
            logger.info("SHM IPC listening on %s", args.shm_sock)
        try:
            asyncio.run(serve(service, args.host, args.port, max_msg_bytes=max_msg_bytes,
                              debug_tracebacks=args.debug_tracebacks, single_session=single_session))
        finally:
            if shm_srv is not None:
                shm_srv.close()
            service.close()
            logger.info("strict service stats: %s", json.dumps(service.stats))
        return

    flags = {}
    if args.engine in ("fast", "derivative", "libero-derivative") and not args.no_kernel_flags:
        flags = kernel_flags()
        os.environ.update(flags)
        logger.info("kernel flags (bench/kernel_flags.sh): %s", " ".join(f"{k}={v}" for k, v in sorted(flags.items())))
    if args.engine in ("fast", "derivative"):
        sys.setswitchinterval(2e-4)

    from pi05_vllm.engine import make_llm
    from pi05_vllm.samples import sample_observation

    if args.engine == "derivative":
        if args.lossy or args.quantization or args.eager:
            raise SystemExit("--engine derivative takes --strict-levers, not --lossy / --quantization / --eager")
        policy = DerivativePolicy(args, flags)
        from pi05_vllm.derivative_serve import frame_from_message

        if args.warm_prompts:
            for pr in [x.strip() for x in args.warm_prompts.split(";") if x.strip()]:
                n = policy.engine.warm_prompt(pr)
                logger.info("pre-warmed prompt %r (%d graph lengths)", pr, n)
        frames = []
        for i in range(2):
            obs = sample_observation("droid", 0)
            frames.append(frame_from_message({**obs, "stream": {"seq": i, "t": i / 15, "answer": False, "prepare": True}}, 0.0))
        times = policy.calibrate(frames)
        logger.info("prepare: %d timed runs, median %.1f ms", len(times),
                    1e3 * float(sorted(times)[len(times) // 2]) if times else -1)
        try:
            asyncio.run(serve(policy, args.host, args.port, max_msg_bytes=max_msg_bytes,
                              debug_tracebacks=args.debug_tracebacks, single_session=single_session))
        finally:
            logger.info("service stats: %s", json.dumps(dict(sorted(policy.service.stats.items()))))
        return

    if args.engine == "libero-derivative":
        from pi05_vllm.derivative_libero import C4L, PREV, LiberoDerivativePolicy

        policy = LiberoDerivativePolicy(args.model, fallback_levers=args.fallback_levers or C4L,
                                        max_change=args.max_change, max_size=args.max_size, flags=flags)
        for i in range(10):
            obs = sample_observation("libero", i % 8)
            other = sample_observation("libero", (i + 1) % 8) if i % 2 else obs
            policy.infer({**obs, **{v: other[k] for k, v in PREV.items()}, "seed": i})
        asyncio.run(serve(policy, args.host, args.port, max_msg_bytes=max_msg_bytes,
                          debug_tracebacks=args.debug_tracebacks, single_session=single_session))
        return

    extra = {"quantization": args.quantization} if args.quantization else {}
    llm = make_llm(args.model, eager=args.eager, **extra)
    if args.lossy and args.engine != "fast":
        raise SystemExit("--lossy needs --engine fast or --engine edge")
    policy = FastPolicy(llm, args.model, lossy=args.lossy, flags=flags) if args.engine == "fast" else VllmPolicy(llm, args.model)
    fmt = getattr(llm.llm_engine.model_config.hf_config, "observation_format", "droid")
    for i in range(10):
        policy.infer({**sample_observation(fmt, i % 8), "seed": i})
    service = StrictService(policy, drop_stale=not args.no_drop_stale)
    try:
        asyncio.run(serve(service, args.host, args.port, max_msg_bytes=max_msg_bytes,
                          debug_tracebacks=args.debug_tracebacks, single_session=single_session))
    finally:
        service.close()


if __name__ == "__main__":
    main()
