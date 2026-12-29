"""openpi-compatible WebSocket (& optional zero-copy POSIX SHM) policy server for π0.5.

Speaks openpi's protocol (openpi/serving/websocket_policy_server.py): metadata frame on connect, then one
msgpack-numpy observation -> one action dict per round trip, `server_timing` included, plus:
  - GET /healthz : liveness probe (200 OK while alive, 500 if startup failed)
  - GET /readyz  : readiness probe (503 WARMING until model load & CUDA-graph warmup complete, then 200 READY)
  - GET /status  : JSON telemetry snapshot (ready, uptime, active session, metadata, latency quantiles)
  - GET /metrics : Prometheus text exposition format metrics

Production engines:
  --engine edge (default for --preset a17 / a17-w4a8 / a17-nvfp4 / jetson-thor / jetson-orin / libero-w4a8):
      Standalone zero-vLLM PyTorch + Triton + CUDA-graph engine (pi05_vllm/edge/). ARM64/JetPack friendly, low VRAM
      (~1.7-3.2 GB), architecture-aware tile profiles (ArchProfile), GIL-releasing event sync, GPU image resize, and
      dedicated GPU worker thread with latest-frame-wins staleness dropping (shared by WebSocket and POSIX SHM IPC).
  --engine fast:
      Legacy vLLM-loaded fast lane (pi05_vllm/fastpath.py).
  --engine vllm:
      Lossless reference path through vLLM's LLM.encode.
  --engine derivative (DEPRECATED / EXPERIMENTAL, RTX PRO 6000 ONLY):
      Quarantined speculative derivative opt-in (pi05_vllm/derivative_serve.py).
  --engine libero-derivative:
      Closed-loop LIBERO exact-derivative test harness (not a fast server).

Security & single-robot defaults:
  - Binds 127.0.0.1 by default (pass --host 0.0.0.0 explicitly for LAN serving; warns if unauthenticated).
  - Optional Bearer token authentication (--auth-token / PI05_AUTH_TOKEN, constant-time hmac.compare_digest).
  - Enforces a single active control WebSocket connection (rejects a second client with WS close code 1013).
  - Caps message payloads at --max-msg-mb (default 8 MB) and hides stack traces unless --debug-tracebacks is set.
  - Serializes WebSocket and POSIX SHM requests onto one dedicated GPU worker thread and handles SIGINT/SIGTERM cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hmac
import http
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

from pi05_vllm import msgpack_numpy
from pi05_vllm.derivative_rules import MAX_SCENE, SCENE_STAT
from pi05_vllm.manifest import load_manifest, project_root, resolve_preset, verify_preset_files
from pi05_vllm.stream_client import StaleFrameError

ROOT = project_root()
logger = logging.getLogger("pi05.ws")

A17_LEVERS = "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# ============================================================================== Logging & Legacy Kernel Flags


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 6),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO", log_format: str = "text") -> None:
    handler = logging.StreamHandler()
    if log_format == "json":
        handler.setFormatter(_JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=[handler], force=True)


def kernel_flags() -> dict[str, str]:
    """Legacy RTX PRO 6000 PI05_* flags from bench/kernel_flags.sh (used only by --engine fast / derivative)."""
    root = project_root()
    env = dict(os.environ, KF_PYTHON=sys.executable)
    script = 'python() { "$KF_PYTHON" "$@"; }; source bench/kernel_flags.sh >/dev/null 2>&1 && env -0'
    out = subprocess.run(["bash", "-c", script], cwd=root, env=env, capture_output=True, check=True).stdout
    flags = {}
    for item in out.split(b"\0"):
        k, _, v = item.decode(errors="replace").partition("=")
        if k.startswith("PI05_"):
            flags[k] = str(root / v) if k.startswith("PI05_TUNED") and v and (root / v).exists() else v
    if "PI05_SPLITK" not in flags:
        raise RuntimeError("bench/kernel_flags.sh did not set PI05_SPLITK: bench/lane_flags.py failed")
    return flags


# ============================================================================== Policy Wrappers


class VllmPolicy:
    def __init__(self, llm, model: str):
        self.llm = llm
        cfg = llm.llm_engine.model_config.hf_config
        self.metadata = {
            "server": "pi05_vllm",
            "engine": "vllm",
            "model": model,
            "action_horizon": cfg.action_horizon,
            "action_dim": cfg.robot_action_dim,
        }

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        out = self.llm.encode({"data": obs}, pooling_task="plugin", use_tqdm=False)
        actions = np.asarray(out[0].outputs["actions"], dtype=np.float64)
        if not np.isfinite(actions).all():
            raise RuntimeError("non-finite robot actions produced")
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
        self.metadata = {
            "server": "pi05_vllm",
            "engine": "fast",
            "model": model,
            "action_horizon": cfg.action_horizon,
            "action_dim": cfg.robot_action_dim,
            "lossy": self.fast.lossy.label(),
            "lossy_digest": self.fast.lossy.digest(),
            "kernel_flags": flags or {},
        }

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        actions = np.asarray(self.policy.infer(obs), dtype=np.float64)
        return {"actions": actions, "policy_timing": {"infer_ms": (time.perf_counter() - t) * 1e3}}


def _summarize_window(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(arr.max()), 3),
    }


# ============================================================================== Single-Worker GPU Execution Queue


class StrictService:
    """Dedicated single-GPU worker thread for strict policies (`EdgePolicy`, `FastPolicy`, `VllmPolicy`).

    Keeps the asyncio event loop responsive for /healthz, /readyz, /status, /metrics, and single-client rejection,
    serializes both WebSocket and POSIX SHM IPC requests onto one GPU thread, tracks rolling latency telemetry, and
    optionally drops superseded queued requests (latest-frame-wins) to prevent head-of-line blocking.
    """

    def __init__(self, policy, *, drop_stale: bool = True, latency_window: int = 256):
        self.policy = policy
        self.metadata = policy.metadata
        self.drop_stale = bool(drop_stale)
        self.started_at = time.time()
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self._stats_lock = threading.Lock()
        self.stats: dict[str, int] = {"answered": 0, "dropped_stale": 0, "errors": 0}
        self._infer_ms: collections.deque[float] = collections.deque(maxlen=latency_window)
        self._wait_ms: collections.deque[float] = collections.deque(maxlen=latency_window)
        self._closed = False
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
                    with self._stats_lock:
                        self.stats["dropped_stale"] += 1
                    reply({"dropped_stale": True, "why": "stale_queue"})
                items = items[-1:]
            for obs, arrived, reply in items:
                try:
                    t0 = time.perf_counter()
                    res = self.policy.infer(obs)
                    t1 = time.perf_counter()
                    wait_ms = (t0 - arrived) * 1e3
                    infer_ms = (t1 - t0) * 1e3
                    with self._stats_lock:
                        self.stats["answered"] += 1
                        self._wait_ms.append(wait_ms)
                        self._infer_ms.append(infer_ms)
                    res.setdefault("server_timing", {}).update({
                        "wait_ms": wait_ms,
                        "infer_ms": infer_ms,
                        "total_ms": (t1 - arrived) * 1e3,
                    })
                    reply(res)
                except Exception as e:  # noqa: BLE001
                    with self._stats_lock:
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

    def infer_sync(self, obs: dict) -> dict:
        """Synchronously submit an observation to the single GPU worker thread (used by POSIX SHM IPC)."""
        done = threading.Event()
        box: dict[str, Any] = {}

        def _reply(res: dict) -> None:
            box["res"] = res
            done.set()

        self.q.put((obs, time.perf_counter(), _reply))
        done.wait()
        res = box["res"]
        if "_exc" in res:
            raise res["_exc"]
        if res.get("dropped_stale"):
            raise StaleFrameError(f"request superseded in queue: {res.get('why', 'stale_queue')}")
        return res

    def snapshot_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            counts = dict(self.stats)
            infer_vals = list(self._infer_ms)
            wait_vals = list(self._wait_ms)
        return {
            **counts,
            "uptime_s": round(time.time() - self.started_at, 3),
            "infer_ms": _summarize_window(infer_vals),
            "wait_ms": _summarize_window(wait_vals),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.q.put(None)
        self._thread.join(timeout=5.0)
        if hasattr(self.policy, "close"):
            try:
                self.policy.close()
            except Exception:  # noqa: BLE001
                logger.exception("error closing underlying policy")


class DerivativePolicy:
    """DEPRECATED / RTX PRO 6000 experimental opt-in: every GPU call on the service's worker thread."""

    def __init__(self, args, flags: dict):
        from pi05_vllm.derivative_serve import DerivativeEngine, DerivativeService

        logger.warning(
            "EXPERIMENTAL: --engine derivative (i7) is deprecated as a production default; "
            "RTX PRO 6000 only (54+ ms GPU prepare per frame). Prefer --preset a17-w4a8 or --preset a17."
        )
        root = project_root()
        self.engine = DerivativeEngine(
            root / args.small,
            full_model=args.model,
            strict_model=args.strict_model,
            strict_levers=args.strict_levers,
            max_change=args.max_change,
            max_size=args.max_size,
            max_scene=args.max_scene,
            scene=args.scene,
        )
        self.service = DerivativeService(
            self.engine,
            margin_s=args.margin_ms / 1e3,
            rules=args.rules,
            keep_log=False,
            drop_stale_answers=not args.no_drop_stale,
            inline_prompt_capture=not args.no_inline_capture,
        )
        self.metadata = {
            "server": "pi05_vllm",
            "engine": "derivative",
            "deprecated": True,
            "model": args.model,
            "action_horizon": self.engine.full.horizon,
            "action_dim": 8,
            "stream_rows": 8,
            "derivative": self.engine.meta,
            "rules": args.rules,
            "margin_ms": args.margin_ms,
            "kernel_flags": flags,
        }

    def calibrate(self, frames) -> list[float]:
        return self.service.calibrate(frames)

    def reset_session(self, session_id: int | None = None) -> None:
        self.service.reset_session(session_id)

    def snapshot_stats(self) -> dict[str, Any]:
        return dict(sorted(self.service.stats.items()))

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

    def close(self) -> None:
        self.service.close()


# ============================================================================== HTTP Probes, Telemetry, & WS Server


class ReadyFlag:
    def __init__(self, ready: bool = True):
        self.ready = bool(ready)
        self.error: str | None = None


def _check_bearer_auth(request, auth_token: str) -> bool:
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return False
    return hmac.compare_digest(token.strip(), auth_token)


def _format_prometheus(ready: ReadyFlag, active_busy: bool, telemetry: dict[str, Any]) -> str:
    lines = [
        "# HELP pi05_server_ready Whether the policy server has finished warmup and is ready to serve.",
        "# TYPE pi05_server_ready gauge",
        f"pi05_server_ready {1 if ready.ready else 0}",
        "# HELP pi05_active_session Whether a robot control client is currently connected.",
        "# TYPE pi05_active_session gauge",
        f"pi05_active_session {1 if active_busy else 0}",
    ]
    for metric, key in (
        ("pi05_requests_answered_total", "answered"),
        ("pi05_requests_dropped_stale_total", "dropped_stale"),
        ("pi05_requests_errors_total", "errors"),
    ):
        if key in telemetry:
            lines.extend([
                f"# TYPE {metric} counter",
                f"{metric} {int(telemetry[key])}",
            ])
    infer = telemetry.get("infer_ms")
    if isinstance(infer, dict) and infer.get("n", 0) > 0:
        lines.append("# TYPE pi05_infer_latency_ms summary")
        for q, k in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99")):
            if k in infer:
                lines.append(f'pi05_infer_latency_ms{{quantile="{q}"}} {infer[k]}')
        lines.append(f"pi05_infer_latency_ms_count {infer['n']}")
    return "\n".join(lines) + "\n"


async def serve(
    policy,
    host: str,
    port: int,
    *,
    max_msg_bytes: int = 8 * 1024 * 1024,
    debug_tracebacks: bool = False,
    ready_flag: ReadyFlag | None = None,
    single_session: bool = True,
    auth_token: str | None = None,
    policy_loader: Callable[[], Any] | None = None,
) -> None:
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames

    if host not in _LOOPBACK_HOSTS and not auth_token:
        logger.warning(
            "SECURITY: binding non-loopback address %s:%d without --auth-token / PI05_AUTH_TOKEN",
            host,
            port,
        )

    state: dict[str, Any] = {"policy": policy, "started_at": time.time()}
    ready = ready_flag if ready_flag is not None else ReadyFlag(policy is not None)
    active_lock = asyncio.Lock()
    active_session = {"busy": False, "id": 0}
    stop_event = asyncio.Event()
    loader_exc: list[BaseException] = []

    def _telemetry() -> dict[str, Any]:
        pol = state["policy"]
        if pol is not None and hasattr(pol, "snapshot_stats"):
            return pol.snapshot_stats()
        if pol is not None and hasattr(pol, "stats"):
            return dict(pol.stats)
        return {}

    def process_request(connection, request):
        path = request.path.split("?", 1)[0]
        if path == "/healthz":
            if ready.error is not None:
                return connection.respond(http.HTTPStatus.INTERNAL_SERVER_ERROR, f"ERROR: {ready.error}\n")
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        if path == "/readyz":
            if ready.ready and state["policy"] is not None:
                return connection.respond(http.HTTPStatus.OK, "READY\n")
            if ready.error is not None:
                return connection.respond(http.HTTPStatus.SERVICE_UNAVAILABLE, "FAILED\n")
            return connection.respond(http.HTTPStatus.SERVICE_UNAVAILABLE, "WARMING\n")
        if auth_token and not _check_bearer_auth(request, auth_token):
            resp = connection.respond(http.HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
            resp.headers["WWW-Authenticate"] = "Bearer"
            return resp
        if path == "/status":
            pol = state["policy"]
            body = json.dumps({
                "ready": bool(ready.ready and pol is not None),
                "error": ready.error,
                "uptime_s": round(time.time() - state["started_at"], 3),
                "active_session": bool(active_session["busy"]),
                "metadata": getattr(pol, "metadata", None) if pol is not None else None,
                "telemetry": _telemetry(),
            })
            resp = connection.respond(http.HTTPStatus.OK, body + "\n")
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "application/json"
            return resp
        if path == "/metrics":
            body = _format_prometheus(ready, bool(active_session["busy"]), _telemetry())
            resp = connection.respond(http.HTTPStatus.OK, body)
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "text/plain; version=0.0.4; charset=utf-8"
            return resp
        return None

    async def handler(websocket):
        pol = state["policy"]
        if not ready.ready or pol is None:
            logger.warning("rejecting early client %s (server warming up)", websocket.remote_address)
            await websocket.close(code=1013, reason="Server warming up")
            return
        async with active_lock:
            if single_session and active_session["busy"]:
                logger.warning("rejecting concurrent client %s (single-robot server busy)", websocket.remote_address)
                await websocket.close(code=1013, reason="Server busy: single-robot server already has an active client")
                return
            active_session["busy"] = True
            active_session["id"] += 1
            sid = active_session["id"]

        if hasattr(pol, "reset_session"):
            pol.reset_session(sid)
        logger.info("connection %d from %s", sid, websocket.remote_address)
        packer = msgpack_numpy.Packer()
        try:
            await websocket.send(packer.pack(pol.metadata))
            prev_total = None
            while True:
                try:
                    start = time.monotonic()
                    obs = msgpack_numpy.unpackb(await websocket.recv())
                    if not isinstance(obs, dict):
                        raise ValueError(f"expected observation dict, got {type(obs).__name__}")
                    t = time.monotonic()
                    if hasattr(pol, "handle"):
                        result = await pol.handle(obs, session_id=sid)
                        if result is None:
                            continue
                        if "_exc" in result:
                            raise RuntimeError(result["_tb"] if debug_tracebacks else str(result["_exc"]))
                        if "error" in result:
                            raise RuntimeError(result["error"])
                        result.setdefault("server_timing", {})["handler_ms"] = (time.monotonic() - t) * 1e3
                    else:
                        result = pol.infer(obs)
                        result["server_timing"] = {"infer_ms": (time.monotonic() - t) * 1e3}
                    if prev_total is not None and isinstance(result.get("server_timing"), dict):
                        result["server_timing"]["prev_total_ms"] = prev_total * 1e3
                    await websocket.send(packer.pack(result))
                    prev_total = time.monotonic() - start
                except websockets.ConnectionClosed:
                    logger.info("connection %d from %s closed", sid, websocket.remote_address)
                    break
                except Exception as e:  # noqa: BLE001
                    logger.exception("connection %d error", sid)
                    err_payload = (
                        traceback.format_exc()
                        if debug_tracebacks
                        else packer.pack({"error": type(e).__name__, "message": str(e)})
                    )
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
            if hasattr(pol, "reset_session"):
                pol.reset_session(None)
            async with active_lock:
                active_session["busy"] = False

    loop = asyncio.get_running_loop()
    installed_sigs: list[int] = []
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
                installed_sigs.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    async def _run_loader() -> None:
        assert policy_loader is not None
        try:
            loaded = await asyncio.to_thread(policy_loader)
            state["policy"] = loaded
            ready.ready = True
            logger.info("policy warmup complete; /readyz is now READY")
        except BaseException as exc:  # noqa: BLE001
            ready.error = f"{type(exc).__name__}: {exc}"
            loader_exc.append(exc)
            logger.exception("policy startup failed")
            stop_event.set()

    loader_task: asyncio.Task | None = None
    try:
        async with ws_server.serve(
            handler,
            host,
            port,
            compression=None,
            max_size=max_msg_bytes,
            process_request=process_request,
        ):
            logger.info(
                "serving on ws://%s:%d (max_msg=%d B, single_session=%s, auth=%s)",
                host,
                port,
                max_msg_bytes,
                single_session,
                bool(auth_token),
            )
            if state["policy"] is None and policy_loader is not None:
                loader_task = asyncio.create_task(_run_loader())
            await stop_event.wait()
    finally:
        if loader_task is not None and not loader_task.done():
            loader_task.cancel()
            try:
                await loader_task
            except BaseException:  # noqa: BLE001
                pass
        for sig in installed_sigs:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
    if loader_exc:
        raise loader_exc[0]


# ============================================================================== CLI & Engine Bootstrap


def build_parser() -> argparse.ArgumentParser:
    root = project_root()
    presets = sorted(load_manifest()["presets"])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(root / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; pass 0.0.0.0 for LAN)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--auth-token",
        default=os.environ.get("PI05_AUTH_TOKEN"),
        help="optional Bearer auth token (or set PI05_AUTH_TOKEN)",
    )
    p.add_argument("--max-msg-mb", type=float, default=8.0, help="maximum WebSocket message size in MB")
    p.add_argument("--debug-tracebacks", action="store_true", help="send full Python tracebacks to clients on error")
    p.add_argument("--allow-multi-client", action="store_true", help="disable single-session guard (testing only)")
    p.add_argument("--no-drop-stale", action="store_true", help="disable latest-frame-wins queue dropping")
    p.add_argument(
        "--shm-socket",
        "--shm-sock",
        dest="shm_sock",
        default=None,
        help="optional UNIX socket path for zero-copy POSIX SHM edge IPC",
    )
    p.add_argument(
        "--wait-mode",
        choices=("event", "spin"),
        default="event",
        help="edge engine GPU sync: event (0%% CPU, releases GIL) or spin (legacy busy-wait)",
    )
    p.add_argument("--no-gpu-resize", action="store_true", help="edge engine: resize non-224 images via PIL on CPU")
    p.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    p.add_argument("--log-format", choices=("text", "json"), default="text")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--quantization", default=None, help="vllm engine only: e.g. fp8_per_channel")
    p.add_argument("--lossy", default=None, help="edge/fast engine: LossyConfig spec")
    p.add_argument("--engine", choices=("edge", "vllm", "fast", "derivative", "libero-derivative"), default="edge")
    p.add_argument("--preset", choices=presets, default=None, help="named production preset from results/manifest.json")
    p.add_argument("--verify-manifest", action="store_true", help="verify SHA-256 artifact digests before startup")
    p.add_argument("--no-kernel-flags", action="store_true", help="fast/derivative: skip sourcing bench/kernel_flags.sh")
    p.add_argument("--small", default="checkpoints/i7", help="derivative: small student checkpoint")
    p.add_argument("--strict-model", default=str(root / "checkpoints/a14_s2"), help="derivative: fallback checkpoint")
    p.add_argument("--strict-levers", default=A17_LEVERS, help="derivative: fallback levers (A17)")
    p.add_argument("--max-size", type=float, default=1.85, help="derivative / libero-derivative: size limit")
    p.add_argument("--max-change", type=float, default=0.05, help="derivative / libero-derivative: sharpness limit")
    p.add_argument("--fallback-levers", default=None, help="libero-derivative: fallback levers (default C4L)")
    p.add_argument("--scene", default=SCENE_STAT, help="derivative: scene statistic")
    p.add_argument("--max-scene", type=float, default=MAX_SCENE, help="derivative: scene limit (inf to disable)")
    p.add_argument("--margin-ms", type=float, default=2.0, help="derivative: PrepClock deadline margin (ms)")
    p.add_argument("--rules", choices=("new", "old"), default="new", help="derivative: new vs old rules")
    p.add_argument(
        "--no-inline-capture",
        action="store_true",
        help="derivative: skip uncached prompt lengths instead of capturing inline (prevents stalls)",
    )
    p.add_argument("--warm-prompts", default=None, help="derivative: semicolon-separated prompts to pre-warm at startup")
    return p


def _start_optional_shm(service: StrictService, shm_sock: str | None) -> Any | None:
    """Attach a POSIX shared-memory IPC listener routed through `service.infer_sync` when `--shm-socket` is set."""
    if not shm_sock:
        return None
    from pi05_vllm.ipc_shm import ShmServer

    # Route SHM through StrictService.infer_sync so WS and SHM never touch CUDA graphs concurrently.
    shm_srv = ShmServer(service.infer_sync, service.metadata, shm_sock)
    shm_srv.start()
    logger.info("SHM IPC listening on %s", shm_sock)
    return shm_srv


def _make_edge_loader(args: argparse.Namespace, resources: dict[str, Any]) -> Callable[[], StrictService]:
    """Build the background startup loader for the standalone zero-vLLM `EdgePolicy` engine."""
    def load_edge() -> StrictService:
        from pi05_vllm.edge import EdgePolicy
        from pi05_vllm.samples import sample_observation

        policy = EdgePolicy(
            args.model,
            lossy=args.lossy,
            wait_mode=args.wait_mode,
            gpu_resize=not args.no_gpu_resize,
        )
        fmt = getattr(policy.codec, "observation_format", "droid")
        for i in range(6):
            policy.infer({**sample_observation(fmt, i % 8), "seed": i})
        logger.info(
            "edge engine ready: %s (%.1f MB weights, profile=%s)",
            policy.metadata["lossy"],
            policy.metadata["weight_mb"],
            policy.metadata["arch_profile"]["name"],
        )
        service = StrictService(policy, drop_stale=not args.no_drop_stale)
        resources["service"] = service
        resources["shm"] = _start_optional_shm(service, args.shm_sock)
        return service

    return load_edge


def _make_derivative_loader(
    args: argparse.Namespace, flags: dict[str, str], resources: dict[str, Any]
) -> Callable[[], DerivativePolicy]:
    """Build the background startup loader for the deprecated RTX-only `--engine derivative` opt-in."""
    def load_derivative() -> DerivativePolicy:
        from pi05_vllm.derivative_serve import frame_from_message
        from pi05_vllm.samples import sample_observation

        policy = DerivativePolicy(args, flags)
        resources["service"] = policy
        if args.warm_prompts:
            for pr in [x.strip() for x in args.warm_prompts.split(";") if x.strip()]:
                n = policy.engine.warm_prompt(pr)
                logger.info("pre-warmed prompt %r (%d graph lengths)", pr, n)
        frames = [
            frame_from_message(
                {**sample_observation("droid", 0), "stream": {"seq": i, "t": i / 15, "answer": False, "prepare": True}},
                0.0,
            )
            for i in range(2)
        ]
        times = policy.calibrate(frames)
        logger.info(
            "prepare: %d timed runs, median %.1f ms",
            len(times),
            1e3 * float(sorted(times)[len(times) // 2]) if times else -1,
        )
        return policy

    return load_derivative


def _make_libero_derivative_loader(args: argparse.Namespace, flags: dict[str, str]) -> Callable[[], Any]:
    """Build the background startup loader for the LIBERO closed-loop exact-derivative harness."""
    def load_libero_deriv():
        from pi05_vllm.derivative_libero import C4L, PREV, LiberoDerivativePolicy
        from pi05_vllm.samples import sample_observation

        policy = LiberoDerivativePolicy(
            args.model,
            fallback_levers=args.fallback_levers or C4L,
            max_change=args.max_change,
            max_size=args.max_size,
            flags=flags,
        )
        for i in range(10):
            obs = sample_observation("libero", i % 8)
            other = sample_observation("libero", (i + 1) % 8) if i % 2 else obs
            policy.infer({**obs, **{v: other[k] for k, v in PREV.items()}, "seed": i})
        return policy

    return load_libero_deriv


def _make_vllm_loader(
    args: argparse.Namespace, flags: dict[str, str], resources: dict[str, Any]
) -> Callable[[], StrictService]:
    """Build the background startup loader for legacy `--engine fast` and `--engine vllm` modes."""
    def load_vllm_strict() -> StrictService:
        from pi05_vllm.engine import make_llm
        from pi05_vllm.samples import sample_observation

        extra = {"quantization": args.quantization} if args.quantization else {}
        llm = make_llm(args.model, eager=args.eager, **extra)
        policy = (
            FastPolicy(llm, args.model, lossy=args.lossy, flags=flags)
            if args.engine == "fast"
            else VllmPolicy(llm, args.model)
        )
        fmt = getattr(llm.llm_engine.model_config.hf_config, "observation_format", "droid")
        for i in range(10):
            policy.infer({**sample_observation(fmt, i % 8), "seed": i})
        service = StrictService(policy, drop_stale=not args.no_drop_stale)
        resources["service"] = service
        resources["shm"] = _start_optional_shm(service, args.shm_sock)
        return service

    return load_vllm_strict


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level, args.log_format)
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

    flags: dict[str, str] = {}
    if args.engine in ("fast", "derivative", "libero-derivative") and not args.no_kernel_flags:
        flags = kernel_flags()
        os.environ.update(flags)
        logger.info("kernel flags (bench/kernel_flags.sh): %s", " ".join(f"{k}={v}" for k, v in sorted(flags.items())))
    if args.engine in ("fast", "derivative"):
        sys.setswitchinterval(2e-4)

    resources: dict[str, Any] = {"service": None, "shm": None}
    if args.engine == "edge":
        loader: Callable[[], Any] = _make_edge_loader(args, resources)
        stats_label = "strict service stats"
    elif args.engine == "derivative":
        if args.lossy or args.quantization or args.eager:
            raise SystemExit("--engine derivative takes --strict-levers, not --lossy / --quantization / --eager")
        loader = _make_derivative_loader(args, flags, resources)
        stats_label = "service stats"
    elif args.engine == "libero-derivative":
        loader = _make_libero_derivative_loader(args, flags)
        stats_label = ""
    else:
        if args.lossy and args.engine != "fast":
            raise SystemExit("--lossy needs --engine fast or --engine edge")
        loader = _make_vllm_loader(args, flags, resources)
        stats_label = ""

    try:
        asyncio.run(
            serve(
                None,
                args.host,
                args.port,
                max_msg_bytes=int(args.max_msg_mb * 1024 * 1024),
                debug_tracebacks=args.debug_tracebacks,
                single_session=not args.allow_multi_client,
                auth_token=args.auth_token,
                policy_loader=loader,
            )
        )
    finally:
        if resources["shm"] is not None:
            resources["shm"].close()
        if resources["service"] is not None:
            resources["service"].close()
            if stats_label and hasattr(resources["service"], "snapshot_stats"):
                logger.info("%s: %s", stats_label, json.dumps(resources["service"].snapshot_stats()))


if __name__ == "__main__":
    main()
