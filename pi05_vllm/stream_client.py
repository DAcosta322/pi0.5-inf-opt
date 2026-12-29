"""Clients for the π0.5 policy servers:
  - `EdgeClient`: strict production client (WebSocket) with receive timeouts, Bearer auth, stale-frame error handling,
    context-manager cleanup, and latency-compensated chunk alignment (`recommended_start_idx`).
  - `StreamClient`: client for the quarantined RTX-only `--engine derivative` opt-in, hardened with socket timeouts,
    Bearer auth, and context-manager cleanup.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from pi05_vllm import msgpack_numpy

IMAGE_KEYS = ("observation/exterior_image_1_left", "observation/wrist_image_left")

__all__ = ["EdgeClient", "StreamClient", "StaleFrameError", "IMAGE_KEYS"]


class StaleFrameError(RuntimeError):
    """Raised when the server dropped a superseded queued frame under latest-frame-wins staleness control."""


def _auth_headers(auth_token: str | None) -> dict[str, str] | None:
    token = os.environ.get("PI05_AUTH_TOKEN") if auth_token is None else auth_token
    if token:
        return {"Authorization": f"Bearer {token}"}
    return None


class EdgeClient:
    """Production strict client supporting openpi WebSocket (`pi05-serve --engine edge`) with receive
    timeouts, optional Bearer auth, and latency-aware chunk start index for real-time robot control."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        timeout_s: float = 0.5,
        open_timeout_s: float = 30.0,
        control_hz: float = 15.0,
        auth_token: str | None = None,
    ):
        from websockets.sync.client import connect

        self.timeout_s = float(timeout_s)
        self.control_hz = float(control_hz)
        headers = _auth_headers(auth_token)
        connect_kw: dict[str, Any] = dict(compression=None, max_size=None, open_timeout=open_timeout_s)
        if headers is not None:
            connect_kw["additional_headers"] = headers
        self.ws = connect(f"ws://{host}:{port}", **connect_kw)
        self.packer = msgpack_numpy.Packer()
        self.metadata = msgpack_numpy.unpackb(self.ws.recv(timeout=open_timeout_s))

    def infer(
        self,
        obs: dict[str, Any],
        *,
        t_capture: float | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.ws.send(self.packer.pack(obs))
        raw = self.ws.recv(timeout=self.timeout_s if timeout_s is None else float(timeout_s))
        reply = msgpack_numpy.unpackb(raw)
        if isinstance(reply, str):
            raise RuntimeError(reply)
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"{reply['error']}: {reply.get('message', '')}")
        if isinstance(reply, dict) and reply.get("dropped_stale"):
            raise StaleFrameError(f"frame dropped by server: {reply.get('why', 'stale_queue')}")
        rtt_ms = (time.perf_counter() - t0) * 1e3
        elapsed_ms = rtt_ms if t_capture is None else max(rtt_ms, (time.time() - t_capture) * 1e3)
        actions = np.asarray(reply["actions"], dtype=np.float64)
        period_ms = 1000.0 / self.control_hz
        reply["actions"] = actions
        reply["client_timing"] = {
            "rtt_ms": rtt_ms,
            "elapsed_ms": elapsed_ms,
            "recommended_start_idx": min(int(round(elapsed_ms / period_ms)), max(len(actions) - 1, 0)),
        }
        return reply

    def close(self) -> None:
        self.ws.close()

    def __enter__(self) -> "EdgeClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class StreamClient:
    """Client for the experimental RTX-only `--engine derivative` mode (hardened with receive timeouts & Bearer auth)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        every: int = 8,
        *,
        timeout_s: float = 1.0,
        open_timeout_s: float = 600.0,
        auth_token: str | None = None,
    ):
        from websockets.sync.client import connect

        self.timeout_s = float(timeout_s)
        headers = _auth_headers(auth_token)
        connect_kw: dict[str, Any] = dict(compression=None, max_size=None, open_timeout=open_timeout_s)
        if headers is not None:
            connect_kw["additional_headers"] = headers
        self.ws = connect(f"ws://{host}:{port}", **connect_kw)
        self.packer = msgpack_numpy.Packer()
        self.metadata = msgpack_numpy.unpackb(self.ws.recv(timeout=open_timeout_s))
        if self.metadata.get("engine") != "derivative":
            self.ws.close()
            raise RuntimeError(f"not a derivative engine: {self.metadata}")
        self.every, self.seq = int(every), 0

    def schedule(self, step: int) -> tuple[bool, bool]:
        """(answer, prepare) for frame `step` on a call every `every` frames (1: every frame, both)."""
        if self.every <= 1:
            return True, True
        return step % self.every == 0, step % self.every == self.every - 1

    def _recv(self, timeout_s: float | None = None):
        t = getattr(self, "timeout_s", None) if timeout_s is None else float(timeout_s)
        try:
            return self.ws.recv(timeout=t) if t is not None else self.ws.recv()
        except TypeError:  # unit-test fake sockets whose recv() takes no timeout kwarg
            return self.ws.recv()

    def send(
        self,
        obs: dict,
        *,
        answer: bool,
        prepare: bool,
        t_capture: float | None = None,
        seq: int | None = None,
        noise=None,
        timeout_s: float | None = None,
    ) -> dict | None:
        seq = self.seq if seq is None else int(seq)
        self.seq = seq + 1
        msg = {k: v for k, v in obs.items() if answer or prepare or k not in IMAGE_KEYS}
        msg["stream"] = {
            "seq": seq,
            "t": time.time() if t_capture is None else float(t_capture),
            "answer": bool(answer),
            "prepare": bool(prepare),
        }
        if noise is not None:
            msg["noise"] = noise
        self.ws.send(self.packer.pack(msg))
        if not answer:
            return None
        reply = msgpack_numpy.unpackb(self._recv(timeout_s))
        if isinstance(reply, str):
            raise RuntimeError(reply)
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"{reply['error']}: {reply.get('message', '')}")
        return reply

    def infer(self, obs: dict, *, timeout_s: float | None = None) -> dict:
        """A plain openpi request: A17's [15, 8] chunk."""
        self.ws.send(self.packer.pack(obs))
        reply = msgpack_numpy.unpackb(self._recv(timeout_s))
        if isinstance(reply, str):
            raise RuntimeError(reply)
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"{reply['error']}: {reply.get('message', '')}")
        return reply

    def close(self) -> None:
        self.ws.close()

    def __enter__(self) -> "StreamClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
