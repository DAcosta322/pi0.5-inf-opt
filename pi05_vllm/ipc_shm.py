"""Zero-copy POSIX shared-memory + UNIX domain socket IPC for on-robot Jetson deployment.

Avoids TCP/WebSocket framing and msgpack serialization of 300 KB RGB frames on Jetson's shared LPDDR5X bus:
  - Camera frames [2, 224, 224, 3] uint8 live in a fixed POSIX shared memory buffer.
  - Only a ~200-byte JSON header (format, state, prompt, seq, t_capture, optional noise) crosses the UNIX socket.
  - Replies return [H, D] float64 actions + server_timing (for downstream RTC / chunk alignment).
  - Supports both DROID and LIBERO observation wire formats, auto-resizes non-224x224 frames on the client, restricts
    UNIX socket permissions to 0o600 by default, and snapshots shared-memory frames before GPU submission to prevent
    torn reads after client timeouts.
"""

from __future__ import annotations

import atexit
import json
import os
import pathlib
import socket
import struct
import threading
import time
from multiprocessing import shared_memory
from typing import Any, Callable

import numpy as np

from pi05_vllm.openpi_compat import image_to_uint8

IMG_SHAPE = (2, 224, 224, 3)
IMG_NBYTES = int(np.prod(IMG_SHAPE))
_HDR = struct.Struct("!I")


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_HDR.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC peer closed connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket, max_bytes: int = 1024 * 1024) -> bytes:
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    if n > max_bytes:
        raise ValueError(f"IPC control message too large: {n} > {max_bytes}")
    return _recv_exact(sock, n)


class ShmServer:
    """Single-robot zero-copy IPC server over POSIX shared memory + UNIX socket."""

    def __init__(
        self,
        policy_fn: Callable[[dict[str, Any]], dict[str, Any]],
        metadata: dict[str, Any],
        sock_path: str | os.PathLike,
        shm_name: str | None = None,
        *,
        sock_mode: int = 0o600,
    ):
        self.policy_fn = policy_fn
        self.metadata = dict(metadata)
        self.sock_path = str(sock_path)
        self.sock_mode = int(sock_mode)
        self.shm = shared_memory.SharedMemory(name=shm_name, create=True, size=IMG_NBYTES)
        self.buf = np.ndarray(IMG_SHAPE, dtype=np.uint8, buffer=self.shm.buf)
        self._stop = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        atexit.register(self.close)

    def start(self) -> None:
        pathlib.Path(self.sock_path).unlink(missing_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(self.sock_path)
        os.chmod(self.sock_path, self.sock_mode)
        self._sock.listen(1)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, name="pi05-shm", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    hello = {"shm_name": self.shm.name, "img_shape": list(IMG_SHAPE), "metadata": self.metadata}
                    _send_frame(conn, json.dumps(hello).encode())
                    while not self._stop.is_set():
                        raw = _recv_frame(conn)
                        req = json.loads(raw.decode())
                        t0 = time.perf_counter()
                        # Snapshot shared-memory pixels immediately so a timed-out client cannot tear frames in flight.
                        img0 = self.buf[0].copy()
                        img1 = self.buf[1].copy()
                        fmt = req.get("format", "droid")
                        if fmt == "libero":
                            obs: dict[str, Any] = {
                                "observation/image": img0,
                                "observation/wrist_image": img1,
                                "prompt": req["prompt"],
                            }
                            if "state" in req and req["state"] is not None:
                                obs["observation/state"] = np.asarray(req["state"], dtype=np.float64)
                        elif fmt == "droid":
                            obs = {
                                "observation/exterior_image_1_left": img0,
                                "observation/wrist_image_left": img1,
                                "observation/joint_position": np.asarray(req["joint_position"], dtype=np.float64),
                                "observation/gripper_position": np.asarray(req["gripper_position"], dtype=np.float64),
                                "prompt": req["prompt"],
                            }
                        else:
                            raise ValueError(f"unsupported SHM observation format {fmt!r}")
                        if "seed" in req:
                            obs["seed"] = int(req["seed"])
                        if "noise" in req:
                            obs["noise"] = np.asarray(req["noise"], dtype=np.float32)
                        res = self.policy_fn(obs)
                        infer_ms = (time.perf_counter() - t0) * 1e3
                        reply = {
                            "actions": np.asarray(res["actions"], dtype=np.float64).tolist(),
                            "server_timing": {**res.get("policy_timing", {}), "infer_ms": infer_ms},
                            "seq": req.get("seq"),
                        }
                        _send_frame(conn, json.dumps(reply).encode())
                except EOFError:
                    pass
                except Exception as e:  # noqa: BLE001
                    try:
                        _send_frame(conn, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
                    except OSError:
                        pass

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        pathlib.Path(self.sock_path).unlink(missing_ok=True)
        try:
            self.shm.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> "ShmServer":
        if self._sock is None:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ShmClient:
    """On-robot zero-copy IPC client matching `ShmServer` (supports DROID and LIBERO formats)."""

    def __init__(self, sock_path: str | os.PathLike, timeout_s: float = 0.5):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout_s)
        self.sock.connect(str(sock_path))
        hello = json.loads(_recv_frame(self.sock).decode())
        self.metadata = hello["metadata"]
        self.img_shape = tuple(int(x) for x in hello["img_shape"])
        self.shm = shared_memory.SharedMemory(name=hello["shm_name"])
        self.buf = np.ndarray(self.img_shape, dtype=np.uint8, buffer=self.shm.buf)
        self.seq = 0
        self._closed = False

    def infer(self, obs: dict[str, Any], *, control_hz: float = 15.0, t_capture: float | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        target_size = self.img_shape[1]
        is_libero = "observation/image" in obs and "observation/exterior_image_1_left" not in obs
        if is_libero:
            im0 = image_to_uint8(obs["observation/image"], target_size)
            im1 = image_to_uint8(obs["observation/wrist_image"], target_size)
            np.copyto(self.buf[0], im0, casting="no")
            np.copyto(self.buf[1], im1, casting="no")
            req: dict[str, Any] = {
                "format": "libero",
                "prompt": str(obs.get("prompt", "")),
                "seq": self.seq,
            }
            if obs.get("observation/state") is not None:
                req["state"] = np.asarray(obs["observation/state"], dtype=np.float64).tolist()
        else:
            im0 = image_to_uint8(obs["observation/exterior_image_1_left"], target_size)
            im1 = image_to_uint8(obs["observation/wrist_image_left"], target_size)
            np.copyto(self.buf[0], im0, casting="no")
            np.copyto(self.buf[1], im1, casting="no")
            req = {
                "format": "droid",
                "joint_position": np.asarray(obs["observation/joint_position"], dtype=np.float64).tolist(),
                "gripper_position": np.asarray(obs["observation/gripper_position"], dtype=np.float64).tolist(),
                "prompt": str(obs.get("prompt", "")),
                "seq": self.seq,
            }
        self.seq += 1
        if obs.get("seed") is not None:
            req["seed"] = int(obs["seed"])
        if obs.get("noise") is not None:
            req["noise"] = np.asarray(obs["noise"], dtype=np.float32).tolist()
        _send_frame(self.sock, json.dumps(req).encode())
        reply = json.loads(_recv_frame(self.sock).decode())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if t_capture is not None:
            elapsed_ms = max(elapsed_ms, (time.time() - t_capture) * 1e3)
        actions = np.asarray(reply["actions"], dtype=np.float64)
        period_ms = 1000.0 / control_hz
        reply["actions"] = actions
        reply["client_timing"] = {
            "rtt_ms": elapsed_ms,
            "recommended_start_idx": min(int(round(elapsed_ms / period_ms)), max(len(actions) - 1, 0)),
        }
        return reply

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sock.close()
        finally:
            self.shm.close()

    def __enter__(self) -> "ShmClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
