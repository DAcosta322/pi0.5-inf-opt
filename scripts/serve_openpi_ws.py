#!/usr/bin/env python
"""openpi-compatible websocket policy server on the in-process vLLM engine (single robot, lowest latency).

Speaks openpi's protocol (openpi/serving/websocket_policy_server.py): metadata frame on connect, then one
msgpack-numpy observation -> one action dict per round trip, `server_timing` included, GET /healthz.
openpi_client.WebsocketClientPolicy and openpi's DROID example (examples/droid/main.py) work unchanged.

  scripts/gpu_run.sh python scripts/serve_openpi_ws.py --port 8000

Observations: the openpi DROID dict ("observation/exterior_image_1_left", "observation/wrist_image_left",
"observation/joint_position", "observation/gripper_position", "prompt"); optional "seed" (int) or "noise"
([15, 32] float32) make a request reproducible. Response: {"actions": float64 [15, 8], ...}.

--engine vllm  LLM.encode through vLLM's request path (the lossless reference).
--engine fast  the fast lane (pi05_vllm/fastpath.py): one CUDA graph replay per request around the same loaded
               model; every prompt-length bucket is captured at startup. Same outputs for the same "noise"; a
               "seed" draws noise on the host, so its values differ from the vLLM engine's GPU draw.
"""

from __future__ import annotations

import argparse
import asyncio
import http
import logging
import pathlib
import sys
import time
import traceback

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm import msgpack_numpy  # noqa: E402

logger = logging.getLogger("pi05.ws")


class VllmPolicy:
    def __init__(self, llm, model: str):
        self.llm = llm
        cfg = llm.llm_engine.model_config.hf_config
        self.metadata = {"server": "pi05_vllm", "model": model, "action_horizon": cfg.action_horizon,
                         "action_dim": cfg.robot_action_dim}

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        out = self.llm.encode({"data": obs}, pooling_task="plugin", use_tqdm=False)
        actions = np.asarray(out[0].outputs["actions"], dtype=np.float64)
        return {"actions": actions, "policy_timing": {"infer_ms": (time.perf_counter() - t) * 1e3}}


class FastPolicy:
    """VllmPolicy's contract through the fast lane."""

    def __init__(self, llm, model: str, capture_all: bool = True, lossy: str | None = None):
        from pi05_vllm.fastpath import TEXT_BUCKET_STEP, FastDroidPolicy, Pi05FastPath
        from pi05_vllm.io_processor import Pi05DroidCodec

        self.fast = Pi05FastPath.from_llm(llm, lossy=lossy)
        self.policy = FastDroidPolicy(self.fast, Pi05DroidCodec(model, llm.llm_engine.model_config.hf_config))
        if capture_all:  # no capture stall on the first request of a new prompt length
            self.fast.capture(list(range(TEXT_BUCKET_STEP, self.fast.max_text + 1, TEXT_BUCKET_STEP)))
        cfg = llm.llm_engine.model_config.hf_config
        self.metadata = {"server": "pi05_vllm", "engine": "fast", "model": model, "action_horizon": cfg.action_horizon,
                         "action_dim": cfg.robot_action_dim, "lossy": self.fast.lossy.label(),
                         "lossy_digest": self.fast.lossy.digest()}

    def infer(self, obs: dict) -> dict:
        t = time.perf_counter()
        actions = np.asarray(self.policy.infer(obs), dtype=np.float64)
        return {"actions": actions, "policy_timing": {"infer_ms": (time.perf_counter() - t) * 1e3}}


async def serve(policy, host: str, port: int) -> None:
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames

    def health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async def handler(websocket):
        logger.info("connection from %s", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(policy.metadata))
        prev_total = None
        while True:
            try:
                start = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                t = time.monotonic()
                result = policy.infer(obs)  # synchronous: one robot, one request in flight
                result["server_timing"] = {"infer_ms": (time.monotonic() - t) * 1e3}
                if prev_total is not None:
                    result["server_timing"]["prev_total_ms"] = prev_total * 1e3
                await websocket.send(packer.pack(result))
                prev_total = time.monotonic() - start
            except websockets.ConnectionClosed:
                logger.info("connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    async with ws_server.serve(handler, host, port, compression=None, max_size=None, process_request=health) as s:
        logger.info("serving on ws://%s:%d", host, port)
        await s.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--quantization", default=None, help="e.g. fp8_per_channel (opt-in FP8 tier, prefix only)")
    p.add_argument("--lossy", default=None, help='fast engine only: a gated LossyConfig, e.g. '
                   '"schedule=euler5,patches=letterbox" (pi05_vllm/lossy.py); default lossless')
    p.add_argument("--engine", choices=("vllm", "fast"), default="vllm",
                   help="vllm: LLM.encode (reference); fast: the fast lane (one CUDA graph per request)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from pi05_vllm.engine import make_llm
    from pi05_vllm.samples import sample_observation

    extra = {"quantization": args.quantization} if args.quantization else {}
    llm = make_llm(args.model, eager=args.eager, **extra)
    if args.lossy and args.engine != "fast":
        p.error("--lossy needs --engine fast")
    policy = FastPolicy(llm, args.model, lossy=args.lossy) if args.engine == "fast" else VllmPolicy(llm, args.model)
    fmt = getattr(llm.llm_engine.model_config.hf_config, "observation_format", "droid")
    for i in range(10):  # warm up (first requests pay one-time JIT / allocator costs)
        policy.infer({**sample_observation(fmt, i % 8), "seed": i})
    asyncio.run(serve(policy, args.host, args.port))


if __name__ == "__main__":
    main()
