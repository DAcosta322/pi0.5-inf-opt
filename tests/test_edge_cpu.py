"""CPU tests for the standalone Jetson/RTX edge runtime, serving hardening, i7 bug fixes, and 4-bit formats."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_edge_package_has_no_vllm_import():
    """Verify the entire standalone edge runtime, codec, IPC, and pure-Triton ops import with vLLM blocked."""
    code = """
import sys
class BlockVllm:
    def find_spec(self, fullname, path, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            raise ImportError(f"blocked {fullname}")
sys.meta_path.insert(0, BlockVllm())
import pi05_vllm.arch_profiles
import pi05_vllm.codec
import pi05_vllm.edge
import pi05_vllm.ipc_shm
import pi05_vllm.manifest
import pi05_vllm.ops.rope_stash
import pi05_vllm.ops.dense_attn
import pi05_vllm.ops.w4a8
import pi05_vllm.ops.quant_linear
assert not any(m == "vllm" or m.startswith("vllm.") for m in sys.modules), [m for m in sys.modules if "vllm" in m]
print("OK_NO_VLLM")
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "OK_NO_VLLM" in out.stdout


def test_arch_profiles_cover_jetson_and_rtx():
    from pi05_vllm.arch_profiles import profile_for_cc

    rtx = profile_for_cc(12, 0, 188)
    assert rtx.name == "sm120_rtx" and rtx.supports_fp8 and rtx.supports_nvfp4 and rtx.supports_pdl and rtx.l2_prefetch_ctas == 64
    thor = profile_for_cc(11, 0, 20)
    assert thor.name == "sm110_thor" and thor.supports_fp8 and thor.supports_nvfp4 and thor.preferred_4bit == "nvfp4" and thor.l2_prefetch_ctas == 0
    l4 = profile_for_cc(8, 9, 58)
    assert l4.name == "sm89_l4" and l4.supports_fp8 and not l4.supports_nvfp4 and not l4.supports_pdl and l4.preferred_4bit == "w4a8"
    l40s = profile_for_cc(8, 9, 142)
    assert l40s.name == "sm89_l40s" and l40s.supports_fp8 and not l40s.supports_nvfp4
    orin = profile_for_cc(8, 7, 16)
    assert orin.name == "sm87_orin" and not orin.supports_fp8 and not orin.supports_nvfp4 and orin.preferred_4bit == "w4a16"


def test_no_unsafe_torch_load_in_pi05_vllm():
    """Ensure no production file in pi05_vllm/ calls torch.load(..., weights_only=False)."""
    bad = []
    for path in (ROOT / "pi05_vllm").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                for kw in node.keywords:
                    if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        bad.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not bad, f"unsafe weights_only=False found: {bad}"


def test_lin4_encode_decode_roundtrip():
    from pi05_vllm.quant_formats import FORMATS, decode, encode

    assert "lin4" in FORMATS
    torch.manual_seed(0)
    w = (torch.randn(32, 128) * 0.1).to(torch.bfloat16)
    codes, scales = encode(w, "lin4")
    assert codes.dtype == torch.uint8 and codes.shape == (32, 128)
    assert scales.shape == (32, 128 // 16 + 1)
    dec = decode(codes, scales, "lin4", torch.bfloat16)
    assert dec.shape == w.shape and dec.dtype == torch.bfloat16
    rel_err = float((w.float() - dec.float()).norm() / w.float().norm())
    assert 0.03 < rel_err < 0.12, rel_err


def test_ws_single_session_readyz_and_security():
    """Verify single-session WS close 1013, /healthz vs /readyz, max_msg_bytes, and hidden tracebacks."""
    import websockets.exceptions
    from websockets.sync.client import connect

    from pi05_vllm import msgpack_numpy

    spec = importlib.util.spec_from_file_location("serve_openpi_ws_test", ROOT / "scripts/serve_openpi_ws.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)

    args = srv.build_parser().parse_args([])
    assert args.host == "127.0.0.1" and args.max_msg_mb == 8.0 and args.engine == "edge"

    class FakePolicy:
        metadata = {"server": "pi05_edge", "engine": "edge", "action_horizon": 15, "action_dim": 8}

        def infer(self, obs):
            if obs.get("boom"):
                raise ValueError("secret_internal_detail")
            return {"actions": np.ones((15, 8), dtype=np.float64)}

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    ready = srv.ReadyFlag(False)
    service = srv.StrictService(FakePolicy())
    loop_holder: dict = {}

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        task = loop.create_task(srv.serve(service, "127.0.0.1", port, max_msg_bytes=4096,
                                          debug_tracebacks=False, ready_flag=ready, single_session=True))
        loop_holder["task"] = task
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass
        finally:
            loop.close()

    th = threading.Thread(target=runner, daemon=True)
    th.start()
    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=1)
        assert exc.value.code == 503
        ready.ready = True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=1) as r:
            assert r.status == 200

        packer = msgpack_numpy.Packer()
        ws1 = connect(f"ws://127.0.0.1:{port}", open_timeout=5)
        meta = msgpack_numpy.unpackb(ws1.recv(timeout=5))
        assert meta["engine"] == "edge"

        ws2 = connect(f"ws://127.0.0.1:{port}", open_timeout=5)
        with pytest.raises(websockets.exceptions.ConnectionClosed) as cc:
            ws2.recv(timeout=5)
        assert cc.value.rcvd is not None and cc.value.rcvd.code == 1013
        ws2.close()

        ws1.send(packer.pack({"ok": True}))
        rep = msgpack_numpy.unpackb(ws1.recv(timeout=5))
        assert rep["actions"].shape == (15, 8)

        ws1.send(packer.pack({"boom": True}))
        err = msgpack_numpy.unpackb(ws1.recv(timeout=5))
        assert isinstance(err, dict) and err["error"] == "RuntimeError" and "Traceback" not in str(err)
        ws1.close()
        time.sleep(0.05)

        ws3 = connect(f"ws://127.0.0.1:{port}", open_timeout=5)
        _ = msgpack_numpy.unpackb(ws3.recv(timeout=5))
        ws3.send(b"x" * 10000)
        with pytest.raises(websockets.exceptions.ConnectionClosed) as cc2:
            ws3.recv(timeout=5)
        assert cc2.value.rcvd is not None and cc2.value.rcvd.code == 1009
        ws3.close()
    finally:
        loop_holder["loop"].call_soon_threadsafe(loop_holder["task"].cancel)
        th.join(timeout=5)
        service.close()


def test_derivative_service_fixes():
    """Verify bounded log, session reset, FIFO stale-answer drop, plain+prepare coexistence, noise mismatch, and warm skip."""
    from pi05_vllm.derivative_lane import DerivativeLane
    from pi05_vllm.derivative_rules import PERIOD
    from pi05_vllm.derivative_serve import DerivativeService, Frame

    block = threading.Event()
    calls = []

    lane = object.__new__(DerivativeLane)
    lane.invalidate()
    lane.graphs = {5: object()}
    lane.captured = 0

    def prepare(images, ids, s_old, s_pred, noise, *, seq=None, t_capture=None, key=None):
        calls.append(("prepare", seq))
        lane.prep_seq, lane.prep_t, lane.prep_key, lane.prepared_at = seq, t_capture, key, time.perf_counter()

    def call(images, s_new, check=False):
        calls.append(("call", None))
        lane.moved, lane.size, lane.dh, lane.h1n = 0.01, 0.5, np.zeros(512), np.ones(512)
        return np.full((8, 8), 1.0)

    lane.prepare, lane.call = prepare, call

    class FakeStrict:
        device = "cpu"

        def infer(self, images, ids, noise=None):
            calls.append(("strict", None))
            return np.full((15, 32), 2.0)

    e = types.SimpleNamespace(
        lane=lane, strict=FakeStrict(), max_change=0.05, max_size=1.85, max_scene=float("inf"), scene="max",
        strict_policy=types.SimpleNamespace(infer=lambda obs: np.full((15, 8), 3.0)),
        strict_ids=lambda p, s: [1] * len(p),
        ids=lambda p, s: [1] * len(p),
        norm=lambda s: np.asarray(s, np.float32),
        noise=lambda n: np.zeros((15, 32), np.float32) if n is None else n,
        robot=lambda a, strict=False: np.asarray(a)[:8, :8],
        warm_prompt=lambda p: 0,
    )
    svc = DerivativeService(e, prep_seed=[0.001], keep_log=True, max_log=5, drop_stale_answers=True,
                            inline_prompt_capture=False)
    try:
        img = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        st = np.zeros(8, dtype=np.float64)

        svc.submit(Frame(0, 0.0, time.perf_counter(), False, False, "unwarmed", st, None, session_id=1))
        svc.submit(Frame(1, PERIOD, time.perf_counter(), False, True, "unwarmed", st, img, session_id=1))
        for _ in range(200):
            if svc.stats["prep_skipped_warm"]:
                break
            time.sleep(0.01)
        assert svc.stats["prep_skipped_warm"] == 1

        plain_done = threading.Event()
        svc.submit(Frame(-1, 0.0, time.perf_counter(), False, False, "", st, None, run=lambda: block.wait(2.0)))
        svc.submit(Frame(2, 2 * PERIOD, time.perf_counter(), False, False, "hello", st, None, session_id=1))
        svc.submit(Frame(3, 3 * PERIOD, time.perf_counter(), False, True, "hello", st, img,
                         noise=np.ones((15, 32), np.float32), session_id=1))
        svc.submit(Frame(-1, 0.0, time.perf_counter(), True, False, "", None, None, plain={"x": 1},
                         reply=lambda r: plain_done.set()))
        block.set()
        assert plain_done.wait(timeout=5.0)
        for _ in range(200):
            if svc.stats["prepared"] >= 1:
                break
            time.sleep(0.01)
        assert svc.stats["prepared"] == 1 and lane.prep_seq == 3

        ans = {}
        ev = threading.Event()
        svc.submit(Frame(4, 4 * PERIOD, time.perf_counter(), True, False, "hello", st, img,
                         noise=np.full((15, 32), 7.0, np.float32), session_id=1,
                         reply=lambda r: (ans.update(r), ev.set())))
        assert ev.wait(timeout=5.0)
        assert ans["why"] == "noise"

        block.clear()
        replies = []
        done3 = threading.Event()

        def cap(r):
            replies.append(r)
            if len(replies) == 3:
                done3.set()

        svc.submit(Frame(-1, 0.0, time.perf_counter(), False, False, "", st, None, run=lambda: block.wait(2.0)))
        for s_idx in (10, 11, 12):
            svc.submit(Frame(s_idx, s_idx * PERIOD, time.perf_counter(), True, False, "hello", st, img,
                             session_id=1, reply=cap))
        block.set()
        assert done3.wait(timeout=5.0)
        assert sum(1 for r in replies if r.get("dropped_stale")) == 2
        assert sum(1 for r in replies if "actions" in r and r["seq"] == 12) == 1
        assert svc.stats["answer_dropped_stale"] == 2

        svc.reset_session(2)
        assert len(svc.states) == 0 and lane.prep_seq is None
        assert len(svc.log) <= 5
    finally:
        svc.close()


def test_shm_ipc_roundtrip():
    """Verify POSIX shared-memory zero-copy IPC server and client end-to-end."""
    from pi05_vllm.ipc_shm import ShmClient, ShmServer

    def fake_policy(obs):
        mean_val = float(obs["observation/exterior_image_1_left"].mean())
        return {"actions": np.full((15, 8), mean_val, dtype=np.float64), "policy_timing": {"gpu_ms": 1.2}}

    with tempfile.TemporaryDirectory() as td:
        sock_path = pathlib.Path(td) / "pi05.sock"
        srv = ShmServer(fake_policy, {"engine": "edge", "preset": "test"}, sock_path)
        srv.start()
        try:
            client = ShmClient(sock_path, timeout_s=5.0)
            assert client.metadata["engine"] == "edge"
            obs = {
                "observation/exterior_image_1_left": np.full((224, 224, 3), 42, dtype=np.uint8),
                "observation/wrist_image_left": np.full((224, 224, 3), 7, dtype=np.uint8),
                "observation/joint_position": np.zeros(7, dtype=np.float64),
                "observation/gripper_position": np.zeros(1, dtype=np.float64),
                "prompt": "pick up cup",
            }
            out = client.infer(obs, control_hz=15.0)
            assert out["actions"].shape == (15, 8)
            assert np.allclose(out["actions"], 42.0)
            assert "recommended_start_idx" in out["client_timing"]
            client.close()
        finally:
            srv.close()


def test_dist_gate_reports_horizon_15(tmp_path):
    """Verify dist_gate.compare_files evaluates both H=8 (formal) and horizon_15 (full chunk diagnostic)."""
    spec = importlib.util.spec_from_file_location("dist_gate_test", ROOT / "scripts/dist_gate.py")
    dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dg)

    rng = np.random.default_rng(0)
    f, s = 16, 16
    ref = rng.standard_normal((f, s, 15, 8)).astype(np.float32)
    null = rng.standard_normal((f, s, 15, 8)).astype(np.float32)
    cand = rng.standard_normal((f, s, 15, 8)).astype(np.float32)
    cand[:, :, 8:, :7] += 2.0
    ep = np.repeat(np.arange(4), 4)
    kind = np.asarray(["clean"] * f)
    frame = np.arange(f)
    for name, arr in (("ref.npz", ref), ("null.npz", null), ("cand.npz", cand)):
        np.savez(tmp_path / name, robot=arr, episode=ep, kind=kind, frame=frame)
    rep = dg.compare_files(tmp_path / "ref.npz", tmp_path / "cand.npz", tmp_path / "null.npz", reps=100, kinds=False)
    assert "horizon_15" in rep
    h8_shift = max(rep["subsets"]["clean"]["rows"]["mean_shift"]["bound"].values())
    h15_shift = max(rep["horizon_15"]["clean"]["rows"]["mean_shift"]["bound"].values())
    assert h15_shift > h8_shift + 0.5


def test_report_protects_handwritten_markdown():
    out = subprocess.run([sys.executable, str(ROOT / "bench/report.py"), "--out", str(ROOT / "results/REPORT.md")],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode != 0 and "refusing to overwrite" in (out.stderr + out.stdout)


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm not installed")
def test_io_processor_isolation_and_bounds():
    """Verify Pi05DroidIOProcessor isolates _pending_extra across async tasks and bounds _observations."""
    import collections
    import contextvars

    from pi05_vllm.io_processor import MAX_PENDING_OBSERVATIONS, Pi05DroidIOProcessor

    proc = object.__new__(Pi05DroidIOProcessor)
    proc._pending_extra = contextvars.ContextVar("test_pending", default=None)
    proc._observations = collections.OrderedDict()
    proc.codec = types.SimpleNamespace(
        delta_action_dims=7,
        observation=lambda d: {"prompt": d["prompt"]},
        prompt=lambda o: {"prompt_token_ids": [1, 2], "multi_modal_data": {"image": []}},
    )

    async def worker(seed_val: int):
        proc.pre_process({"prompt": f"p{seed_val}", "seed": seed_val}, request_id=f"r{seed_val}")
        await asyncio.sleep(0.01)
        params = proc.merge_pooling_params(None)
        return params.extra_kwargs["seed"]

    async def run_both():
        return await asyncio.gather(worker(11), worker(22))

    assert asyncio.run(run_both()) == [11, 22]

    # Simulate 100 aborted requests (pre_process without post_process): _observations stays bounded.
    for i in range(MAX_PENDING_OBSERVATIONS + 25):
        proc.pre_process({"prompt": f"leak{i}"}, request_id=f"aborted_{i}")
    assert len(proc._observations) == MAX_PENDING_OBSERVATIONS

