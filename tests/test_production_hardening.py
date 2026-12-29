"""Production-hardening tests: wire security, observation/action safety, manifest/wheel packaging,
profile isolation, async /readyz warmup, Bearer auth, /status & /metrics telemetry, WS+SHM single-thread
serialization, SHM permissions/formats, and real CUDA-graph EdgeEngine end-to-end execution."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import pathlib
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from multiprocessing import shared_memory

import msgpack
import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_bg_server(coro_factory):
    """Run an asyncio server coroutine in a background daemon thread and return (stop_fn, thread, exc_box)."""
    holder: dict = {"exc": None}
    started = threading.Event()

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        holder["loop"] = loop
        task = loop.create_task(coro_factory())
        holder["task"] = task
        started.set()
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:  # noqa: BLE001
            holder["exc"] = exc
        finally:
            loop.close()

    th = threading.Thread(target=runner, daemon=True)
    th.start()
    started.wait(timeout=5.0)

    def stop():
        loop = holder.get("loop")
        task = holder.get("task")
        if loop is not None and task is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)
        th.join(timeout=5.0)

    return stop, th, holder


def _wait_http(url: str, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                return int(r.status)
        except urllib.error.HTTPError as e:
            return int(e.code)
        except Exception:  # noqa: BLE001
            time.sleep(0.02)
    raise TimeoutError(f"timed out waiting for {url}")


# -------------------------------------------------------------------------------------- 1. Wire-protocol security
def test_msgpack_numpy_rejects_unsafe_dtypes_and_malformed_shapes():
    from pi05_vllm import msgpack_numpy

    # Valid roundtrip (arrays + scalars)
    payload = {
        "u8": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        "f32": np.array([1.0, -2.5], dtype=np.float32),
        "b": np.array([True, False], dtype=np.bool_),
        "scalar": np.float64(3.25),
    }
    rt = msgpack_numpy.unpackb(msgpack_numpy.packb(payload))
    np.testing.assert_array_equal(rt["u8"], payload["u8"])
    np.testing.assert_array_equal(rt["f32"], payload["f32"])
    np.testing.assert_array_equal(rt["b"], payload["b"])
    assert rt["scalar"] == np.float64(3.25)

    # Malicious / malformed wire payloads crafted directly with raw msgpack
    bad_objects = [
        # Object pointer array (CVE-class memory corruption vector)
        {b"__ndarray__": True, b"data": b"\x41" * 8, b"dtype": "|O", b"shape": [1]},
        # Structured / void dtype
        {b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|V8", b"shape": [1]},
        # Complex dtype
        {b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "<c8", b"shape": [1]},
        # String dtype
        {b"__ndarray__": True, b"data": b"abcd", b"dtype": "|S4", b"shape": [1]},
        # Negative dimension
        {b"__ndarray__": True, b"data": b"\x00" * 4, b"dtype": "<f4", b"shape": [-1]},
        # Rank > 4
        {b"__ndarray__": True, b"data": b"\x00", b"dtype": "|u1", b"shape": [1, 1, 1, 1, 1]},
        # Buffer length mismatch (truncation / over-read)
        {b"__ndarray__": True, b"data": b"\x00" * 4, b"dtype": "<f4", b"shape": [4]},
        # Element-count bomb
        {b"__ndarray__": True, b"data": b"", b"dtype": "|u1", b"shape": [5000, 5000]},
        # Boolean dimension
        {b"__ndarray__": True, b"data": b"\x00", b"dtype": "|u1", b"shape": [True]},
        # Unsafe scalar dtype
        {b"__npgeneric__": True, b"data": "x", b"dtype": "|O"},
    ]
    for bad in bad_objects:
        raw = msgpack.packb(bad)
        with pytest.raises(ValueError):
            msgpack_numpy.unpackb(raw)


def test_codec_decode_arrays_rejects_unsafe_b64_payloads():
    from pi05_vllm.codec import decode_arrays

    valid = np.array([[1.0, 2.0]], dtype=np.float32)
    out = decode_arrays({
        "ok": {"b64": base64.b64encode(valid.tobytes()).decode(), "shape": [1, 2], "dtype": "<f4"},
    })
    np.testing.assert_array_equal(out["ok"], valid)

    bad_cases = [
        {"x": {"b64": base64.b64encode(b"\x00" * 8).decode(), "shape": [1], "dtype": "|O"}},
        {"x": {"b64": base64.b64encode(b"\x00" * 8).decode(), "shape": [1], "dtype": "|V8"}},
        {"x": {"b64": base64.b64encode(b"\x00" * 4).decode(), "shape": [2, 2], "dtype": "<f4"}},
        {"x": {"b64": "!!!not-base64!!!", "shape": [1], "dtype": "|u1"}},
        {"x": {"b64": base64.b64encode(b"\x00").decode()}},  # missing shape
    ]
    for payload in bad_cases:
        with pytest.raises(ValueError):
            decode_arrays(payload)


# -------------------------------------------------------------------------------------- 2. Observation & action safety
def test_observation_validation_and_float_highlight_clipping():
    from pi05_vllm.openpi_compat import DroidObservation, LiberoObservation, image_to_uint8, to_uint8_hwc

    good_img = np.zeros((180, 320, 3), dtype=np.uint8)
    good_droid = {
        "observation/exterior_image_1_left": good_img,
        "observation/wrist_image_left": good_img,
        "observation/joint_position": np.zeros(7, dtype=np.float64),
        "observation/gripper_position": np.array([0.5], dtype=np.float64),
        "prompt": "pick up cup",
    }
    parsed = DroidObservation.from_openpi_dict(good_droid)
    assert parsed.state().shape == (8,)

    # Float highlights >1.0 must saturate to 255, never wrap modulo-256 to 0/1!
    bright = np.full((8, 8, 3), 1.05, dtype=np.float32)
    dark = np.full((8, 8, 3), -0.1, dtype=np.float32)
    assert int(to_uint8_hwc(bright).min()) == 255
    assert int(to_uint8_hwc(dark).max()) == 0
    assert int(image_to_uint8(bright, 8).min()) == 255

    # Reject missing keys, wrong shapes, NaN/Inf, invalid prompts, invalid image dtypes/channels
    invalid_droid_cases = [
        {k: v for k, v in good_droid.items() if k != "observation/joint_position"},
        {**good_droid, "observation/joint_position": np.zeros(6)},
        {**good_droid, "observation/joint_position": np.array([0.0, np.nan, 0, 0, 0, 0, 0])},
        {**good_droid, "observation/gripper_position": np.array([np.inf])},
        {**good_droid, "observation/gripper_position": np.array([0.1, 0.2])},
        {**good_droid, "observation/exterior_image_1_left": np.full((8, 8, 3), np.nan, dtype=np.float32)},
        {**good_droid, "observation/exterior_image_1_left": np.zeros((8, 8, 2), dtype=np.uint8)},
        {**good_droid, "observation/exterior_image_1_left": np.zeros((8, 8, 3), dtype=np.int32)},
        {**good_droid, "prompt": {"not": "a string"}},
    ]
    for bad in invalid_droid_cases:
        with pytest.raises(ValueError):
            DroidObservation.from_openpi_dict(bad)

    good_libero = {
        "observation/image": good_img,
        "observation/wrist_image": good_img,
        "observation/state": np.zeros(8, dtype=np.float64),
        "prompt": "open drawer",
    }
    assert LiberoObservation.from_openpi_dict(good_libero).state().shape == (8,)
    for bad_lib in (
        {k: v for k, v in good_libero.items() if k != "observation/image"},
        {**good_libero, "observation/state": np.zeros(7)},
        {**good_libero, "observation/state": np.array([np.nan] + [0.0] * 7)},
    ):
        with pytest.raises(ValueError):
            LiberoObservation.from_openpi_dict(bad_lib)


def test_codec_actions_rejects_non_finite_model_outputs():
    from pi05_vllm.codec import Pi05DroidCodec
    from pi05_vllm.openpi_compat import QuantileStats

    codec = object.__new__(Pi05DroidCodec)
    codec.norm_stats = {
        "actions": QuantileStats(q01=np.full(32, -1.0), q99=np.full(32, 1.0)),
        "state": QuantileStats(q01=np.full(8, -1.0), q99=np.full(8, 1.0)),
    }
    codec.robot_action_dim = 8
    codec.delta_action_dims = 0

    good = np.zeros((15, 32), dtype=np.float32)
    assert codec.actions(good).shape == (15, 8)

    bad = good.copy()
    bad[0, 3] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        codec.actions(bad)


# -------------------------------------------------------------------------------------- 3. Manifest, wheel data, profiles
def test_bundled_data_matches_results_and_works_outside_checkout(tmp_path, monkeypatch):
    from pi05_vllm import arch_profiles, manifest

    # Byte-for-byte sync between results/ and pi05_vllm/_data/
    bundled_root = ROOT / "pi05_vllm" / "_data"
    assert (bundled_root / "manifest.json").read_bytes() == (ROOT / "results" / "manifest.json").read_bytes()
    for prof_file in sorted((ROOT / "results" / "profiles").glob("*.json")):
        assert (bundled_root / "profiles" / prof_file.name).read_bytes() == prof_file.read_bytes()

    # Simulate a non-editable wheel install where PI05_ROOT has no results/ directory
    monkeypatch.setenv("PI05_ROOT", str(tmp_path))
    monkeypatch.delenv("PI05_MANIFEST_PATH", raising=False)
    monkeypatch.delenv("PI05_PROFILES_DIR", raising=False)

    m = manifest.load_manifest()
    assert "a17" in m["presets"] and "_data" in m["_manifest_path"]
    l4 = arch_profiles.profile_for_cc(8, 9, 58)
    assert l4.tuned_file is not None and "_data" in l4.tuned_file


def test_verify_preset_files_enforces_nonempty_sha256_and_paired_safetensors(tmp_path):
    from pi05_vllm import manifest

    # Preset without sha256 ("a17-fast") must fail verification, never silently pass
    errs = manifest.verify_preset_files("a17-fast")
    assert errs and "no sha256" in errs[0]

    # Build a valid synthetic preset with quant .json + .safetensors
    cfg_p = tmp_path / "checkpoints/demo/config.json"
    cfg_p.parent.mkdir(parents=True)
    cfg_p.write_text('{"action_dim": 32}')
    q_json = tmp_path / "results/quant/demo_q.json"
    q_json.parent.mkdir(parents=True)
    q_json.write_text('{"name": "demo_q"}')

    man_p = tmp_path / "manifest.json"
    man_p.write_text(json.dumps({
        "schema_version": 1,
        "presets": {
            "demo": {
                "engine": "edge",
                "model": "checkpoints/demo",
                "sha256": {
                    "checkpoints/demo/config.json": hashlib.sha256(cfg_p.read_bytes()).hexdigest(),
                    "results/quant/demo_q.json": hashlib.sha256(q_json.read_bytes()).hexdigest(),
                },
            }
        },
    }))

    # Missing paired .safetensors must be flagged!
    errs_missing_st = manifest.verify_preset_files("demo", path=man_p, root=tmp_path)
    assert any("safetensors" in e for e in errs_missing_st)

    # Adding paired .safetensors makes verification pass
    q_json.with_suffix(".safetensors").write_bytes(b"weights")
    assert manifest.verify_preset_files("demo", path=man_p, root=tmp_path) == []

    # CLI checks
    assert manifest.main(["--list", "--manifest", str(man_p)]) == 0
    assert manifest.main(["--verify", "demo", "--manifest", str(man_p), "--root", str(tmp_path)]) == 0
    assert manifest.main(["--verify", "a17-fast", "--manifest", str(man_p), "--root", str(tmp_path)]) == 1


def test_load_profile_tiles_resets_global_registries():
    from pi05_vllm.arch_profiles import load_profile_tiles, profile_for_cc, reset_profile_tiles
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops import w4a8

    reset_profile_tiles()
    base_splitk = dict(sg.TUNED_SPLITK)
    base_w4 = dict(w4a8.TUNED_W4)

    rtx = profile_for_cc(12, 0, 188)
    load_profile_tiles(rtx)
    assert len(sg.TUNED_SPLITK) > 0

    # Switching to sm87_orin (no tuned JSON file) must clear SM120 overrides instead of leaking them!
    orin = profile_for_cc(8, 7, 16)
    load_profile_tiles(orin)
    assert sg.TUNED_SPLITK == base_splitk
    assert w4a8.TUNED_W4 == base_w4


# -------------------------------------------------------------------------------------- 4. Config, CheckpointReader, zero-vLLM
def test_extract_rope_theta_and_single_file_checkpoint_reader(tmp_path):
    from safetensors.torch import save_file

    from pi05_vllm.edge.runtime import _extract_rope_theta
    from pi05_vllm.quant_apply import CheckpointReader

    assert _extract_rope_theta(types.SimpleNamespace(rope_parameters={"rope_theta": 50000.0})) == 50000.0
    assert _extract_rope_theta(types.SimpleNamespace(rope_parameters=types.SimpleNamespace(rope_theta=25000.0))) == 25000.0
    assert _extract_rope_theta(types.SimpleNamespace(rope_theta=12345.0)) == 12345.0
    assert _extract_rope_theta(types.SimpleNamespace()) == 10000.0

    with pytest.raises(FileNotFoundError):
        CheckpointReader(tmp_path)

    save_file({"a.weight": torch.ones(2, 3, dtype=torch.float32)}, str(tmp_path / "model.safetensors"))
    with CheckpointReader(tmp_path) as reader:
        assert "a.weight" in reader
        t = reader.get("a.weight", torch.float32)
        assert t.shape == (2, 3) and float(t.sum()) == 6.0


def test_serve_and_client_have_no_vllm_import():
    code = """
import sys
class BlockVllm:
    def find_spec(self, fullname, path, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            raise ImportError(f"blocked {fullname}")
sys.meta_path.insert(0, BlockVllm())
import pi05_vllm.serve
import pi05_vllm.stream_client
assert not any(m == "vllm" or m.startswith("vllm.") for m in sys.modules)
print("OK_SERVE_NO_VLLM")
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "OK_SERVE_NO_VLLM" in out.stdout


# -------------------------------------------------------------------------------------- 5. Hardened Server, Auth, Telemetry, SHM
def test_server_async_warmup_auth_status_metrics_and_cli(monkeypatch):
    import websockets.exceptions

    from pi05_vllm import serve as srv
    from pi05_vllm.stream_client import EdgeClient, StaleFrameError

    # CLI flags: --shm-socket and --shm-sock alias, --auth-token, PI05_AUTH_TOKEN, --log-format
    monkeypatch.setenv("PI05_AUTH_TOKEN", "env-secret")
    args = srv.build_parser().parse_args(["--shm-socket", "/tmp/test.sock", "--log-format", "json"])
    assert args.shm_sock == "/tmp/test.sock" and args.auth_token == "env-secret" and args.log_format == "json"
    args2 = srv.build_parser().parse_args(["--shm-sock", "/tmp/test2.sock", "--auth-token", "cli-secret"])
    assert args2.shm_sock == "/tmp/test2.sock" and args2.auth_token == "cli-secret"

    gate = threading.Event()

    class FakePolicy:
        metadata = {"server": "pi05_edge", "engine": "edge", "action_horizon": 15, "action_dim": 8}

        def infer(self, obs):
            if obs.get("return_stale"):
                return {"dropped_stale": True, "why": "stale_queue"}
            return {"actions": np.full((15, 8), 2.5, dtype=np.float64)}

    service_holder: dict = {}

    def slow_loader():
        gate.wait(timeout=5.0)
        svc = srv.StrictService(FakePolicy())
        service_holder["svc"] = svc
        return svc

    port = _free_port()
    token = "test-bearer-token-123"
    stop, _, holder = _start_bg_server(
        lambda: srv.serve(None, "127.0.0.1", port, auth_token=token, policy_loader=slow_loader)
    )
    try:
        # While warming up: /healthz -> 200, /readyz -> 503 (unauthenticated probes allowed)
        assert _wait_http(f"http://127.0.0.1:{port}/healthz") == 200
        assert _wait_http(f"http://127.0.0.1:{port}/readyz") == 503

        # Unauthenticated /status, /metrics, and WS upgrade must get 401
        for path in ("/status", "/metrics"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2)
            assert exc.value.code == 401
        with pytest.raises(websockets.exceptions.InvalidStatus) as ws_exc:
            EdgeClient("127.0.0.1", port, auth_token="", open_timeout_s=2.0)
        assert ws_exc.value.response.status_code == 401
        with pytest.raises(websockets.exceptions.InvalidStatus) as ws_exc2:
            EdgeClient("127.0.0.1", port, auth_token="wrong-token", open_timeout_s=2.0)
        assert ws_exc2.value.response.status_code == 401

        # Authenticated WS connection BEFORE warmup finishes gets closed with 1013 ("Server warming up")
        with pytest.raises(websockets.exceptions.ConnectionClosed) as early_cc:
            EdgeClient("127.0.0.1", port, auth_token=token, open_timeout_s=2.0)
        assert early_cc.value.rcvd is not None and early_cc.value.rcvd.code == 1013

        # Complete warmup -> /readyz flips to 200 READY
        gate.set()
        for _ in range(100):
            if _wait_http(f"http://127.0.0.1:{port}/readyz", timeout_s=1.0) == 200:
                break
            time.sleep(0.02)
        assert _wait_http(f"http://127.0.0.1:{port}/readyz") == 200

        # Authenticated EdgeClient roundtrip & StaleFrameError handling
        with EdgeClient("127.0.0.1", port, auth_token=token, timeout_s=5.0) as client:
            assert client.metadata["engine"] == "edge"
            rep = client.infer({"prompt": "hi"})
            assert rep["actions"].shape == (15, 8) and float(rep["actions"][0, 0]) == 2.5
            with pytest.raises(StaleFrameError):
                client.infer({"return_stale": True})

        # Authenticated /status & /metrics endpoints
        req_status = urllib.request.Request(
            f"http://127.0.0.1:{port}/status", headers={"Authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(req_status, timeout=2) as r:
            assert r.status == 200 and "application/json" in r.headers.get("Content-Type", "")
            st = json.loads(r.read().decode())
            assert st["ready"] is True and st["telemetry"]["answered"] == 2
            assert st["telemetry"]["infer_ms"]["n"] == 2

        req_metrics = urllib.request.Request(
            f"http://127.0.0.1:{port}/metrics", headers={"Authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(req_metrics, timeout=2) as r:
            text = r.read().decode()
            assert "pi05_server_ready 1" in text
            assert "pi05_requests_answered_total 2" in text
            assert 'pi05_infer_latency_ms{quantile="0.5"}' in text
    finally:
        gate.set()
        stop()
        if "svc" in service_holder:
            service_holder["svc"].close()
    assert holder["exc"] is None


def test_concurrent_ws_and_shm_serialized_on_single_worker_and_shm_hardening():
    from pi05_vllm import serve as srv
    from pi05_vllm.ipc_shm import ShmClient, ShmServer
    from pi05_vllm.stream_client import EdgeClient

    concurrency_violations = 0
    in_flight = 0
    guard = threading.Lock()
    worker_threads: set[int] = set()

    class SerialCheckPolicy:
        metadata = {"server": "pi05_edge", "engine": "edge", "action_horizon": 15, "action_dim": 8}

        def infer(self, obs):
            nonlocal in_flight, concurrency_violations
            with guard:
                in_flight += 1
                if in_flight > 1:
                    concurrency_violations += 1
                worker_threads.add(threading.get_ident())
            time.sleep(0.005)
            with guard:
                in_flight -= 1
            if "observation/image" in obs:
                val = float(obs["observation/image"].mean())
            else:
                val = float(obs["observation/exterior_image_1_left"].mean())
            return {"actions": np.full((15, 8), val, dtype=np.float64)}

    service = srv.StrictService(SerialCheckPolicy(), drop_stale=False)
    port = _free_port()
    stop_ws, _, _ = _start_bg_server(lambda: srv.serve(service, "127.0.0.1", port))

    with tempfile.TemporaryDirectory() as td:
        sock_path = pathlib.Path(td) / "pi05.sock"
        shm_name = None
        try:
            assert _wait_http(f"http://127.0.0.1:{port}/readyz") == 200
            with ShmServer(service.infer_sync, service.metadata, sock_path) as shm_srv:
                shm_name = shm_srv.shm.name
                # Verify UNIX socket permissions are restricted to owner (0o600)
                mode = stat.S_IMODE(os.stat(sock_path).st_mode)
                assert mode == 0o600, oct(mode)

                errors: list[BaseException] = []

                def ws_worker():
                    try:
                        obs = {
                            "observation/exterior_image_1_left": np.full((224, 224, 3), 10, dtype=np.uint8),
                            "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
                            "observation/joint_position": np.zeros(7),
                            "observation/gripper_position": np.zeros(1),
                            "prompt": "ws",
                        }
                        with EdgeClient("127.0.0.1", port, timeout_s=5.0) as client:
                            for _ in range(10):
                                out = client.infer(obs)
                                assert np.allclose(out["actions"], 10.0)
                    except BaseException as e:  # noqa: BLE001
                        errors.append(e)

                def shm_worker():
                    try:
                        # Non-224x224 DROID frame (180x320) -> auto-resized by ShmClient!
                        droid_obs = {
                            "observation/exterior_image_1_left": np.full((180, 320, 3), 80, dtype=np.uint8),
                            "observation/wrist_image_left": np.zeros((180, 320, 3), dtype=np.uint8),
                            "observation/joint_position": np.zeros(7),
                            "observation/gripper_position": np.zeros(1),
                            "prompt": "shm-droid",
                        }
                        # LIBERO observation format over SHM!
                        libero_obs = {
                            "observation/image": np.full((224, 224, 3), 55, dtype=np.uint8),
                            "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                            "observation/state": np.zeros(8),
                            "prompt": "shm-libero",
                        }
                        with ShmClient(sock_path, timeout_s=5.0) as client:
                            for _ in range(5):
                                out_d = client.infer(droid_obs)
                                assert out_d["actions"].shape == (15, 8) and float(out_d["actions"][0, 0]) > 20.0
                                out_l = client.infer(libero_obs)
                                assert np.allclose(out_l["actions"], 55.0)
                    except BaseException as e:  # noqa: BLE001
                        errors.append(e)

                t1 = threading.Thread(target=ws_worker)
                t2 = threading.Thread(target=shm_worker)
                t1.start()
                t2.start()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)
                assert not errors, errors
                assert concurrency_violations == 0
                assert len(worker_threads) == 1
                assert service.snapshot_stats()["answered"] == 20

            # After `with ShmServer(...)` exits: UNIX socket and /dev/shm segment must both be unlinked!
            assert not sock_path.exists()
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=shm_name, create=False)
        finally:
            stop_ws()
            service.close()


# -------------------------------------------------------------------------------------- 6. Real CUDA GPU EdgeEngine E2E
def _write_tiny_pi05_checkpoint(ckpt_dir: pathlib.Path) -> None:
    """Create a tiny valid single-file pi0.5 checkpoint (<5 MB) exercising every EdgeEngine Triton kernel."""
    from safetensors.torch import save_file

    vit_d, vit_ff, vit_h, vit_l = 144, 256, 2, 2
    txt_d, txt_ff, txt_h, txt_hd, txt_l, vocab = 256, 512, 2, 64, 2, 64
    exp_d, exp_ff, exp_h, exp_hd, exp_l = 256, 512, 2, 64, 2
    action_dim, horizon = 32, 15

    cfg = {
        "model_type": "pi05",
        "action_dim": action_dim,
        "action_horizon": horizon,
        "num_steps": 2,
        "robot_action_dim": 8,
        "delta_action_dims": 0,
        "max_token_len": 64,
        "discrete_state_input": True,
        "num_images": 2,
        "observation_format": "droid",
        "max_prefix_len": 1024,
        "projection_dim": txt_d,
        "vision_config": {
            "hidden_size": vit_d,
            "intermediate_size": vit_ff,
            "num_hidden_layers": vit_l,
            "num_attention_heads": vit_h,
            "image_size": 224,
            "patch_size": 14,
            "num_channels": 3,
            "layer_norm_eps": 1e-6,
        },
        "text_config": {
            "hidden_size": txt_d,
            "intermediate_size": txt_ff,
            "num_hidden_layers": txt_l,
            "num_attention_heads": txt_h,
            "num_key_value_heads": 1,
            "head_dim": txt_hd,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "action_expert_config": {
            "hidden_size": exp_d,
            "intermediate_size": exp_ff,
            "num_hidden_layers": exp_l,
            "num_attention_heads": exp_h,
            "num_key_value_heads": 1,
            "head_dim": exp_hd,
            "rms_norm_eps": 1e-6,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))

    g = torch.Generator().manual_seed(0)

    def w(shape, scale=0.02, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=g) * scale).to(dtype)

    tensors: dict[str, torch.Tensor] = {}
    vt = "vision_tower.vision_model."
    tensors[vt + "embeddings.patch_embedding.weight"] = w((vit_d, 3, 14, 14), dtype=torch.float32)
    tensors[vt + "embeddings.patch_embedding.bias"] = torch.zeros(vit_d, dtype=torch.float32)
    tensors[vt + "embeddings.position_embedding.weight"] = w((256, vit_d), dtype=torch.float32)
    for i in range(vit_l):
        p = f"{vt}encoder.layers.{i}."
        for ln in ("layer_norm1", "layer_norm2"):
            tensors[f"{p}{ln}.weight"] = torch.ones(vit_d, dtype=torch.bfloat16)
            tensors[f"{p}{ln}.bias"] = torch.zeros(vit_d, dtype=torch.bfloat16)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            tensors[f"{p}self_attn.{proj}.weight"] = w((vit_d, vit_d))
            tensors[f"{p}self_attn.{proj}.bias"] = torch.zeros(vit_d, dtype=torch.bfloat16)
        tensors[f"{p}mlp.fc1.weight"] = w((vit_ff, vit_d))
        tensors[f"{p}mlp.fc1.bias"] = torch.zeros(vit_ff, dtype=torch.bfloat16)
        tensors[f"{p}mlp.fc2.weight"] = w((vit_d, vit_ff))
        tensors[f"{p}mlp.fc2.bias"] = torch.zeros(vit_d, dtype=torch.bfloat16)
    tensors[vt + "post_layernorm.weight"] = torch.ones(vit_d, dtype=torch.bfloat16)
    tensors[vt + "post_layernorm.bias"] = torch.zeros(vit_d, dtype=torch.bfloat16)
    tensors["multi_modal_projector.weight"] = w((txt_d, vit_d))
    tensors["multi_modal_projector.bias"] = torch.zeros(txt_d, dtype=torch.bfloat16)

    tensors["prefix_lm.embed_tokens.weight"] = w((vocab, txt_d))
    for i in range(txt_l):
        p = f"prefix_lm.layers.{i}."
        tensors[f"{p}input_layernorm.weight"] = torch.zeros(txt_d, dtype=torch.bfloat16)
        tensors[f"{p}self_attn.q_proj.weight"] = w((txt_h * txt_hd, txt_d))
        tensors[f"{p}self_attn.k_proj.weight"] = w((txt_hd, txt_d))
        tensors[f"{p}self_attn.v_proj.weight"] = w((txt_hd, txt_d))
        if i < txt_l - 1:
            tensors[f"{p}post_attention_layernorm.weight"] = torch.zeros(txt_d, dtype=torch.bfloat16)
            tensors[f"{p}self_attn.o_proj.weight"] = w((txt_d, txt_h * txt_hd))
            tensors[f"{p}mlp.gate_proj.weight"] = w((txt_ff, txt_d))
            tensors[f"{p}mlp.up_proj.weight"] = w((txt_ff, txt_d))
            tensors[f"{p}mlp.down_proj.weight"] = w((txt_d, txt_ff))

    for i in range(exp_l):
        p = f"expert.layers.{i}."
        tensors[f"{p}self_attn.q_proj.weight"] = w((exp_h * exp_hd, exp_d))
        tensors[f"{p}self_attn.k_proj.weight"] = w((exp_hd, exp_d))
        tensors[f"{p}self_attn.v_proj.weight"] = w((exp_hd, exp_d))
        tensors[f"{p}self_attn.o_proj.weight"] = w((exp_d, exp_h * exp_hd))
        tensors[f"{p}mlp.gate_proj.weight"] = w((exp_ff, exp_d))
        tensors[f"{p}mlp.up_proj.weight"] = w((exp_ff, exp_d))
        tensors[f"{p}mlp.down_proj.weight"] = w((exp_d, exp_ff))
        for ln in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{p}{ln}.dense.weight"] = w((3 * exp_d, exp_d))
            tensors[f"{p}{ln}.dense.bias"] = torch.zeros(3 * exp_d, dtype=torch.bfloat16)
    tensors["expert.norm.dense.weight"] = w((3 * exp_d, exp_d))
    tensors["expert.norm.dense.bias"] = torch.zeros(3 * exp_d, dtype=torch.bfloat16)
    tensors["expert.time_mlp_in.weight"] = w((exp_d, exp_d), dtype=torch.float32)
    tensors["expert.time_mlp_in.bias"] = torch.zeros(exp_d, dtype=torch.float32)
    tensors["expert.time_mlp_out.weight"] = w((exp_d, exp_d), dtype=torch.float32)
    tensors["expert.time_mlp_out.bias"] = torch.zeros(exp_d, dtype=torch.float32)
    tensors["expert.action_in_proj.weight"] = w((exp_d, action_dim), dtype=torch.float32)
    tensors["expert.action_in_proj.bias"] = torch.zeros(exp_d, dtype=torch.float32)
    tensors["expert.action_out_proj.weight"] = w((action_dim, exp_d))
    tensors["expert.action_out_proj.bias"] = torch.zeros(action_dim, dtype=torch.bfloat16)
    save_file(tensors, str(ckpt_dir / "model.safetensors"))


@pytest.mark.gpu
def test_edge_engine_synthetic_cuda_graph_end_to_end(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")

    from pi05_vllm.edge import EdgeEngine

    _write_tiny_pi05_checkpoint(tmp_path)

    # Reject non-CUDA device cleanly upfront
    with pytest.raises(RuntimeError, match="CUDA"):
        EdgeEngine(str(tmp_path), device="cpu")

    rng = np.random.default_rng(7)
    imgs = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    ids = [1, 5, 9, 12, 17, 23]
    nz = rng.standard_normal((15, 32)).astype(np.float32)

    with EdgeEngine(str(tmp_path), lossy="schedule=euler2", device="cuda", max_text_tokens=32, wait_mode="event") as eng:
        eng.capture([16])
        out_event = eng.infer(imgs, ids, noise=nz)
        assert out_event.shape == (15, 32) and out_event.dtype == np.float32 and np.isfinite(out_event).all()

        # Event vs spin wait parity
        eng.wait_mode = "spin"
        out_spin = eng.infer(imgs, ids, noise=nz)
        assert np.array_equal(out_event, out_spin)

        # infer_many parity against repeated infer
        noises = rng.standard_normal((3, 15, 32)).astype(np.float32)
        many = eng.infer_many(imgs, ids, noises)
        for k in range(3):
            assert np.array_equal(many[k], eng.infer(imgs, ids, noise=noises[k]))

        # Noise / batch validation
        with pytest.raises(ValueError, match="shape"):
            eng.infer(imgs, ids, noise=np.zeros((10, 32), dtype=np.float32))
        bad_nz = nz.copy()
        bad_nz[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            eng.infer(imgs, ids, noise=bad_nz)
        with pytest.raises(ValueError, match="noises"):
            eng.infer_many(imgs, ids, np.zeros((0, 15, 32), dtype=np.float32))

    # Calls after context-manager close must raise clearly
    with pytest.raises(RuntimeError, match="closed"):
        eng.infer(imgs, ids, noise=nz)


def test_documentation_links_resolve():
    """Every relative markdown link across README and companion docs must point to an existing repo path."""
    import re

    docs = [
        ROOT / "README.md",
        ROOT / "docs" / "ARCHITECTURE.md",
        ROOT / "docs" / "EXPERIMENTS.md",
        ROOT / "pi05_train" / "README.md",
        ROOT / "scripts" / "README.md",
        ROOT / "bench" / "README.md",
    ]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    fenced_re = re.compile(r"```.*?```", re.DOTALL)
    broken: list[str] = []

    for doc in docs:
        assert doc.exists(), f"missing documentation file: {doc}"
        body = fenced_re.sub("", doc.read_text(encoding="utf-8"))
        for target in link_re.findall(body):
            target = target.strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (doc.parent / rel_path).resolve()
            if not resolved.exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")

    assert not broken, f"broken documentation links: {broken}"
