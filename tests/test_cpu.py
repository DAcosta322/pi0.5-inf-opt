"""CPU unit test suite (no GPU required): OpenPI parity, flow schedules, quantization, distillation, and serving logic.

Run:
    .venv/bin/python -m pytest -q tests/test_cpu.py

Sections:
    1. OpenPI Golden, Prompt, Normalization, & Wire Format Parity
    2. Flow Schedules, LossyConfig, Perturbations, & R1 Quality Gates
    3. Quantization Formats, Folding, Rotation, & GPTQ
    4. Token/Patch Selectors, Kernel Operands, Add-Ons, & Teacher Caches
    5. Distillation, LoRA, Pruning, Levers, & Bias Correction
    6. Experimental Prepared, Difference, & Derivative Policies
    7. Roofline & LIBERO Derivative Logic
"""

from __future__ import annotations

import base64
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/pi05_droid_vllm"
GOLDEN = ROOT / "golden/pi05_droid_golden.npz"

HAS_VLLM = importlib.util.find_spec("vllm") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

needs_ckpt = pytest.mark.skipif(not (CKPT / "config.json").exists(), reason="converted checkpoint missing")
needs_golden = pytest.mark.skipif(not GOLDEN.exists(), reason="run scripts/make_golden.py first")
needs_vllm = pytest.mark.skipif(not HAS_VLLM, reason="vllm not installed")
needs_transformers = pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")


@pytest.fixture(scope="module")
def codec():
    if not (CKPT / "config.json").exists():
        pytest.skip("converted checkpoint missing")
    from pi05_vllm.codec import Pi05DroidCodec

    return Pi05DroidCodec(str(CKPT))


# ==============================================================================
# Section 1: OpenPI Golden, Prompt, Normalization, & Wire Format Parity
# ==============================================================================


@needs_ckpt
@needs_golden
def test_prompt_tokens_and_images_match_openpi(codec):
    from pi05_vllm.processor import images_to_uint8
    from pi05_vllm.samples import droid_observation

    g = np.load(GOLDEN)
    for i in range(json.loads(str(g["meta"]))["num"]):
        prompt = codec.prompt(codec.observation(droid_observation(i)))
        assert prompt["prompt_token_ids"] == g[f"tokens_{i}"].tolist()
        images = images_to_uint8(prompt["multi_modal_data"]["image"], 224).numpy()
        np.testing.assert_array_equal(images, g[f"images_{i}"])


@needs_ckpt
@needs_transformers
def test_hf_tokenizer_matches_sentencepiece(codec):
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(str(CKPT))
    assert hf.convert_tokens_to_ids("<image>") == 257152
    for text in ["Task: pick up the cup, State: 0 12 255 128 7 99 3 200;\nAction: ", "x_y\nz 0123456789", "  "]:
        assert hf(text, add_special_tokens=True)["input_ids"] == codec.tokenizer.encode(text, add_bos=True)


def test_state_digitization_matches_openpi_formula():
    from pi05_vllm.openpi_compat import discretize_state

    state = np.array([-1.5, -1.0, -0.99, 0.0, 0.5, 0.999, 1.0, 2.0])
    expected = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1  # openpi: no clipping (-1 possible)
    np.testing.assert_array_equal(discretize_state(state), expected)


def test_pi05_prompt_format():
    from pi05_vllm.openpi_compat import pi05_prompt

    s = pi05_prompt(" put_the cup\nin the sink ", np.array([-1.0, 0.0, 0.999]))
    assert s == "Task: put the cup in the sink, State: 0 128 255;\nAction: "


def test_flow_timesteps_fp32_accumulation():
    from pi05_vllm.flow import flow_timesteps

    t = flow_timesteps(10)
    assert len(t) == 10 and t[0] == 1.0 and t[2] == float(np.float32(0.79999995))
    acc = np.float32(1.0)
    for v in t:
        assert v == float(acc)
        acc = np.float32(acc + np.float32(-0.1))


def test_quantile_unnormalize_inverts_normalize():
    from pi05_vllm.openpi_compat import QuantileStats

    q = QuantileStats(q01=np.array([-2.0, 0.0, 1.0]), q99=np.array([2.0, 1.0, 3.0]))
    x = np.array([[0.3, 0.5, 2.5], [-2.0, 1.0, 1.0]])
    np.testing.assert_allclose(q.unnormalize(q.normalize(x)), x, atol=1e-6)


@needs_ckpt
def test_checkpoint_layout():
    index = json.loads((CKPT / "model.safetensors.index.json").read_text())["weight_map"]
    keys = set(index)
    assert len(keys) == 811
    count = lambda prefix: sum(k.startswith(prefix) for k in keys)  # noqa: E731
    assert count("vision_tower.vision_model.encoder.layers.") == 27 * 16  # 2 layer norms, q/k/v/out, fc1/fc2: weight + bias each
    assert count("prefix_lm.layers.") == 18 * 9
    assert count("expert.layers.") == 18 * (7 + 4)  # 7 linears + 2 adaRMS Dense (weight, bias)
    assert {"prefix_lm.embed_tokens.weight", "multi_modal_projector.weight", "expert.action_out_proj.bias"} <= keys
    cfg = json.loads((CKPT / "config.json").read_text())
    assert cfg["architectures"] == ["Pi05ForActionPrediction"] and cfg["is_causal"] is False


def test_msgpack_numpy_matches_openpi_wire_format():
    from pi05_vllm import msgpack_numpy

    obs = {"img": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "q": np.float32(1.5), "prompt": "hi"}
    out = msgpack_numpy.unpackb(msgpack_numpy.packb(obs))
    np.testing.assert_array_equal(out["img"], obs["img"])
    assert out["q"] == np.float32(1.5) and out["prompt"] == "hi"
    raw = msgpack_numpy.pack_array(obs["img"])
    assert set(raw) == {b"__ndarray__", b"data", b"dtype", b"shape"}  # openpi_client.msgpack_numpy keys


def test_json_b64_arrays_decode():
    from pi05_vllm.codec import decode_arrays

    a = np.random.default_rng(0).random((3, 4)).astype(np.float64)
    enc = {"x": {"b64": base64.b64encode(a.tobytes()).decode(), "shape": [3, 4], "dtype": a.dtype.str}, "p": "t"}
    out = decode_arrays(enc)
    np.testing.assert_array_equal(out["x"], a)
    assert out["p"] == "t"


def test_engine_settings_cover_prompt_lengths():
    from pi05_vllm.engine import DEFAULT_CAPTURE_SIZES, engine_kwargs

    kw = engine_kwargs("m")
    assert kw["max_num_seqs"] == 1 and kw["runner"] == "pooling"
    # P = 512 image tokens + 1..200 text tokens must fit the largest prefix graph
    assert max(DEFAULT_CAPTURE_SIZES) >= 512 + 200
    assert kw["compilation_config"]["cudagraph_mm_encoder"] is True
    assert engine_kwargs("m", eager=True)["compilation_config"] is None


@needs_ckpt
def test_prompt_token_table_matches_sentencepiece(codec):
    """The cached-head + per-value token table equals SentencePiece for every value (-1..255) at every one of the
    8 state positions, for DROID prompts and edge-case prompts (empty, underscores/newlines, truncated at 200)."""
    from pi05_vllm.openpi_compat import Pi05PromptTokens, pi05_prompt_token_ids
    from pi05_vllm.samples import droid_frames

    tok = codec.tokenizer
    table = tok.composer
    assert isinstance(table, Pi05PromptTokens) and table.ok
    prompts = sorted({f["prompt"] for f in droid_frames()}) + ["", "open_the drawer\nnow", "go " * 120]
    rng = np.random.default_rng(0)
    for p in prompts[:6] + prompts[-3:]:
        for pos in range(8):
            fill = rng.integers(-1, 256, 8).tolist()
            for v in range(-1, 256):
                values = list(fill)
                values[pos] = v
                assert table.compose(p, values) == table.reference(p, values), (p, pos, v)
    for p in prompts:  # through the real entry point: normalised states, including out-of-range ones
        for _ in range(20):
            state = rng.uniform(-1.3, 1.3, 8)
            assert tok.prompt_ids(p, state) == pi05_prompt_token_ids(tok.encode, p, state, tok.max_len)


@needs_vllm
@needs_transformers
def test_image_to_uint8_matches_images_to_uint8():
    """The fast lane's per-image conversion equals the multimodal processor's for every supported input form."""
    from pi05_vllm.openpi_compat import image_to_uint8
    from pi05_vllm.processor import images_to_uint8

    rng = np.random.default_rng(0)
    u8 = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    raw = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    cases = [u8, raw, raw.transpose(2, 0, 1).copy(), raw[..., 0].copy(), (raw / 255.0).astype(np.float32),
             rng.integers(0, 256, (224, 224, 4), dtype=np.uint8)]
    for im in cases:
        ours = image_to_uint8(im, 224)
        ref = images_to_uint8([im], 224)[0].numpy()
        assert ours.dtype == np.uint8 and ours.shape == (224, 224, 3)
        assert np.array_equal(ours, ref)
    assert np.shares_memory(image_to_uint8(u8, 224), u8)  # client-resized uint8: no copy before the staging buffer


# ==============================================================================
# Section 2: Flow Schedules, LossyConfig, Perturbations, & R1 Quality Gates
# ==============================================================================


def test_flow_schedules():
    from pi05_vllm.flow import flow_timesteps
    from pi05_vllm.sampler import FlowSchedule, euler, get_schedule, grid

    for n in (1, 2, 3, 5, 10):
        s = euler(n)
        assert list(s.times) == flow_timesteps(n)
        assert s.steps == (-1.0 / n,) * n and s.betas == (0.0,) * n
        assert get_schedule(f"euler{n}") == s and get_schedule(s) is s
    assert euler(10).digest() == euler(10).digest() != euler(5).digest()
    g = grid([1.0, 0.6, 0.25], betas=[0.0, 0.3, -0.1])
    assert g.num_steps == 3 and abs(sum(g.steps) + 1.0) < 1e-12
    assert g.steps[0] == pytest.approx(-0.4, abs=1e-7) and g.steps[-1] == pytest.approx(-0.25, abs=1e-7)
    with pytest.raises(ValueError):
        grid([0.9, 0.5])  # must start at t = 1
    with pytest.raises(ValueError):
        grid([1.0, 0.5], betas=[0.2, 0.0])  # beta_0 has no previous velocity
    with pytest.raises(ValueError):
        FlowSchedule("bad", (1.0, 0.5), (-0.5, -0.4), (0.0, 0.0))  # steps do not reach t = 0
    with pytest.raises(KeyError):
        get_schedule("no_such_schedule")


def _toy_velocity(x, t):
    """A smooth velocity field per 15 x 32 chunk: x [..., 15, 32], t [...]."""
    import torch

    return torch.sin(1.5 * x + 0.7 * t[..., None, None]) * 0.8 - 0.3 * x


def _run_parallel(sched, x0):
    """Pi05ActionExpert._denoise_parallel with nodes_pass replaced by the toy field (the tables carry the times)."""
    import types

    import torch

    from pi05_vllm.expert import Pi05ActionExpert

    table = torch.tensor(sched.times)
    calls = []

    def nodes_pass(xs, table, positions, prefetched=False, last=True):
        calls.append((len(xs), prefetched, last))
        return _toy_velocity(xs, table)

    fake = types.SimpleNamespace(nodes_pass=nodes_pass, _node_weights={}, _ada_tables={sched.digest(): table},
                                 ada_table=table, _nodes_attn=object())
    Pi05ActionExpert._prepare_nodes(fake, sched)
    out = Pi05ActionExpert._denoise_parallel(fake, sched, x0, None, None)
    n = len(sched.nodes)
    assert calls == [(len(ns), p > 0, p == n - 1) for p, ns in enumerate(sched.nodes)]
    return out


@needs_vllm
def test_parallel_schedules():
    import torch

    from pi05_vllm.sampler import PARALLEL_GRID, ParallelSchedule, euler, get_schedule, picard

    x0 = torch.randn(15, 32, generator=torch.Generator().manual_seed(5))
    x, xs = x0, [x0]
    for t in euler(PARALLEL_GRID).times:
        x = x - _toy_velocity(x, torch.tensor(t)) / PARALLEL_GRID
        xs.append(x)
    errs = {}
    for p in (1, 2, 3, 5, 10):
        s = get_schedule(f"picard{p}")
        assert s == picard(p) and s.num_steps == p and s.times == euler(PARALLEL_GRID).times
        errs[p] = float((_run_parallel(s, x0) - x).abs().max())
    assert errs[10] < 1e-6  # ten passes are the ten Euler steps
    assert errs[1] > 2 * errs[2] and errs[2] > 2 * errs[3] and errs[3] > 4 * errs[5]  # converging, at least 2x per pass
    one = x0 - _toy_velocity(x0, torch.tensor(1.0))
    torch.testing.assert_close(_run_parallel(picard(1), x0), one)  # one pass is one Euler step

    rt = ParallelSchedule.from_json("x", json.loads(json.dumps(picard(3).to_json())))
    assert rt.digest() == picard(3).digest() != picard(2).digest() and rt.max_nodes == 9
    # sparse nodes: pass 2 at nodes 2, 5 and 9 of the grid, output weights summing to the step from t = 1 to 0
    sp = ParallelSchedule("sparse", ((0,), (2, 5, 9)), (((-0.2,), (-0.5,), (-0.9,)),), (-0.1, -0.3, -0.3, -0.3))
    v0 = _toy_velocity(x0, torch.tensor(1.0))
    vs = [v0] + [_toy_velocity(x0 - c * v0, torch.tensor(sp.times[n])) for n, c in ((2, 0.2), (5, 0.5), (9, 0.9))]
    torch.testing.assert_close(_run_parallel(sp, x0), x0 - 0.1 * vs[0] - 0.3 * (vs[1] + vs[2] + vs[3]))
    # a first pass at several nodes starts from t * x_0
    z = ParallelSchedule("z", ((0, 5),), (), (-0.4, -0.6))
    want = x0 - 0.4 * v0 - 0.6 * _toy_velocity(x0 * z.times[5], torch.tensor(z.times[5]))
    torch.testing.assert_close(_run_parallel(z, x0), want)
    for bad in (dict(nodes=((0,), (3, 2)), paths=(((0.0,), (0.0,)),), final=(0.0,) * 3),  # not increasing
                dict(nodes=((0,), (10,)), paths=(((0.0,),),), final=(0.0, 0.0)),  # off the grid
                dict(nodes=((0,), (1,)), paths=(), final=(0.0, 0.0)),  # no path for pass 2
                dict(nodes=((0,), (1,)), paths=(((0.0, 1.0),),), final=(0.0, 0.0)),  # wrong path width
                dict(nodes=((0,),), paths=(), final=(0.0, 0.0))):  # wrong output width
        with pytest.raises(ValueError):
            ParallelSchedule("bad", **bad)


def test_parallel_fits_export(tmp_path, monkeypatch):
    from pi05_vllm import sampler

    monkeypatch.setattr(sampler, "FITS_FILE", tmp_path / "sampler_fits.json")
    monkeypatch.setattr(sampler, "PARALLEL_FITS_FILE", tmp_path / "parallel_fits.json")
    fit = {**sampler.picard(2).to_json(), "fit_rel_rms": 0.1, "passes": 2}
    assert sampler.export_parallel({"par2": fit}, {"source": "test"}) == ["par2"]
    got = sampler.get_schedule("par2")
    assert isinstance(got, sampler.ParallelSchedule) and got.name == "par2" and got.digest() == sampler.picard(2).digest()
    sampler.export_parallel({"par3": {**sampler.picard(3).to_json()}})
    assert sampler.get_schedule("par2") == got and sampler.get_schedule("par3").num_steps == 3  # earlier fits kept
    for name in ("fit3", "euler5", "picard2"):
        with pytest.raises(ValueError):
            sampler.export_parallel({name: fit})


def test_lossy_config():
    from pi05_vllm.lossy import LossyConfig

    base = LossyConfig()
    assert base.lossless and base.label() == "lossless" and LossyConfig.parse(None) == base == LossyConfig.parse("lossless")
    c = LossyConfig.parse("schedule=euler5,patches=letterbox,tokens=random:64")
    assert not c.lossless and c.label() == "schedule=euler5,patches=letterbox,tokens=random:64"
    assert c.digest() != base.digest() and c == LossyConfig.parse(c.label())
    assert base.patch_rows(16) == (0, 16) and c.patch_rows(16) == (3, 13)
    assert base.num_image_tokens(256, 2) == 512 and c.num_image_tokens(160, 2) == 64
    assert LossyConfig(tokens="camera0").num_image_tokens(160, 2) == 160
    for bad in ("patches=half", "tokens=top:3", "colour=red"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)
    with pytest.raises(ValueError):
        LossyConfig(tokens="random:400").num_image_tokens(160, 2)
    # digests name gate results: levers added later must leave the earlier configurations' digests unchanged
    assert base.digest() == "2ebc01e7b104" and LossyConfig(patches="letterbox").digest() == "b5d847a24ed8"
    d = LossyConfig.parse("patches=letterbox,depth=skip:3")
    assert d.skip_layers == 3 and base.skip_layers == 0 and d.digest() != LossyConfig(patches="letterbox").digest()
    assert LossyConfig.parse("depth=full") == base
    for bad in ("depth=skip:0", "depth=skip:13", "depth=drop:2"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def _original_ada_table(times, w_in, b_in, w_out, b_out, denses, width):
    """build_ada_table() as it was before step grids became switchable (scratch copy of its math)."""
    import torch
    import torch.nn.functional as F

    from pi05_vllm.flow import posemb_sincos

    t = torch.tensor(times, dtype=torch.float32)
    emb = posemb_sincos(t, width)
    cond = F.silu(F.linear(F.silu(F.linear(emb, w_in, b_in)), w_out, b_out))
    cond_bf16 = cond.to(dtype=torch.bfloat16)
    table = torch.zeros(len(times), len(denses), 3, width, dtype=torch.bfloat16)
    for j, (w, b) in enumerate(denses):
        mod = F.linear(cond_bf16, w.to(torch.bfloat16), b.to(torch.bfloat16))
        table[:, j] = mod.view(len(times), 3, width)
    return table


@needs_vllm
def test_ada_producers_reproduce_build_ada_table():
    import torch
    from torch import nn

    from pi05_vllm.expert import AdaProducers, AdaRMSDense
    from pi05_vllm.sampler import euler, grid

    torch.manual_seed(0)
    width = 64
    t_in, t_out = nn.Linear(width, width), nn.Linear(width, width)
    holders = []
    for _ in range(5):
        h = AdaRMSDense(width)
        h.dense.to(torch.bfloat16)
        holders.append(h)
    prod = AdaProducers.from_modules(width, t_in, t_out, holders)
    copy = lambda t: t.detach().clone()  # noqa: E731
    denses = [(copy(h.dense.weight), copy(h.dense.bias)) for h in holders]
    args = (copy(t_in.weight), copy(t_in.bias), copy(t_out.weight), copy(t_out.bias), denses, width)
    for sched in (euler(10), euler(3), grid([1.0, 0.55, 0.2], [0.0, 0.2, 0.1])):
        ours = prod.table(sched.times, torch.device("cpu"), torch.bfloat16)
        assert torch.equal(ours, _original_ada_table(sched.times, *args)), sched.name
    # The producers hold copies: the modules can be freed (or changed) after build_ada_table().
    with torch.no_grad():
        holders[0].dense.weight.zero_()
        t_in.weight.zero_()
    assert torch.equal(prod.table(euler(10).times, torch.device("cpu"), torch.bfloat16),
                       _original_ada_table(euler(10).times, *args))


@needs_vllm
def test_denoise_update_rule():
    import types

    import torch

    from pi05_vllm.expert import Pi05ActionExpert
    from pi05_vllm.sampler import euler, grid

    def fake(schedule):
        seen = []

        def step(x, s, positions, slot_offset):  # a deterministic bf16 velocity field
            seen.append((torch.sin(3.0 * x + 0.7 * s) * (1.0 + 0.1 * s)).to(torch.bfloat16))
            return seen[-1]

        return types.SimpleNamespace(schedule=schedule, prefetch_ctas=0, fused_norm=True, step=step, _prefetching=False,
                                     seen=seen)

    noise = torch.randn(15, 32, generator=torch.Generator().manual_seed(1))
    pos, off = torch.zeros(15, dtype=torch.int64), torch.zeros(1, dtype=torch.int32)
    for n in (10, 5, 3):
        f = fake(euler(n))
        ours = Pi05ActionExpert.denoise(f, noise, pos, off)
        x, dt = noise, -1.0 / n  # the loop as it was: x <- x + dt * v (bf16 product, fp32 sum)
        for s in range(n):
            x = x + dt * f.step(x, s, pos, off)
        assert ours.dtype == torch.float32 and torch.equal(ours, x), n
    # Fitted grid: x <- x + h_k (v_k + beta_k (v_k - v_{k-1})), checked in fp64 on the velocities the loop saw
    # (beta_k = 0 steps keep openpi's bf16-rounded product h * v).
    g = grid([1.0, 0.6, 0.25], [0.0, 0.4, -0.2])
    f = fake(g)
    ours = Pi05ActionExpert.denoise(f, noise, pos, off)
    x = noise.double()
    for s, v in enumerate(f.seen):
        h, b = g.steps[s], g.betas[s]
        x = x + (h * v).double() if b == 0.0 else x + h * (v.double() + b * (v.double() - f.seen[s - 1].double()))
    assert len(f.seen) == 3 and torch.allclose(ours.double(), x, atol=1e-5, rtol=0)


def test_letterbox_rows_are_padding_on_droid_frames():
    """The letterbox lever drops patch rows 0-2 and 13-15: every pixel there must be resize_with_pad padding (0)
    for DROID's 180x320 cameras, and the fast lane's 8-byte-word check must agree with a plain check."""
    from pi05_vllm.lossy import LETTERBOX_ROWS
    from pi05_vllm.openpi_compat import image_to_uint8
    from pi05_vllm.samples import client_side, droid_frames, droid_observation

    path = ROOT / "data/droid101_dev.npz"
    default_path = ROOT / "data/droid_frames.npz"
    if path.exists():
        frames = droid_frames(str(path))[:64]
    elif default_path.exists():
        frames = droid_frames()
    else:
        frames = [droid_observation(i) for i in (0, 2, 3)]
    r0, r1 = LETTERBOX_ROWS
    ps, size = 14, 224
    for fr in frames:
        obs = client_side(fr)
        for key in ("observation/exterior_image_1_left", "observation/wrist_image_left"):
            im = image_to_uint8(obs[key], size)
            assert not im[: r0 * ps].any() and not im[r1 * ps :].any(), key
            assert im[r0 * ps : r0 * ps + ps].any() and im[r1 * ps - ps : r1 * ps].any(), key  # content reaches rows 3, 12
            words = np.ascontiguousarray(im).reshape(-1).view(np.uint64)
            rw = size * 3 // 8
            assert not words[: r0 * ps * rw].any() and not words[r1 * ps * rw :].any()
    bad = np.zeros((size, size, 3), np.uint8)
    bad[5, 7, 1] = 1
    words = bad.reshape(-1).view(np.uint64)
    assert words[: r0 * ps * size * 3 // 8].any()


@needs_vllm
def test_sampler_calibration_harness():
    """scripts/calibrate_sampler.py: the closed-form last beta, and run_schedule == Pi05ActionExpert.denoise."""
    import sys
    import types

    import torch

    sys.path.insert(0, str(ROOT))
    from scripts.calibrate_sampler import Accum, run_schedule

    from pi05_vllm.expert import Pi05ActionExpert
    from pi05_vllm.sampler import euler, grid

    g = torch.Generator().manual_seed(3)
    acc = Accum(torch, torch.device("cpu"), ["k"])
    w = torch.ones(15, 32)
    norm = 0.0
    for _ in range(20):
        a, b = torch.randn(15, 32, generator=g), torch.randn(15, 32, generator=g)
        x_ref = a + 0.37 * b
        acc.add("k", w, x_ref, a, b)
        norm += float((x_ref**2).sum())
    loss, key, beta = acc.solve(norm)[0]
    assert key == "k" and abs(beta - 0.37) < 1e-6 and loss < 1e-10

    def velocity(x, t):
        return (torch.cos(2.0 * x - 1.3 * t) * (0.5 + t)).to(torch.bfloat16)

    runner = type("R", (), {"torch": torch, "__call__": lambda self, x, t: velocity(x, t)})()
    x0 = torch.randn(15, 32, generator=g)
    pos, off = torch.zeros(15, dtype=torch.int64), torch.zeros(1, dtype=torch.int32)
    for sched in (euler(10), euler(2), grid([1.0, 0.7, 0.3], [0.0, 0.25, -0.15]), grid([1.0, 0.45], [0.0, 0.0])):
        fake = types.SimpleNamespace(schedule=sched, prefetch_ctas=0, fused_norm=True, _prefetching=False,
                                     step=lambda x, s, p, o, sched=sched: velocity(x, sched.times[s]))
        assert torch.equal(run_schedule(runner, sched, x0), Pi05ActionExpert.denoise(fake, x0, pos, off)), sched.name


def test_perturbations_keep_letterbox_and_are_deterministic():
    from pi05_vllm.lossy import LETTERBOX_ROWS
    from pi05_vllm.perturb import CAMERA_KEYS, KINDS, perturb_observation
    from pi05_vllm.samples import client_side, droid_frames, droid_observation

    fr = droid_frames()[0] if (ROOT / "data/droid_frames.npz").exists() else droid_observation(0)
    r0, r1 = LETTERBOX_ROWS
    for kind in KINDS:
        a, b = perturb_observation(fr, kind, 7), perturb_observation(fr, kind, 7)
        for key in CAMERA_KEYS:
            assert a[key].dtype == np.uint8 and a[key].shape == fr[key].shape
            assert np.array_equal(a[key], b[key]), kind
            assert not np.array_equal(a[key], fr[key]), kind
            im = client_side(a)[key]
            assert not im[: r0 * 14].any() and not im[r1 * 14 :].any(), kind
    assert not np.array_equal(perturb_observation(fr, "noise", 1)[CAMERA_KEYS[0]],
                              perturb_observation(fr, "noise", 2)[CAMERA_KEYS[0]])


def test_r1_frame_set():
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.r1_sample import frame_set

    from pi05_vllm.perturb import KINDS

    path = ROOT / "data/droid101_test.npz"
    if not path.exists():
        pytest.skip("data/droid101_test.npz not fetched")
    items, frames, keys = frame_set(str(path), 512, 128)
    kinds = [k for _, k, _, _ in items]
    assert len(items) == 512 + 128 * len(KINDS) and kinds.count("clean") == 512
    eps = {ep for _, k, _, ep in items if k == "clean"}
    assert len(eps) >= 128
    for kind in KINDS:  # one frame per episode, 128 episodes, per perturbation
        sub = [(fi, ep) for _, k, fi, ep in items if k == kind]
        assert len(sub) == 128 and len({ep for _, ep in sub}) == 128
    again, _, _ = frame_set(str(path), 512, 128)
    a, b = items[600][0], again[600][0]
    assert np.array_equal(a["observation/wrist_image_left"], b["observation/wrist_image_left"])


def test_dist_gate_verdicts_on_synthetic_arrays(tmp_path):
    import argparse
    import contextlib
    import io
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.dist_gate import compare

    rng = np.random.default_rng(0)
    n_f, n_s = 48, 32
    episode = np.repeat(np.arange(12), 4)
    kind = np.asarray(["clean"] * 32 + ["blur"] * 16)
    frame = np.arange(n_f)
    centre = rng.normal(0, 1, (n_f, 1, 15, 8))
    scale = np.abs(rng.normal(0.3, 0.05, (1, 1, 1, 8)))

    def draw(shift=0.0, spread=1.0):
        x = centre + spread * scale * rng.normal(0, 1, (n_f, n_s, 15, 8)) + shift * scale
        x[..., 7] = (x[..., 7] > 0).astype(np.float64)  # a binary gripper command
        return x.astype(np.float32)

    def save(name, robot):
        path = tmp_path / f"{name}.npz"
        np.savez(path, robot=robot, episode=episode, kind=kind, frame=frame)
        return str(path)

    ref, null = save("ref", draw()), save("null", draw())
    ok, shifted, narrow = save("ok", draw()), save("shifted", draw(shift=0.3)), save("narrow", draw(spread=0.7))

    def verdict(cand):
        out = tmp_path / "rep.json"
        args = argparse.Namespace(ref=ref, cand=cand, null=null, paired=False, step_reduction=False,
                                  frames_file=None, reps=200, seed=0, out=str(out))
        with contextlib.redirect_stdout(io.StringIO()):
            compare(args)
        return json.loads(out.read_text())

    rep = verdict(ok)
    assert rep["verdict_subsets"] == ["clean", "perturbed"] and set(rep["subsets"]) == {"clean", "perturbed", "blur"}
    assert rep["subsets"]["clean"]["rows"]["mean_shift"]["pass"]
    rep_s = verdict(shifted)
    assert not rep_s["PASS"] and not rep_s["subsets"]["clean"]["rows"]["mean_shift"]["pass"]
    rep_n = verdict(narrow)
    assert not rep_n["PASS"] and not rep_n["subsets"]["clean"]["rows"]["spread_ratio"]["pass"]
    bad = tmp_path / "bad.npz"
    np.savez(bad, robot=draw(), episode=episode[::-1], kind=kind, frame=frame)
    with pytest.raises(SystemExit):
        verdict(str(bad))


# ------------------------------------------------------------------------------------- Phase 4 folds (fp64, real weights)
def _ckpt_tensors(keys):
    import json as _json

    import torch
    from safetensors import safe_open

    root = ROOT / "checkpoints/pi05_droid_vllm"
    index = _json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for k in keys:
        with safe_open(str(root / index[k]), "pt") as f:
            out[k] = f.get_tensor(k).to(torch.float64)
    return out


def _rms(h, w, eps=1e-6):
    import torch

    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)


def _rope(x, pos):
    import torch

    d = x.shape[-1]
    freq = 10_000.0 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = pos[:, None].double() * freq[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def _prefix_layer(h, sd, i, pos):
    import torch
    import torch.nn.functional as F

    p, t = f"prefix_lm.layers.{i}.", h.shape[0]
    x = _rms(h, sd[p + "input_layernorm.weight"])
    q = _rope((x @ sd[p + "self_attn.q_proj.weight"].T).view(t, 8, 256), pos)
    k = _rope((x @ sd[p + "self_attn.k_proj.weight"].T).view(t, 1, 256), pos)[:, 0]
    v = x @ sd[p + "self_attn.v_proj.weight"].T
    att = torch.softmax(torch.einsum("thd,sd->hts", q, k) / 16.0, dim=-1)
    h = h + torch.einsum("hts,sd->thd", att, v).reshape(t, -1) @ sd[p + "self_attn.o_proj.weight"].T
    x = _rms(h, sd[p + "post_attention_layernorm.weight"])
    up = x @ sd[p + "mlp.up_proj.weight"].T
    h = h + (F.gelu(x @ sd[p + "mlp.gate_proj.weight"].T, approximate="tanh") * up) @ sd[p + "mlp.down_proj.weight"].T
    return h, k, v


# ==============================================================================
# Section 3: Quantization Formats, Folding, Rotation, & GPTQ
# ==============================================================================


@needs_ckpt
def test_prefix_folds_and_rotation_are_exact():
    """Norm folding, GeGLU channel scaling and the Hadamard rotation leave every layer's K/V unchanged (fp64)."""
    import torch

    from pi05_vllm.quant_fold import (fold_prefix_norms, hadamard_signs, rotate_cols, rotate_prefix,
                                      scale_prefix_mlp)

    keys = ["prefix_lm.embed_tokens.weight", "multi_modal_projector.weight", "multi_modal_projector.bias"]
    for i in (0, 1):
        p = f"prefix_lm.layers.{i}."
        keys += [p + n for n in ("input_layernorm.weight", "post_attention_layernorm.weight",
                                 "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                 "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                                 "mlp.down_proj.weight")]
    sd = _ckpt_tensors(keys)
    ids = torch.tensor([2, 7071, 235292, 2507, 573, 24416, 575, 573, 7190, 235269])
    sd["prefix_lm.embed_tokens.weight"] = sd["prefix_lm.embed_tokens.weight"][ids]  # only the rows used
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(12, 1152, generator=g, dtype=torch.float64)  # stand-in SigLIP features (post-norm)
    pos = torch.cat([torch.arange(12), 512 + torch.arange(len(ids))])

    def run(m):
        h = torch.cat([feats @ m["multi_modal_projector.weight"].T + m["multi_modal_projector.bias"],
                       m["prefix_lm.embed_tokens.weight"] * 2048**0.5])
        kv = []
        for i in (0, 1):
            h, k, v = _prefix_layer(h, m, i, pos)
            kv += [k, v]
        return h, kv

    def same(a, b):
        return all(torch.allclose(x, y, rtol=1e-9, atol=1e-9 * float(y.abs().max())) for x, y in zip(a, b))

    h_ref, kv_ref = run(sd)
    folded = fold_prefix_norms(sd, torch.float64)
    assert float(folded["prefix_lm.layers.0.input_layernorm.weight"].abs().max()) == 0.0
    assert same(run(folded)[1], kv_ref)
    scales = {i: torch.exp(torch.empty(16384, dtype=torch.float64).uniform_(-1.5, 1.5, generator=g)) for i in (0, 1)}
    scaled = scale_prefix_mlp(folded, scales, torch.float64)
    assert same(run(scaled)[1], kv_ref)
    rotated = rotate_prefix(scaled, seed=3, dtype=torch.float64, embed_rows=torch.arange(len(ids)))
    h_rot, kv_rot = run(rotated)
    assert same(kv_rot, kv_ref)
    assert torch.allclose(h_rot, rotate_cols(h_ref.T, hadamard_signs(2048, 3)).T, rtol=1e-9, atol=1e-8)
    # The rotation spreads the residual stream's outlier channels (what low-bit activations need).
    assert float(h_rot.abs().max() / h_rot.std()) < float(h_ref.abs().max() / h_ref.std())


@needs_ckpt
def test_siglip_norm_folding_is_exact():
    import torch
    import torch.nn.functional as F

    from pi05_vllm.quant_fold import fold_siglip_norms

    p = "vision_tower.vision_model.encoder.layers.0."
    keys = [p + n for n in ("layer_norm1.weight", "layer_norm1.bias", "layer_norm2.weight", "layer_norm2.bias",
                            "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias")]
    keys += [f"{p}self_attn.{n}.{t}" for n in ("q_proj", "k_proj", "v_proj", "out_proj") for t in ("weight", "bias")]
    keys += ["vision_tower.vision_model.post_layernorm.weight", "vision_tower.vision_model.post_layernorm.bias",
             "multi_modal_projector.weight", "multi_modal_projector.bias"]
    sd = _ckpt_tensors(keys)
    x0 = torch.randn(20, 1152, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 3.0

    def ln(x, name, m):
        return F.layer_norm(x, (1152,), m[name + ".weight"], m[name + ".bias"], eps=1e-6)

    def lin(x, name, m):
        return x @ m[name + ".weight"].T + m[name + ".bias"]

    def run(m):
        y = ln(x0, p + "layer_norm1", m)
        q, k, v = (lin(y, f"{p}self_attn.{n}", m).view(20, 16, 72) for n in ("q_proj", "k_proj", "v_proj"))
        att = torch.softmax(torch.einsum("thd,shd->hts", q, k) / 72**0.5, dim=-1)
        h = x0 + lin(torch.einsum("hts,shd->thd", att, v).reshape(20, -1), f"{p}self_attn.out_proj", m)
        h = h + lin(F.gelu(lin(ln(h, p + "layer_norm2", m), p + "mlp.fc1", m), approximate="tanh"), p + "mlp.fc2", m)
        return lin(ln(h, "vision_tower.vision_model.post_layernorm", m), "multi_modal_projector", m)

    ref = run(sd)
    out = run(fold_siglip_norms(sd, torch.float64))
    assert torch.allclose(out, ref, rtol=1e-9, atol=1e-9 * float(ref.abs().max()))


def test_quant_formats_and_gptq():
    import torch

    from pi05_vllm.quant_formats import (FORMATS, act_fake_quant, decode, encode, fake_quant, gptq, round_e2m1, rtn,
                                         weighted_error)

    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert torch.equal(round_e2m1(grid), grid) and torch.equal(round_e2m1(-grid), -grid)
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, 100.0])
    assert torch.equal(round_e2m1(ties), torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0]))
    g = torch.Generator().manual_seed(0)
    w = torch.randn(256, 512, generator=g)
    expect = {"fp8_channel": (0.01, 0.05), "mxfp8": (0.01, 0.05), "int8_channel": (0.004, 0.025),
              "nvfp4": (0.05, 0.16), "mxfp4": (0.06, 0.2), "int4_g128": (0.05, 0.16), "lin4": (0.03, 0.16)}
    for fmt in FORMATS:
        codes, scales = encode(w, fmt)
        q = decode(codes, scales, fmt, dtype=torch.float32)
        assert torch.equal(q, fake_quant(w, fmt))
        assert codes.dtype in (torch.int8, torch.uint8) and codes.shape == w.shape
        rel = float((q - w).norm() / w.norm())
        lo, hi = expect[fmt]
        assert lo < rel < hi, (fmt, rel)
        assert torch.equal(fake_quant(torch.zeros_like(w), fmt), torch.zeros_like(w))
        # bf16 decode is one rounding of the fp32 product
        assert torch.equal(decode(codes, scales, fmt), q.to(torch.bfloat16))
    # Bias correction: the mean output error vanishes for inputs with mean mu.
    mu = torch.randn(512, generator=g)
    codes, scales, b = rtn(w, "nvfp4", mean_input=mu, bias=torch.zeros(256))
    assert torch.allclose(w @ mu, decode(codes, scales, "nvfp4", torch.float32) @ mu + b, atol=1e-3)
    assert rtn(w, "nvfp4", mean_input=mu)[2] is None  # bias-free layers get no correction
    # GPTQ beats round-to-nearest on correlated inputs (Hessian-weighted error); its codes decode exactly.
    mix = torch.randn(512, 512, generator=g) / 512**0.5 + torch.eye(512)
    x = torch.randn(4096, 512, generator=g) @ mix * torch.linspace(0.2, 3.0, 512)
    h = x.T @ x / x.shape[0]
    for fmt in ("nvfp4", "int4_g128", "mxfp8", "fp8_channel", "int8_channel"):
        e_rtn = weighted_error(w, fake_quant(w, fmt), h)
        codes, scales = gptq(w, h, fmt)
        e_gptq = weighted_error(w, decode(codes, scales, fmt, torch.float32), h)
        assert e_gptq < 0.8 * e_rtn, (fmt, e_gptq / e_rtn)
    # Activation fake quant: per-token fp8, int8, and nvfp4 blocks, relative error in the expected ranges.
    a = torch.randn(64, 512, generator=g).to(torch.bfloat16)
    for fmt, lo, hi in (("fp8_token", 0.005, 0.05), ("int8_token", 0.002, 0.03), ("nvfp4", 0.005, 0.16)):
        r = float((act_fake_quant(a, fmt).float() - a.float()).norm() / a.float().norm())
        assert lo < r < hi, (fmt, r)


def test_joint_position_codec_matches_openpi_transforms(codec):
    """delta_action_dims=7 (pi05_droid_jointpos_polaris): openpi's output chain is Unnormalize (of actions and of the
    normalized input state) -> AbsoluteActions(make_bool_mask(7, -1)) -> DroidOutputs ([..., :8])."""
    import copy

    from pi05_vllm.openpi_compat import DroidObservation

    rng = np.random.default_rng(0)
    obs = DroidObservation(exterior_image=np.zeros((224, 224, 3), np.uint8), wrist_image=np.zeros((224, 224, 3), np.uint8),
                           joint_position=rng.uniform(-2, 2, 7), gripper_position=np.array([0.3]), prompt="x")
    model_actions = rng.uniform(-1, 1, (15, 32)).astype(np.float32)
    velocity = codec.actions(model_actions)  # pi05_droid: unchanged path
    assert codec.delta_action_dims == 0 and velocity.shape == (15, 8)

    jp = copy.copy(codec)
    jp.delta_action_dims = 7
    with pytest.raises(ValueError):
        jp.actions(model_actions)
    out = jp.actions(model_actions, obs)
    st, ac = codec.norm_stats["state"], codec.norm_stats["actions"]
    padded = np.zeros(32)  # openpi: outputs["state"] = the normalized input state, padded to action_dim
    padded[:8] = st.normalize(obs.state())
    state_rt = st.unnormalize(padded)[:8]
    expect = np.array(ac.unnormalize(model_actions), dtype=np.float64)  # float32 model output, as openpi's
    expect[..., :7] += state_rt[:7]  # AbsoluteActions: mask True for 7 dims, False for the gripper
    np.testing.assert_allclose(out, expect[..., :8], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out[:, 7], velocity[:, 7], rtol=0, atol=1e-12)  # gripper stays absolute
    assert np.abs(state_rt - obs.state()).max() < 1e-9  # the round trip is (nearly) the raw state
    batched = jp.actions(np.stack([model_actions] * 3), obs)  # [S, H, 32] (r1_sample arrays)
    np.testing.assert_allclose(batched[1], out, rtol=0, atol=0)


def test_ni_analysis_on_synthetic_arms(tmp_path):
    """Paired non-inferiority: an equal arm passes, an arm 0.15 worse in progress fails, the A/A pilot sizes n."""
    import sys

    sys.path.insert(0, str(ROOT / "bench"))
    import ni_analysis

    rng = np.random.default_rng(0)
    envs = [f"E{i}" for i in range(6)]

    def arm(shift, noise_seed):
        r = np.random.default_rng(noise_seed)
        recs = {}
        for e_i, e in enumerate(envs):
            base = rng_base[e_i]
            for ep in range(100):
                prog = float(np.clip(base[ep] + shift + r.normal(0, 0.15), 0, 1))
                recs[(e, ep, None)] = {"environment": e, "episode": ep, "progress": prog, "success": prog > 0.8}
        return recs

    rng_base = [rng.uniform(0.2, 0.9, 100) for _ in envs]
    ref, same, worse = arm(0.0, 1), arm(0.0, 2), arm(-0.15, 3)
    ok = ni_analysis.compare(ref, same, reps=2000)
    bad = ni_analysis.compare(ref, worse, reps=2000)
    assert ok["pairs"] == 600 and ok["endpoints"]["progress"]["pass"]
    assert not bad["endpoints"]["progress"]["pass"] and not bad["pass"] and bad["futility_stop"]
    assert abs(bad["endpoints"]["progress"]["estimate"] + 0.15) < 0.03
    pil = ni_analysis.pilot(ref, same)
    n = pil["endpoints"]["progress"]["pairs_per_environment_needed"]
    # Difference SD ~ 0.15 * sqrt(2) (clipping lowers it): n ~ (1.645 + 1.282)^2 * 0.045 / (6 * 0.0025) ~ 26.
    assert 10 <= n <= 30, n
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ref.values()))
    assert len(ni_analysis.load(path)) == 600


@needs_ckpt
def test_transform_tensors_fused_names_are_exact(monkeypatch):
    """quant_apply.transform_tensors (per layer, model parameter names with fused qkv / gate_up) leaves a two-layer
    prefix's K/V and a SigLIP layer + projector exact in fp64 (projector output rotated, as the residual stream)."""
    import torch
    import torch.nn.functional as F

    from pi05_vllm import quant_apply
    from pi05_vllm.quant_fold import hadamard_signs, rotate_cols, rotate_rows

    reader = quant_apply.CheckpointReader(CKPT)
    ids = torch.tensor([2, 7071, 235292, 2507, 573, 24416])
    signs = hadamard_signs(2048, 0)
    monkeypatch.setattr(quant_apply, "_rotate_embedding",
                        lambda r, s: rotate_rows(r.get("prefix_lm.embed_tokens.weight")[ids], s))
    new = dict(quant_apply.transform_tensors(reader, quant_apply.FOLD_ROTATE, num_text_layers=2, num_vit_layers=1))
    assert "prefix_lm.layers.0.mlp.gate_up_proj.weight" in new and "prefix_lm.layers.1.mlp.gate_up_proj.weight" not in new
    assert float(new["prefix_lm.layers.0.input_layernorm.weight"].abs().max()) == 0.0

    def orig(name):
        if name == "prefix_lm.embed_tokens.weight":
            return reader.get(name)[ids]
        return quant_apply.fused_checkpoint_tensor(reader, name, torch.float64)

    def get(m, name):
        return m[name] if name in m else orig(name)

    feats = torch.randn(8, 1152, generator=torch.Generator().manual_seed(2), dtype=torch.float64) * 2.0
    pos = torch.cat([torch.arange(8), 512 + torch.arange(len(ids))])

    def prefix_kv(m):
        vt = "vision_tower.vision_model."  # the folded post-layernorm (identity affine) precedes the projector
        y = F.layer_norm(feats, (1152,), get(m, vt + "post_layernorm.weight"), get(m, vt + "post_layernorm.bias"), 1e-6)
        h = torch.cat([y @ get(m, "multi_modal_projector.weight").T + get(m, "multi_modal_projector.bias"),
                       get(m, "prefix_lm.embed_tokens.weight") * 2048**0.5])
        kv = []
        for i in (0, 1):
            p = f"prefix_lm.layers.{i}."
            x = _rms(h, get(m, p + "input_layernorm.weight"))
            qkv = x @ get(m, p + "self_attn.qkv_proj.weight").T
            q = _rope(qkv[:, :2048].reshape(-1, 8, 256), pos)
            k = _rope(qkv[:, 2048:2304].reshape(-1, 1, 256), pos)[:, 0]
            v = qkv[:, 2304:]
            kv += [k, v]
            if i == 1:
                break
            att = torch.softmax(torch.einsum("thd,sd->hts", q, k) / 16.0, dim=-1)
            h = h + torch.einsum("hts,sd->thd", att, v).reshape(len(h), -1) @ get(m, p + "self_attn.o_proj.weight").T
            x = _rms(h, get(m, p + "post_attention_layernorm.weight"))
            gu = x @ get(m, p + "mlp.gate_up_proj.weight").T
            h = h + (F.gelu(gu[:, :16384], approximate="tanh") * gu[:, 16384:]) @ get(m, p + "mlp.down_proj.weight").T
        return kv

    for a, b in zip(prefix_kv(new), prefix_kv({})):
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-9 * float(b.abs().max()))

    vt = "vision_tower.vision_model."
    p = vt + "encoder.layers.0."

    def siglip(m):
        def ln(x, n):
            return F.layer_norm(x, (1152,), get(m, n + ".weight"), get(m, n + ".bias"), eps=1e-6)

        y = ln(feats, p + "layer_norm1")
        qkv = y @ get(m, p + "self_attn.qkv_proj.weight").T + get(m, p + "self_attn.qkv_proj.bias")
        q, k, v = (qkv[:, j * 1152 : (j + 1) * 1152].reshape(-1, 16, 72) for j in range(3))
        att = torch.softmax(torch.einsum("thd,shd->hts", q, k) / 72**0.5, dim=-1)
        o = torch.einsum("hts,shd->thd", att, v).reshape(len(feats), -1)
        h = feats + o @ get(m, p + "self_attn.out_proj.weight").T + get(m, p + "self_attn.out_proj.bias")
        z = F.gelu(ln(h, p + "layer_norm2") @ get(m, p + "mlp.fc1.weight").T + get(m, p + "mlp.fc1.bias"),
                   approximate="tanh")
        h = h + z @ get(m, p + "mlp.fc2.weight").T + get(m, p + "mlp.fc2.bias")
        return ln(h, vt + "post_layernorm") @ get(m, "multi_modal_projector.weight").T + get(m, "multi_modal_projector.bias")

    ref = siglip({})
    assert torch.allclose(siglip(new), rotate_cols(ref.T, signs).T, rtol=1e-9, atol=1e-9 * float(ref.abs().max()))


def test_apply_tensors_and_restore():
    import types

    import torch
    from torch import nn

    from pi05_vllm.quant_apply import active_weights, apply_tensors, restore

    torch.manual_seed(0)
    model = nn.Module()
    model.prefix_lm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(32, 64, bias=False)
    model.prefix_lm.layers = nn.ModuleList([layer])
    model.embed = nn.Embedding(12, 32)  # padded rows: the artifact may cover fewer
    model.config = types.SimpleNamespace(text_config=types.SimpleNamespace(num_hidden_layers=2),
                                         vision_config=types.SimpleNamespace(num_hidden_layers=0),
                                         action_expert_config=types.SimpleNamespace(num_hidden_layers=0))
    refreshed = []
    model._pi05_fastpaths = [types.SimpleNamespace(refresh_weight_caches=lambda: refreshed.append(1))]
    w0, e0 = layer.mlp.gate_up_proj.weight.detach().clone(), model.embed.weight.detach().clone()
    x = torch.randn(4, 32)
    y0 = layer.mlp.gate_up_proj(x).detach()
    new_w, new_e = torch.randn(64, 32), torch.randn(10, 32)
    apply_tensors(model, "a", {"prefix_lm.layers.0.mlp.gate_up_proj.weight": new_w, "embed.weight": new_e},
                  act={"prefix_mlp_in": "fp8_token"})
    assert active_weights(model) == "a" and refreshed
    assert torch.equal(layer.mlp.gate_up_proj.weight, new_w)
    assert torch.equal(model.embed.weight[:10], new_e) and torch.equal(model.embed.weight[10:], e0[10:])
    from pi05_vllm.quant_formats import act_fake_quant

    assert torch.allclose(layer.mlp.gate_up_proj(x), act_fake_quant(x, "fp8_token") @ new_w.T)
    apply_tensors(model, "b", {"embed.weight": new_e * 2})  # switching restores first: gate_up back to w0
    assert torch.equal(layer.mlp.gate_up_proj.weight, w0) and torch.equal(model.embed.weight[:10], new_e * 2)
    assert torch.allclose(layer.mlp.gate_up_proj(x), y0)  # no hook left
    restore(model)
    assert active_weights(model) == "bf16"
    assert torch.equal(layer.mlp.gate_up_proj.weight, w0) and torch.equal(model.embed.weight, e0)
    with pytest.raises(KeyError):
        apply_tensors(model, "c", {"nope.weight": new_w})


@needs_ckpt
def test_quant_artifact_round_trip(tmp_path, monkeypatch):
    """save_artifact -> artifact_tensors decodes exactly what was quantised; shared codes are hard-linked; activate
    swaps the decoded weights in and bf16 restores the originals."""
    import os
    import types

    import torch
    from torch import nn

    from pi05_vllm import quant_apply as qa
    from pi05_vllm.quant_formats import decode, encode

    monkeypatch.setattr(qa, "QUANT_DIR", tmp_path)
    pname = "prefix_lm.layers.0.mlp.gate_up_proj.weight"
    w = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    codes, scales = encode(w, "nvfp4")
    tensors = {pname: {"codes": codes, "scales": scales, "format": "nvfp4", "method": "rtn", "class": "prefix_mlp_in"}}
    recipe = {"transforms": {}, "weights": {"prefix_mlp_in": ["nvfp4", "rtn"]}, "act": {}}
    m1 = qa.save_artifact("t1", recipe, str(CKPT), tensors, {"note": 1})
    m2 = qa.save_artifact("t2", {**recipe, "act": {"prefix_mlp_in": "nvfp4"}}, str(CKPT), tensors, {},
                          same_codes_as="t1")
    assert m1["digest"] != m2["digest"] and qa.artifact_digest("t1") == m1["digest"]
    assert os.stat(qa.artifact_paths("t1")[1]).st_ino == os.stat(qa.artifact_paths("t2")[1]).st_ino
    cfg = types.SimpleNamespace(text_config=types.SimpleNamespace(num_hidden_layers=2),
                                vision_config=types.SimpleNamespace(num_hidden_layers=0),
                                action_expert_config=types.SimpleNamespace(num_hidden_layers=0))
    meta, out = qa.artifact_tensors("t2", cfg)
    assert torch.equal(out[pname], decode(codes, scales, "nvfp4")) and meta["recipe"]["act"]

    model = nn.Module()
    model.prefix_lm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(32, 64, bias=False).to(torch.bfloat16)
    model.prefix_lm.layers = nn.ModuleList([layer])
    model.config = cfg
    guard = qa.CheckpointReader(CKPT).get(qa.GUARD_PARAM, torch.float32).to(torch.bfloat16)  # checkpoint guard
    model.expert = nn.Module()
    model.expert.action_out_proj = nn.Linear(guard.shape[1], guard.shape[0], dtype=torch.bfloat16)
    model.expert.action_out_proj.weight.data.copy_(guard)
    w0 = layer.mlp.gate_up_proj.weight.detach().clone()
    qa.activate(model, "t2")
    assert torch.equal(layer.mlp.gate_up_proj.weight, decode(codes, scales, "nvfp4"))
    assert len(qa._state(model)["hooks"]) == 1
    qa.activate(model, "bf16")
    assert torch.equal(layer.mlp.gate_up_proj.weight, w0) and not qa._state(model)["hooks"]
    with pytest.raises(FileNotFoundError):
        qa.activate(model, "missing")


# ==============================================================================
# Section 4: Token/Patch Selectors, Kernel Operands, Add-Ons, & Teacher Caches
# ==============================================================================


def test_token_selectors():
    import torch

    from pi05_vllm import token_select as ts
    from pi05_vllm.lossy import LossyConfig

    for k in range(1, 161):
        idx = ts.stride_indices(10, 16, k)
        assert len(idx) == k == len(set(idx)) and idx == sorted(idx) and 0 <= idx[0] and idx[-1] < 160
    rows_hit = {i // 16 for i in ts.stride_indices(10, 16, 40)}
    assert len(rows_hit) >= 4  # spread over the grid, not one band
    assert ts.quotas(128, 75, 2, 160) == [96, 32] and ts.quotas(64, 50, 2, 160) == [32, 32]
    with pytest.raises(ValueError):
        ts.quotas(320, 75, 2, 160)
    assert ts.parse("coverage:128:25") == ("coverage", 128, 25) and ts.parse("pool2") == ("pool2", None, 50)

    feats = torch.randn(2 * 10 * 16, 8, generator=torch.Generator().manual_seed(0))
    pooled = ts.pool2(feats, 2, 10, 16)
    tl = ts.static_selection("pool2", None, 50, 2, 10, 16)
    assert pooled.shape == (80, 8) and len(tl) == 80
    manual = feats.view(2, 10, 16, 8)[1, 2:4, 6:8].mean(dim=(0, 1))
    j = tl.index(1 * 160 + 2 * 16 + 6)
    assert torch.allclose(pooled[j], manual, atol=1e-6)

    # Greedy facility location against a plain Python reference.
    g = torch.Generator().manual_seed(1)
    sim = torch.rand(30, 30, generator=g)
    sim = (sim + sim.T) / 2

    def ref(sim, k):
        cur, chosen = torch.zeros(30), []
        for _ in range(k):
            gains = [float((sim[i] - cur).clamp(min=0).sum()) if i not in chosen else -1.0 for i in range(30)]
            i = max(range(30), key=lambda t: (gains[t], -t))
            chosen.append(i)
            cur = torch.maximum(cur, sim[i])
        return sorted(chosen)

    assert ts.coverage_greedy(sim, 7).tolist() == ref(sim, 7)
    kern = ts.spatial_kernel(10, 16, 2.0)
    sel = ts.coverage_select(feats, 2, 160, [24, 8], kern)
    assert sel.tolist() == sorted(sel.tolist()) and (sel < 160).sum() == 24 and (sel >= 160).sum() == 8

    lb = LossyConfig.parse("patches=letterbox,tokens=pool2")
    assert lb.num_image_tokens(160, 2, 16) == 80 and LossyConfig.parse("tokens=pool2").num_image_tokens(256, 2) == 128
    assert LossyConfig.parse("tokens=coverage:128:75").num_image_tokens(160, 2) == 128
    with pytest.raises(ValueError):
        LossyConfig.parse("tokens=coverage:300:90").num_image_tokens(160, 2)
    with pytest.raises(ValueError):
        LossyConfig.parse("tokens=topk:5")


def test_patch_selectors():
    import numpy as np
    import torch

    from pi05_vllm import token_select as ts
    from pi05_vllm.lossy import LossyConfig

    rng = np.random.default_rng(0)
    pix = np.zeros((2, 224, 224, 3), np.uint8)
    pix[:, 42:182] = 128  # flat content rows (patch rows 3..12)
    hot = [(5, 7), (9, 2), (12, 15), (3, 0)]  # textured patches (content row, col) of camera 1
    for r, c in hot:
        pix[1, r * 14 : (r + 1) * 14, c * 14 : (c + 1) * 14] = rng.integers(0, 255, (14, 14, 3))
    idx = ts.patch_contrast_topk(torch.from_numpy(pix), (3, 13), 14, 4)
    want = sorted((r - 3) * 16 + c for r, c in hot)
    assert idx.shape == (2, 4) and idx[1].tolist() == want
    assert idx[0].tolist() == sorted(idx[0].tolist())

    rc = torch.tensor([[0, 0], [0, 1], [3, 4]])
    k = ts.spatial_kernel_at(rc, 2.0)
    assert torch.allclose(k, ts.spatial_kernel(4, 5, 2.0)[[0, 1, 19]][:, [0, 1, 19]], atol=1e-6)
    kk = ts.spatial_kernel_at(torch.stack([rc, rc + 1]), 2.0)
    assert kk.shape == (2, 3, 3) and torch.allclose(kk[0], kk[1])

    cfg = LossyConfig.parse("patches=contrast:96,tokens=coverage:128")
    assert cfg.patch_rows(16) == (3, 13) and cfg.patch_selector(16) == ("contrast", 96)
    assert cfg.num_image_tokens(96, 2) == 128 and cfg.digest() != LossyConfig.parse("patches=letterbox").digest()
    assert LossyConfig.parse("patches=stride:64").patch_selector(16) == ("stride", 64)
    assert LossyConfig().patch_selector(16) is None and LossyConfig.parse("patches=letterbox").patch_selector(16) is None
    with pytest.raises(ValueError):
        LossyConfig.parse("patches=stride:200").patch_selector(16)
    for bad in ("patches=contrast:64,tokens=pool2", "patches=stride:64,tokens=stride:32", "patches=topk:3"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def test_quant_linear_operands():
    import torch

    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.quant_formats import block_scales, encode, gptq, nvfp4_global_scale

    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 96, generator=g) * 0.05
    codes, scales = encode(w, "nvfp4")
    packed = ql.pack_e2m1(codes)
    assert packed.shape == (64, 48) and packed.dtype == torch.uint8
    assert torch.equal(ql.unpack_e2m1(packed), codes)
    assert int(packed[0, 0]) & 0xF == int(ql.e2m1_nibbles(codes[:, :1])[0, 0])  # element 0 in the low nibble
    gs = float(nvfp4_global_scale(w))
    e = ql.nvfp4_block_codes(scales, gs)
    assert e.dtype == torch.float8_e4m3fn and torch.equal(e.float() * torch.tensor(gs), scales)
    with pytest.raises(ValueError):
        ql.nvfp4_block_codes(scales, gs * 1.01)
    # GPTQ scales come from fp64 compensated weights: the same recovery holds.
    h = torch.randn(96, 96, generator=g, dtype=torch.float64)
    c2, s2 = gptq(w, h @ h.T / 96, "nvfp4", block=32)
    assert torch.equal(ql.nvfp4_block_codes(s2, float(nvfp4_global_scale(w))).float() * float(nvfp4_global_scale(w)),
                       s2)
    assert torch.equal(block_scales(w, "nvfp4"), scales)
    # The swizzle is vLLM's swizzle_blockscale (written out for CPU).
    sc = torch.arange(200 * 6, dtype=torch.float32).reshape(200, 6)
    sw = ql.swizzle_128x4(sc)
    padded = torch.zeros(256, 8)
    padded[:200, :6] = sc
    ref = padded.reshape(1, 2, 4, 32, 2, 4).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(256, 8)
    assert torch.equal(sw, ref)


def test_installed_kernels_routing(tmp_path, monkeypatch):
    import types

    import torch
    from torch import nn

    from pi05_vllm import quant_apply as qa
    from pi05_vllm.ops import quant_linear as ql
    from pi05_vllm.quant_formats import encode

    class Unquantized:
        def apply(self, layer, x, bias=None):
            return torch.nn.functional.linear(x, layer.weight, bias)

    class Linear(nn.Module):  # vLLM's linear layers call self.quant_method.apply(self, x, bias)
        def __init__(self, n, k):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n, k) * 0.05)
            self.bias = None
            self.quant_method = Unquantized()

        def forward(self, x):
            return self.quant_method.apply(self, x, self.bias)

    monkeypatch.setattr(qa, "QUANT_DIR", tmp_path)
    model = nn.Module()
    model.prefix_lm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = Linear(32, 16)
    model.prefix_lm.layers = nn.ModuleList([layer])
    model.config = types.SimpleNamespace(text_config=types.SimpleNamespace(num_hidden_layers=2),
                                         vision_config=types.SimpleNamespace(num_hidden_layers=0),
                                         action_expert_config=types.SimpleNamespace(num_hidden_layers=0))
    pname = "prefix_lm.layers.0.mlp.gate_up_proj.weight"
    codes, scales = encode(layer.mlp.gate_up_proj.weight.detach(), "fp8_channel")
    t = {pname: {"codes": codes, "scales": scales, "format": "fp8_channel", "method": "rtn", "class": "prefix_mlp_in"}}
    qa.save_artifact("wonly", {"transforms": {}, "weights": {"prefix_mlp_in": ["fp8_channel", "rtn"]}, "act": {}},
                     "ckpt", t, {})
    qa.save_artifact("w8a8", {"transforms": {}, "weights": {"prefix_mlp_in": ["fp8_channel", "rtn"]},
                              "act": {"prefix_mlp_in": "fp8_token"}}, "ckpt", t, {}, same_codes_as="wonly")
    with pytest.raises(ValueError, match="screen that recipe"):
        qa.kernel_ops(model, "wonly", "vllm")

    calls = []

    class FakeOp:
        def __init__(self, codes, scales, device):
            self.codes = codes

        def __call__(self, x, bias=None):
            calls.append(x.clone())
            return torch.zeros(x.shape[0], 32)

    monkeypatch.setitem(ql.PROVIDERS, ("vllm", "fp8_channel"), FakeOp)
    ops = qa.kernel_ops(model, "w8a8", "vllm")
    assert list(ops) == ["prefix_lm.layers.0.mlp.gate_up_proj"] and qa.kernel_ops(model, "w8a8", "vllm") is ops
    hooked = []
    h = layer.mlp.gate_up_proj.register_forward_pre_hook(qa._act_hook("fp8_token"))
    layer.mlp.gate_up_proj.register_forward_pre_hook(lambda m, a: hooked.append(a[0].clone()))
    x = torch.randn(3, 16)
    with qa.installed_kernels(model, ops):
        assert torch.equal(layer.mlp.gate_up_proj(x), torch.zeros(3, 32))
    assert torch.equal(calls[0], x) and torch.equal(hooked[0], x)  # the fake-quant hook stood aside
    y = layer.mlp.gate_up_proj(x)  # restored: bf16 path with the fake-quant hook active again
    assert isinstance(layer.mlp.gate_up_proj.quant_method, Unquantized) and not torch.equal(hooked[1], x)
    assert y.shape == (3, 32) and len(calls) == 1
    h.remove()


def test_skinny_weight_packing():
    import torch

    from pi05_vllm.ops.quant_linear import SkinnyWeight, pack_int4
    from pi05_vllm.quant_formats import decode, encode

    g = torch.Generator().manual_seed(0)
    w = torch.randn(32, 256, generator=g) * 0.05
    codes, scales = encode(w, "int4_g128")
    packed = pack_int4(codes)
    lo = ((packed.to(torch.int16) & 0xF) ^ 8) - 8
    hi = ((packed.to(torch.int16) >> 4) ^ 8) - 8
    assert torch.equal(torch.stack([lo, hi], -1).reshape(32, 256).to(torch.int8), codes)
    sw = SkinnyWeight.from_codes(codes, scales, "int4_g128", "cpu")
    assert sw.data.shape == (32, 128) and sw.scales.shape == (32, 2) and sw.wfmt == 2 and sw.k == 256
    c8, s8 = encode(w, "fp8_channel")
    s8w = SkinnyWeight.from_codes(c8, s8, "fp8_channel", "cpu")
    assert s8w.data.dtype == torch.float8_e4m3fn and s8w.scales.shape == (32,) and s8w.wfmt == 1
    # the kernel's tile decode, bf16(fp32(code) * scale), is decode()
    ref = decode(c8, s8, "fp8_channel", torch.bfloat16)
    assert torch.equal((s8w.data.float() * s8w.scales[:, None]).to(torch.bfloat16), ref)
    with pytest.raises(ValueError):
        SkinnyWeight.from_codes(codes, scales, "nvfp4", "cpu")


def _run_prefix_layers(monkeypatch, n_layers=6, skip=0, fp8_ops=False, fp8_qkv=False, depth=None):
    """Pi05FastPath._prefix_layers on stand-ins that log their calls (kernels replaced by recording fakes)."""
    import types

    import torch

    import pi05_vllm.fastpath as fp
    from pi05_vllm.lossy import LossyConfig

    log = []

    def norm(tag):
        def f(x, residual, w32, eps, pdl=False):
            log.append((tag, int(w32[0]), "add" if residual is not None else "noadd"))
            if residual is not None:
                residual.add_(x)
            return (x if residual is None else residual).clone()
        return f

    monkeypatch.setattr(fp, "add_rmsnorm", norm("norm"))
    monkeypatch.setattr(fp, "add_rmsnorm_fp8", lambda *a, **k: (norm("norm_fp8")(*a, **k), torch.ones(1)))
    monkeypatch.setattr(fp, "gelu_mul", lambda x, pdl=False: (log.append(("gelu",)), x)[1])
    monkeypatch.setattr(fp, "gelu_mul_fp8", lambda x, pdl=False: (log.append(("gelu_fp8",)), (x, torch.ones(1)))[1])
    monkeypatch.setattr(fp, "rope_stash", lambda qkv, pos, c, s, key, i, *a, **k: (log.append(("kv", i)), (qkv, None))[1])
    monkeypatch.setattr(fp, "get_stash", lambda key: [None] * n_layers)

    def linear(name, i):
        return _Lin(name, i, log)

    class Op:
        prequant = "fp8_token"

        def __init__(self, name, i):
            self.name, self.i = name, i

        def gemm_q(self, xq, xs):
            log.append((self.name + "_q", self.i))
            return xq

    layers = []
    for i in range(n_layers):
        mlp = types.SimpleNamespace(gate_up_proj=linear("gate_up", i), down_proj=linear("down", i))
        if fp8_ops:
            mlp.gate_up_proj._pi05_kernel = Op("gate_up", i)
            mlp.down_proj._pi05_kernel = Op("down", i)
        attn = types.SimpleNamespace(qkv_proj=linear("qkv", i), o_proj=linear("o", i))
        if fp8_qkv:
            attn.qkv_proj._pi05_kernel = Op("qkv", i)
        layers.append(types.SimpleNamespace(self_attn=attn, mlp=mlp, kv_only=i == n_layers - 1))
    me = types.SimpleNamespace(
        positions=torch.zeros(8, dtype=torch.long), n_img=4, prefix=types.SimpleNamespace(
            rope_cos=None, rope_sin=None, layers=layers),
        attn=_Attn(log), slot_len=None, stash_key="k", pdl=False,
        lossy=LossyConfig(depth=depth or (f"skip:{skip}" if skip else "full")), eps=1e-6, num_heads=8, head_dim=256,
        w32=[(torch.full((1,), 100 + i), torch.full((1,), 200 + i)) for i in range(n_layers)],
        prefix_triton=False, prefix_triton_fp8=False, record_h=None)
    me._prefix_linear = types.MethodType(fp.Pi05FastPath._prefix_linear, me)
    me._prefix_gemm_q = types.MethodType(fp.Pi05FastPath._prefix_gemm_q, me)
    fp.Pi05FastPath._prefix_layers(me, torch.ones(8, 4), 4)
    return log


class _Lin:
    def __init__(self, name, i, log):
        self.name, self.i, self.log = name, i, log

    def __call__(self, x):
        self.log.append((self.name, self.i))
        return x, None


class _Attn:
    def __init__(self, log):
        self.log = log

    def set_prefix_len(self, n):
        pass

    def __call__(self, q, kv, n):
        self.log.append(("attn",))
        return q


def test_prefix_layers_control_flow(monkeypatch):
    n = 6

    def full_layer(i):
        return [("norm", 100 + i, "noadd" if i == 0 else "add"), ("qkv", i), ("kv", i), ("attn",), ("o", i),
                ("norm", 200 + i, "add"), ("gate_up", i), ("gelu",), ("down", i)]

    last = [("norm", 100 + n - 1, "add"), ("qkv", n - 1), ("kv", n - 1)]
    expected = [c for i in range(n - 1) for c in full_layer(i)] + last
    assert _run_prefix_layers(monkeypatch, n) == expected  # the unchanged default path

    # depth=skip:2: layers 3 and 4 only project K/V; the residual stops after layer 2 (one add, then plain norms)
    got = _run_prefix_layers(monkeypatch, n, skip=2)
    expected = [c for i in range(3) for c in full_layer(i)] + [
        ("norm", 103, "add"), ("qkv", 3), ("kv", 3),
        ("norm", 104, "noadd"), ("qkv", 4), ("kv", 4),
        ("norm", 105, "noadd"), ("qkv", 5), ("kv", 5)]
    assert got == expected

    # FP8 MLP ops installed: the producers quantise, the ops' gemm_q replace the module calls
    got = _run_prefix_layers(monkeypatch, n, fp8_ops=True)
    assert ("norm_fp8", 200, "add") in got and ("gate_up_q", 0) in got and ("gelu_fp8",) in got
    assert ("down_q", 4) in got and not any(c[0] in ("gate_up", "down", "gelu") for c in got)

    # depth=kv: the same layers as skip:2, then layers in the middle (the update is added once, at the next norm)
    assert _run_prefix_layers(monkeypatch, n, depth="kv:3.4") == expected
    got = _run_prefix_layers(monkeypatch, n, depth="kv:1.2.4")
    assert got == full_layer(0) + [("norm", 101, "add"), ("qkv", 1), ("kv", 1), ("norm", 102, "noadd"), ("qkv", 2),
                                   ("kv", 2), ("norm", 103, "noadd")] + full_layer(3)[1:] + [
        ("norm", 104, "add"), ("qkv", 4), ("kv", 4), ("norm", 105, "noadd"), ("qkv", 5), ("kv", 5)]

    # FP8 qkv installed (class prefix_qkv): the same norms and adds, quantising, in every layer
    for skip in (0, 2):
        plain = _run_prefix_layers(monkeypatch, n, skip=skip)
        got = _run_prefix_layers(monkeypatch, n, skip=skip, fp8_qkv=True)
        want = [(("norm_fp8",) + c[1:]) if c[0] == "norm" and c[1] < 200 else ("qkv_q", c[1]) if c[0] == "qkv" else c
                for c in plain]
        assert got == want


def test_addons_match_fast_lane(tmp_path):
    """Trained add-ons (pi05_vllm/addons.py): an untrained compressor is exactly the fast lane's pool2 at its static
    positions, an untrained head is the plain K-pass sampler, artifacts load back with their grid, and the levers
    validate and hash their files."""
    import torch

    from pi05_vllm import token_select
    from pi05_vllm.addons import SamplerHead, TokenCompressor, artifact_digest, load_compressor, load_head
    from pi05_vllm.lossy import LossyConfig

    torch.manual_seed(0)
    for rows in ((0, 16), (3, 13)):
        comp = TokenCompressor(rows=rows, width=64, layers=1, heads=4, d_model=32)
        n_in = (rows[1] - rows[0]) * 16
        feats = torch.randn(2 * n_in, 32)
        got, pos, bias = comp(feats.view(1, 2, n_in, 32))
        want = token_select.pool2(feats, 2, rows[1] - rows[0], 16)
        assert bias is None and torch.allclose(got[0], want, atol=1e-6)
        enc_pos = np.concatenate([c * 256 + np.arange(rows[0] * 16, rows[1] * 16) for c in range(2)])
        static = token_select.static_selection("pool2", None, 50, 2, rows[1] - rows[0], 16)
        assert pos.tolist() == enc_pos[static].astype(float).tolist()
    torch.save({"compressor": comp.state_dict(), "config": comp.config}, tmp_path / "compressor.pt")
    back = load_compressor(tmp_path / "compressor.pt")
    assert torch.equal(back(feats.view(1, 2, n_in, 32))[0], got)

    head = SamplerHead(width=64, horizon=15, hidden=32, heads=4)
    hid, x, eps = torch.randn(3, 15, 64), torch.randn(3, 15, 32), torch.randn(3, 15, 32)
    assert torch.equal(head(hid, x, eps), x)
    for times in ([1.0], [1.0, 0.4375]):
        torch.save({"head": head.state_dict(), "head_config": head.config,
                    "grid": {"times": times, "steps": [], "noise_scale": 1.05}}, tmp_path / "head.pt")
        _, sched, g = load_head(tmp_path / "head.pt")
        assert sched.times == tuple(times) and abs(sum(sched.steps) + 1) < 1e-9 and g == 1.05
    assert len(artifact_digest("head", tmp_path / "head.pt")) == 12
    # head_dtype=bf16: the same head with bf16 parameters; its correction stays close and the sum stays fp32
    import copy
    torch.nn.init.normal_(head.out[-1].weight, std=0.1)
    head.eval()
    ref = head(hid, x, eps)
    got = copy.deepcopy(head).cast_params_(torch.bfloat16)(hid.bfloat16(), x, eps)
    corr = (ref - x).abs().max()
    assert got.dtype == torch.float32 and corr > 0.01 and (got - ref).abs().max() < 0.05 * corr

    assert LossyConfig.parse("patches=letterbox,tokens=pool2,compress=t2_lb22,head=t1_k2").label() == \
        "patches=letterbox,tokens=pool2,head=t1_k2,compress=t2_lb22"
    assert LossyConfig.parse("head_dtype=bf16,head=t1_k2").label() == "head=t1_k2,head_dtype=bf16"
    for bad in ("head=t1_k2,schedule=euler2", "head=t1_k2,noise=1.03", "compress=t2", "head=../x",
                "head_dtype=bf16", "head=t1_k2,head_dtype=fp16"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)
    assert LossyConfig().digest() == "2ebc01e7b104"  # lossless digest unchanged by the new levers


@needs_ckpt
def test_quant_artifact_checkpoint_guard():
    """A quantisation artifact built from pi05_droid must not activate on a model loaded from pi05_libero (same
    architecture: it would silently swap DROID's weights in)."""
    import torch
    from torch import nn

    from pi05_vllm.quant_apply import GUARD_PARAM, CheckpointReader, check_checkpoint

    libero = ROOT / "checkpoints/pi05_libero_vllm"
    if not (libero / "config.json").exists():
        pytest.skip("pi05_libero checkpoint missing")
    w = CheckpointReader(CKPT).get(GUARD_PARAM, torch.float32).to(torch.bfloat16)
    model = nn.Module()
    model.expert = nn.Module()
    model.expert.action_out_proj = nn.Linear(w.shape[1], w.shape[0], dtype=torch.bfloat16)
    model.expert.action_out_proj.weight.data.copy_(w)
    check_checkpoint(model, {"checkpoint": str(CKPT)}, "q1v")
    with pytest.raises(ValueError, match="holds weights of"):
        check_checkpoint(model, {"checkpoint": str(libero)}, "q1v_libero")


def test_teacher_cache_reconstruction(tmp_path):
    """pi05_train/teacher_cache.py: points, final sample and noises follow from the stored velocities exactly as the
    sampler's update does; incomplete caches and mismatched frames are refused."""
    import json

    import numpy as np
    import pytest
    import torch

    from pi05_train import teacher_cache as tc

    n, s, k, h, a = 3, 2, 10, 15, 32
    steps = [-0.1] * k
    times = [1.0 - 0.1 * i for i in range(k)]
    v = np.random.default_rng(0).standard_normal((n, s, k, h, a)).astype(np.float16)
    np.save(tmp_path / "v.npy", v)
    meta = {"frames": n, "samples": s, "horizon": h, "action_dim": a, "seed": 5, "steps": steps, "times": times,
            "sources_digest": "x", "model_digest": "y", "complete": True, "rows_done": n}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    c = tc.TeacherCache(tmp_path)
    ns = [2, 0]
    eps = c.eps(ns)
    assert torch.equal(eps[0], tc.noise(5, 2, s, h, a)) and torch.equal(eps, c.eps(ns))  # deterministic
    pts, vel, fin = c.trajectory(ns)
    assert pts.shape == (2, s, k, h, a) and vel.shape == (2, s, k, h, a) and fin.shape == (2, s, h, a)
    x = eps.clone()
    for i in range(k):
        assert torch.equal(pts[:, :, i], x)
        x = x + steps[i] * torch.from_numpy(v[ns][:, :, i].astype(np.float32))
    assert torch.equal(fin, x)
    meta["complete"] = False
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incomplete"):
        tc.TeacherCache(tmp_path)


def test_compressor_layouts(tmp_path, monkeypatch):
    """Layout compressors (lever tokens=learned): cell counts, content cells at their own positions, an untrained
    compressor equal to the cells' means (c1x1: the content tokens themselves), bf16 parameters close to fp32, the
    lever's token count read from the artifact, and the compressor's runtime dtype in the digest."""
    import torch

    from pi05_vllm import addons
    from pi05_vllm.addons import TokenCompressor, layout_cells
    from pi05_vllm.lossy import LETTERBOX_ROWS, LossyConfig

    assert [len(layout_cells(x)) for x in ("c1x1p3x4", "c1x2p3x4", "c1x1p3x2", "c2x2p1x2")] == [168, 88, 176, 88]
    for bad in ("c3x1p3x4", "c1x1p2x4", "c1x3p3x4", "pool2"):
        with pytest.raises(ValueError):
            layout_cells(bad)
    cells = layout_cells("c1x1p3x4")
    assert [min(c) for c in cells] == sorted(min(c) for c in cells)  # raster order
    assert sorted(p for c in cells for p in c) == list(range(256))  # a partition of the grid
    content = [c for c in cells if len(c) == 1]
    assert [c[0] for c in content] == list(range(LETTERBOX_ROWS[0] * 16, LETTERBOX_ROWS[1] * 16))

    torch.manual_seed(0)
    comp = TokenCompressor(layout="c1x1p3x4", width=64, layers=1, heads=4, d_model=32)
    with pytest.raises(ValueError):
        TokenCompressor(rows=(3, 13), layout="c1x1p3x4")
    feats = torch.randn(1, 2, 256, 32)
    rows, pos, bias = comp(feats)
    assert rows.shape == (1, 336, 32) and bias is None
    want = torch.stack([feats[0, :, c].mean(1) for c in cells], dim=1).flatten(0, 1)  # [2 * 168, 32]
    assert torch.allclose(rows[0], want, atol=1e-6)
    k = len(cells)
    assert pos.tolist() == [256.0 * cam + min(c) for cam in range(2) for c in cells]
    is_content = torch.tensor([len(c) == 1 for c in cells] * 2)
    assert torch.equal(rows[0][is_content], feats[0][:, [c[0] for c in content]].flatten(0, 1))
    torch.nn.init.normal_(comp.out_proj.weight, std=0.05)
    ref = comp(feats)[0]
    comp.cast_params_(torch.bfloat16)
    got, pos16, _ = comp(feats)
    assert got.dtype == torch.float32 and pos16.dtype == torch.float32 and torch.equal(pos16, pos)
    assert (got - ref).abs().max() < 0.05 * ref.abs().max()

    monkeypatch.setattr(addons, "ARTIFACT_DIR", tmp_path)
    (tmp_path / "t2_test").mkdir()
    torch.save({"compressor": comp.state_dict(), "config": comp.config}, tmp_path / "t2_test/compressor.pt")
    cfg = LossyConfig.parse("tokens=learned,compress=t2_test")
    assert cfg.num_image_tokens(256, 2) == 2 * k
    with pytest.raises(ValueError):
        cfg.num_image_tokens(256, 1)
    for bad in ("tokens=learned", "tokens=learned,compress=t2_test,patches=letterbox", "tokens=all,compress=t2_test"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)
    legacy = TokenCompressor(width=64, layers=1, heads=4, d_model=32)
    (tmp_path / "t2_old").mkdir()
    torch.save({"compressor": legacy.state_dict(), "config": {k2: v for k2, v in legacy.config.items() if k2 != "layout"}},
               tmp_path / "t2_old/compressor.pt")
    assert addons.load_compressor("t2_old").config["layout"] is None  # artifacts from before layouts still load
    with pytest.raises(ValueError, match="no cell layout"):
        LossyConfig.parse("tokens=learned,compress=t2_old").num_image_tokens(256, 2)
    import dataclasses
    import hashlib

    from pi05_vllm.sampler import get_schedule

    c = LossyConfig.parse("tokens=pool2,compress=t2_old")
    blob = {**dataclasses.asdict(c), "schedule_digest": get_schedule(c.schedule).digest(),
            "compress_digest": addons.artifact_digest("compress", "t2_old")}
    for key in ("kernels", "depth", "noise", "head", "head_dtype", "freeze", "merge", "prop", "noisekeep", "vitdrop",
                "vitpar", "weights"):
        del blob[key]
    fp32 = hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
    blob["compress_dtype"] = "bf16"
    assert c.digest() == hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12] != fp32


# ==============================================================================
# Section 5: Distillation, LoRA, Pruning, Levers, & Bias Correction
# ==============================================================================


def test_prefix_freeze_matches_full_layers_with_frozen_rows_put_back():
    """Lever freeze=img:L in the reference model (pi05_train/model.py, which checks the fast lane on the GPU): running
    rows [0, R) as K/V-only from layer L equals running every layer in full and putting the frozen rows' residual
    back after each frozen layer (small random Gemma layers: the layer code hard-codes 8 x 256 heads, not the MLP)."""
    import torch

    from pi05_train.model import NEG, Pi05Torch, rms_norm
    from pi05_vllm.lossy import LossyConfig

    torch.manual_seed(0)
    m = Pi05Torch.__new__(Pi05Torch)
    m.device, m.dtype, m.L = torch.device("cpu"), torch.float32, 4
    m.w = {}
    for i in range(m.L):
        p = f"prefix_lm.layers.{i}."
        m.w[p + "input_layernorm.weight"] = 0.1 * torch.randn(2048)
        m.w[p + "post_attention_layernorm.weight"] = 0.1 * torch.randn(2048)
        for name, shape in (("self_attn.q_proj", (2048, 2048)), ("self_attn.k_proj", (256, 2048)),
                            ("self_attn.v_proj", (256, 2048)), ("self_attn.o_proj", (2048, 2048)),
                            ("mlp.gate_proj", (128, 2048)), ("mlp.up_proj", (128, 2048)), ("mlp.down_proj", (2048, 128))):
            m.w[p + name + ".weight"] = torch.randn(*shape) / shape[1] ** 0.5
    n, r, first = 40, 24, 2
    h = torch.randn(1, n, 2048)
    pos = torch.arange(n).float()[None]
    valid = torch.ones(1, n, dtype=torch.bool)
    valid[:, -3:] = False
    with torch.no_grad():
        got = m.prefix(h, pos, valid, freeze=(r, first))
        mask = torch.where(valid, 0.0, NEG)[:, None, None, :]
        hh, want = h, []
        for i in range(m.L):
            x = rms_norm(hh, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"])
            full = i < m.L - 1
            k, v, h2 = m._prefix_layer(i, hh, x, pos, mask, full)
            if full:
                hh = torch.cat([hh[:, :r], h2[:, r:]], dim=1) if i >= first else h2
            want.append((k, v))
        plain = m.prefix(h, pos, valid)
    for (k1, v1), (k2, v2) in zip(got, want):
        assert torch.allclose(k1, k2, atol=1e-4, rtol=1e-4) and torch.allclose(v1, v2, atol=1e-4, rtol=1e-4)
    for i in range(first):  # layers before L are untouched; from L + 1 on the frozen rows' K/V differ
        assert torch.equal(got[i][0], plain[i][0])
    assert not torch.allclose(got[-1][0][:, :r], plain[-1][0][:, :r], atol=1e-3)
    assert torch.allclose(got[first][0], plain[first][0], atol=1e-5)  # layer L's K/V still see layer L-1 in full

    c = LossyConfig.parse("freeze=img:15")
    assert c.freeze_layer == 15 and LossyConfig().freeze_layer is None and c.label() == "freeze=img:15"
    assert c.digest() != LossyConfig().digest() == "2ebc01e7b104"
    for bad in ("freeze=img:0", "freeze=img:17", "freeze=pad:4", "freeze=15"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def _tiny_gemma(L: int = 4, mlp: int = 128):
    """A Pi05Torch with L small random Gemma layers (8 x 256 heads as the layer code hard-codes, a narrow MLP)."""
    import torch

    from pi05_train.model import Pi05Torch

    m = Pi05Torch.__new__(Pi05Torch)
    m.device, m.dtype, m.L, m.VL, m.lora = torch.device("cpu"), torch.float32, L, 0, {}
    m.w = {}
    for i in range(L):
        p = f"prefix_lm.layers.{i}."
        m.w[p + "input_layernorm.weight"] = 0.1 * torch.randn(2048)
        m.w[p + "post_attention_layernorm.weight"] = 0.1 * torch.randn(2048)
        for name, shape in (("self_attn.q_proj", (2048, 2048)), ("self_attn.k_proj", (256, 2048)),
                            ("self_attn.v_proj", (256, 2048)), ("self_attn.o_proj", (2048, 2048)),
                            ("mlp.gate_proj", (mlp, 2048)), ("mlp.up_proj", (mlp, 2048)), ("mlp.down_proj", (2048, mlp))):
            m.w[p + name + ".weight"] = torch.randn(*shape) / shape[1] ** 0.5
    return m


def test_lora_merge_matches_adapter_and_student_renumbering():
    """pi05_train/distill.py: a model with LoRA adapters gives the same K/V as the merged weights without them (the
    export the engine loads), adapters cover only what each layer computes, and student layers are renumbered."""
    import torch

    from pi05_train.distill import LoRA, lora_targets, parse_keep, student_config, student_weights

    torch.manual_seed(1)
    m = _tiny_gemma()
    targets = lora_targets(m, ["prefix"], skip=1)
    assert "prefix_lm.layers.3.self_attn.k_proj" in targets and "prefix_lm.layers.3.mlp.up_proj" not in targets
    assert "prefix_lm.layers.2.mlp.up_proj" not in targets and "prefix_lm.layers.1.mlp.up_proj" in targets
    lora = LoRA(m, targets, rank=4, alpha=8)
    for _, b in lora.ab.values():
        torch.nn.init.normal_(b, std=0.05)  # trained adapters are not zero
    n = 24
    h = torch.randn(1, n, 2048)
    pos = torch.arange(n).float()[None]
    valid = torch.ones(1, n, dtype=torch.bool)
    with torch.no_grad():
        lora.install(m)
        got = m.prefix(h, pos, valid, skip=1)
        m.lora = {}
        plain = m.prefix(h, pos, valid, skip=1)
        w0 = m.w
        m.w = lora.merged(w0)
        merged = m.prefix(h, pos, valid, skip=1)
        m.w = w0
    for (k1, v1), (k2, v2), (k0, _) in zip(got, merged, plain):
        assert torch.allclose(k1, k2, atol=2e-4, rtol=2e-4) and torch.allclose(v1, v2, atol=2e-4, rtol=2e-4)
    assert not torch.allclose(got[-1][0], plain[-1][0], atol=1e-3)

    assert parse_keep("every:3", 18) == [0, 3, 6, 9, 12, 15, 17] and parse_keep("every:2", 27)[-1] == 26
    assert parse_keep("0,9,17", 18) == [0, 9, 17] and parse_keep("all", 3) == [0, 1, 2]
    w = {"prefix_lm.layers.5.mlp.up_proj.weight": torch.ones(1), "expert.layers.17.self_attn.q_proj.weight": torch.ones(2),
         "vision_tower.vision_model.encoder.layers.26.mlp.fc1.weight": torch.ones(3),
         "prefix_lm.layers.4.mlp.up_proj.weight": torch.ones(4), "expert.time_mlp_in.weight": torch.ones(5)}
    sw = student_weights(w, [0, 5, 17], [0, 26])
    assert set(sw) == {"prefix_lm.layers.1.mlp.up_proj.weight", "expert.layers.2.self_attn.q_proj.weight",
                       "vision_tower.vision_model.encoder.layers.1.mlp.fc1.weight", "expert.time_mlp_in.weight"}
    cfg = {"text_config": {"num_hidden_layers": 18}, "action_expert_config": {"num_hidden_layers": 18},
           "vision_config": {"num_hidden_layers": 27}}
    sc = student_config(cfg, [0, 5, 17], [0, 26])
    assert (sc["text_config"]["num_hidden_layers"], sc["action_expert_config"]["num_hidden_layers"],
            sc["vision_config"]["num_hidden_layers"]) == (3, 3, 2) and cfg["text_config"]["num_hidden_layers"] == 18


def test_pool2_rows_match_fast_lane_pooling():
    """train_distill's batched pooling equals pi05_vllm/token_select.pool2 and its positions static_selection."""
    import torch

    from pi05_train.train_distill import pool2_rows
    from pi05_vllm import token_select

    tok = torch.randn(3, 512, 16)
    rows, pos = pool2_rows(tok, 2)
    for b in range(3):
        assert torch.allclose(rows[b], token_select.pool2(tok[b], 2, 16, 16), atol=1e-6)
    want = token_select.static_selection("pool2", None, 50, 2, 16, 16)
    assert pos.long().tolist() == want


def test_merge_vit_lever_pools_the_residual_stream_in_pool2_order():
    """merge=vit:K: lever parsing; the engine's and the trainer's 2x2 pooling share pool2's cell order (and so its
    positions); Pi05Torch.vision(pool_at=K) averages the residual stream before layer K and runs the rest on 64 tokens."""
    import torch
    import torch.nn.functional as F

    from pi05_train.model import Pi05Torch, pool2x2
    from pi05_train.train_distill import pool2_positions, pool2_rows
    from pi05_vllm import token_select
    from pi05_vllm.fastpath import pool2x2_rows
    from pi05_vllm.lossy import LossyConfig

    c = LossyConfig.parse("tokens=pool2,merge=vit:6")
    assert c.merge_layer == 6 and LossyConfig.parse("tokens=pool2").merge_layer is None
    assert c.digest() != LossyConfig.parse("tokens=pool2").digest()
    assert LossyConfig.parse("tokens=pool2,merge=none").digest() == LossyConfig.parse("tokens=pool2").digest()
    for bad in ("merge=vit:6", "tokens=pool2,merge=vit:27", "tokens=pool2,merge=img:3",
                "tokens=pool2,patches=letterbox,merge=vit:2"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)

    torch.manual_seed(3)
    h = torch.randn(2, 256, 24)
    ref = pool2_rows(h.reshape(1, 512, 24), 2)[0][0]
    assert torch.allclose(pool2x2(h).reshape(128, 24), ref, atol=1e-6)
    assert torch.allclose(pool2x2_rows(h.reshape(512, 24), 2, 256), ref, atol=1e-6)
    assert torch.allclose(token_select.pool2(h.reshape(512, 24), 2, 16, 16), ref, atol=1e-6)
    assert pool2_positions(2, "cpu").long().tolist() == token_select.static_selection("pool2", None, 50, 2, 16, 16)

    # A 3-layer SigLIP whose layers leave the residual stream alone (zero out_proj and fc2): pool_at=K must equal the
    # projector on the post-norm of the 2x2-averaged embeddings, for every K.
    m = Pi05Torch.__new__(Pi05Torch)
    m.device, m.dtype, m.L, m.VL, m.lora = torch.device("cpu"), torch.float32, 0, 3, {}
    d, mlp = 1152, 32
    w = {"vision_tower.vision_model.embeddings.patch_embedding.weight": 0.02 * torch.randn(d, 3, 14, 14),
         "vision_tower.vision_model.embeddings.patch_embedding.bias": 0.02 * torch.randn(d),
         "vision_tower.vision_model.embeddings.position_embedding.weight": 0.02 * torch.randn(256, d),
         "vision_tower.vision_model.post_layernorm.weight": 1 + 0.1 * torch.randn(d),
         "vision_tower.vision_model.post_layernorm.bias": 0.1 * torch.randn(d),
         "multi_modal_projector.weight": torch.randn(2048, d) / d ** 0.5,
         "multi_modal_projector.bias": 0.1 * torch.randn(2048)}
    for i in range(3):
        p = f"vision_tower.vision_model.encoder.layers.{i}."
        for ln in ("layer_norm1", "layer_norm2"):
            w[p + ln + ".weight"], w[p + ln + ".bias"] = torch.ones(d), torch.zeros(d)
        for name, (o, k) in (("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (d, d)), ("self_attn.v_proj", (d, d)),
                             ("mlp.fc1", (mlp, d))):
            w[p + name + ".weight"], w[p + name + ".bias"] = torch.randn(o, k) / k ** 0.5, torch.zeros(o)
        w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"] = torch.zeros(d, d), torch.zeros(d)
        w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"] = torch.zeros(d, mlp), torch.zeros(d)
    m.w = w
    pix = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    x = pix.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    e = pool2x2(F.conv2d(x, w["vision_tower.vision_model.embeddings.patch_embedding.weight"],
                         w["vision_tower.vision_model.embeddings.patch_embedding.bias"], stride=14).flatten(2).transpose(1, 2)
                + w["vision_tower.vision_model.embeddings.position_embedding.weight"])
    e = F.layer_norm(e, (d,), w["vision_tower.vision_model.post_layernorm.weight"],
                     w["vision_tower.vision_model.post_layernorm.bias"], 1e-6)
    want = F.linear(e, w["multi_modal_projector.weight"], w["multi_modal_projector.bias"])
    for k in range(3):
        got = m.vision(pix, pool_at=k)
        assert got.shape == (2, 64, 2048)
        assert torch.allclose(got, want, atol=1e-4), k
    with pytest.raises(ValueError):
        m.vision(pix, pool_at=3)


def test_ffn_pruning_keeps_outputs_when_every_channel_stays_and_ranks_channels():
    """pi05_train/distill.py width pruning: keeping every MLP channel (in any order) leaves the prefix's K/V unchanged;
    importance covers the layers whose MLP runs (not the K/V-only last one); the kept indices are the top ones, sorted."""
    import torch

    from pi05_train.distill import ffn_importance, ffn_keep_indices, prune_ffn

    torch.manual_seed(5)
    m = _tiny_gemma(L=3, mlp=64)
    b, n = 1, 12
    h = torch.randn(b, n, 2048)
    pos = torch.arange(n, dtype=torch.float32)[None]
    valid = torch.ones(b, n, dtype=torch.bool)
    ref = m.prefix(h, pos, valid)
    perm = {i: torch.randperm(64) for i in range(3)}
    w0 = m.w
    m.w = prune_ffn(w0, perm)
    out = m.prefix(h, pos, valid)
    for (k0, v0), (k1, v1) in zip(ref, out):
        assert torch.allclose(k0, k1, atol=1e-4) and torch.allclose(v0, v1, atol=1e-4)
    m.w = w0
    imp = ffn_importance(m, [0, 1], run=lambda mm, item: mm.prefix(torch.randn(b, n, 2048), pos, valid))
    assert sorted(imp) == [0, 1] and all(v.shape == (64,) and bool((v >= 0).all()) for v in imp.values())
    keep = ffn_keep_indices(imp, [0, 1, 2], 16, 64)
    assert keep[0].tolist() == sorted(torch.topk(imp[0], 16).indices.tolist())
    assert keep[2].tolist() == list(range(16))  # no statistics: the first channels
    pruned = prune_ffn(w0, {0: keep[0]})
    assert pruned["prefix_lm.layers.0.mlp.gate_proj.weight"].shape == (16, 2048)
    assert pruned["prefix_lm.layers.0.mlp.down_proj.weight"].shape == (2048, 16)
    assert pruned["prefix_lm.layers.1.mlp.up_proj.weight"].shape == (64, 2048)
    with pytest.raises(ValueError):
        ffn_keep_indices(imp, [0], 65, 64)



def test_ffn_least_squares_refit_reproduces_the_full_mlp_better_than_plain_pruning():
    """pi05_train/distill.py --ffn-ls: ffn_stats' covariance is E[a a^T] of down_proj's input over the statistics' rows
    and only for the requested layers; with every channel kept and no damping, ffn_ls_down returns down_proj itself, and
    with a large damping the plain pruned columns; with half the channels and little damping, the refit columns
    reproduce the full MLP's output on those rows better than the plain pruned ones, and the refit pruned prefix stays
    closer to the full one."""
    import torch

    from pi05_train.distill import ffn_importance, ffn_keep_indices, ffn_ls_down, ffn_stats, prune_ffn

    torch.manual_seed(6)
    m = _tiny_gemma(L=3, mlp=64)
    b, n = 1, 48
    pos = torch.arange(n, dtype=torch.float32)[None]
    valid = torch.ones(b, n, dtype=torch.bool)
    hs = [torch.randn(b, n, 2048) for _ in range(4)]
    seen = []

    def run(mm, item):
        seen.append(item)
        mm.prefix(hs[item], pos, valid)

    st = ffn_stats(m, [0, 1, 2, 3], run, layers={0}, covariance=True)
    assert sorted(st) == [0] and seen == [0, 1, 2, 3] and st[0]["rows"] == 4 * n
    cov = st[0]["cov"]
    assert cov.shape == (64, 64) and torch.allclose(cov, cov.T, atol=1e-5)
    w = m.w["prefix_lm.layers.0.mlp.down_proj.weight"]
    full = ffn_ls_down(w, cov, torch.arange(64), damp=0.0)
    assert torch.allclose(full, w.float(), atol=1e-3 * float(w.abs().max()))
    imp = ffn_importance(m, None, stats=st)
    keep = ffn_keep_indices(imp, [0], 32, 64)[0]
    assert torch.allclose(ffn_ls_down(w, cov, keep, damp=1e7), w[:, keep].float(), atol=1e-4 * float(w.abs().max()))
    ls = ffn_ls_down(w, cov, keep, damp=0.01)

    def err(cols):  # E||W a - W' a||^2 over the statistics' rows, W' zero outside the kept columns
        d = w.float().clone()
        d[:, keep] -= cols
        return float(torch.einsum("oc,cd,od->", d, cov, d))

    assert err(ls) < 0.9 * err(w[:, keep].float())
    ref = m.prefix(hs[0], pos, valid)
    w0 = m.w
    plain = prune_ffn(w0, {0: keep})
    refit = dict(plain)
    refit["prefix_lm.layers.0.mlp.down_proj.weight"] = ls.to(w.dtype)
    dist = []
    for ws in (plain, refit):
        m.w = ws
        out = m.prefix(hs[0], pos, valid)
        dist.append(sum(float((k1 - k0).pow(2).sum() + (v1 - v0).pow(2).sum()) for (k0, v0), (k1, v1) in zip(ref, out)))
    m.w = w0
    assert dist[1] < dist[0]



def test_online_targets_follow_the_teachers_euler10_trajectory():
    """pi05_train/train_distill.py online_targets: the teacher's euler10 points and velocities from fresh noise, in
    cached_targets' layout (sample-major, the selected points in time order); on-policy samples move with the
    trained model while their targets stay the teacher's velocity."""
    import contextlib

    import torch

    from pi05_train.train_distill import online_targets
    from pi05_vllm.sampler import get_schedule

    class Teacher:
        horizon, action_dim = 3, 4

        def velocity(self, kv, valid, pos0, x, t, bias=None):
            return 0.5 * x + t[..., None, None] + pos0[:, None, None, None]

    class D:
        teacher = Teacher()

        @contextlib.contextmanager
        def teacher_view(self):
            yield self.teacher

    feats = (None, None, None, None, None, torch.tensor([1.0, 2.0]), None)
    sch = get_schedule("euler10")
    torch.manual_seed(0)
    x_sel, t_sel, v_t = online_targets(D(), feats, 2, 3, 4)
    torch.manual_seed(0)
    x = torch.randn(2, 3, 3, 4)
    sel = sorted(torch.randperm(10)[:4].tolist())
    pts, vel = [], []
    for tk, hk in zip(sch.times, sch.steps):
        v = D.teacher.velocity(None, None, feats[5], x, torch.full((2, 3), float(tk)))
        pts.append(x)
        vel.append(v)
        x = x + hk * v
    want_x = torch.stack([pts[k] for k in sel], 2).flatten(1, 2)
    want_v = torch.stack([vel[k] for k in sel], 2).flatten(1, 2)
    assert x_sel.shape == (2, 12, 3, 4) and t_sel.shape == (2, 12)
    assert torch.allclose(x_sel, want_x) and torch.allclose(v_t, want_v)
    assert t_sel[0, :4].tolist() == [sch.times[k] for k in sel] and torch.equal(t_sel[1], t_sel[0])
    assert torch.equal(t_sel[0, 4:8], t_sel[0, :4])
    # on-policy: a model with zero velocity never moves its samples; the targets are still the teacher's there
    torch.manual_seed(1)
    x_on, _, v_on = online_targets(D(), feats, 2, 3, 4, on_policy=2 / 3, student=lambda x, t: torch.zeros_like(x))
    torch.manual_seed(1)
    eps = torch.randn(2, 3, 3, 4)
    sel = sorted(torch.randperm(10)[:4].tolist())
    x_on, v_on = x_on.view(2, 3, 4, 3, 4), v_on.view(2, 3, 4, 3, 4)
    for j, k in enumerate(sel):
        assert torch.allclose(x_on[:, :2, j], eps[:, :2])  # the 2 on-policy samples never move
        want = 0.5 * eps[:, :2] + sch.times[k] + feats[5][:, None, None, None]
        assert torch.allclose(v_on[:, :2, j], want)  # and their targets are the teacher's velocity where they are
    assert not torch.allclose(x_on[:, 2, -1], eps[:, 2])  # the third sample follows the teacher


def test_online_endpoints_are_the_teachers_euler10_samples_from_fresh_noise():
    """pi05_train/train_distill.py online_endpoints (--objective endpoint --targets online): fresh noise and the
    teacher's euler10 sample from each noise, computed with the adapters off and without gradient."""
    import contextlib

    import torch

    from pi05_train.train_distill import online_endpoints
    from pi05_vllm.sampler import get_schedule

    class Teacher:
        horizon, action_dim = 3, 4
        lora = {"expert": "adapters"}

        def velocity(self, kv, valid, pos0, x, t, bias=None):
            assert not self.lora and not torch.is_grad_enabled()  # the teacher's own weights, no graph
            return 0.5 * x + t[..., None, None] + pos0[:, None, None, None]

    class D:
        teacher = Teacher()

        @contextlib.contextmanager
        def teacher_view(self):  # as Distilled.teacher_view
            saved, self.teacher.lora = self.teacher.lora, {}
            try:
                yield self.teacher
            finally:
                self.teacher.lora = saved

    feats = (None, None, None, None, None, torch.tensor([1.0, 2.0]), None)
    torch.manual_seed(0)
    noise, x0 = online_endpoints(D(), feats, 2, 5)
    torch.manual_seed(0)
    want_noise = torch.randn(2, 5, 3, 4)
    x = want_noise.clone()
    sch = get_schedule("euler10")
    for tk, hk in zip(sch.times, sch.steps):
        x = x + hk * (0.5 * x + tk + feats[5][:, None, None, None])
    assert noise.shape == x0.shape == (2, 5, 3, 4)
    assert torch.equal(noise, want_noise) and torch.allclose(x0, x, atol=1e-6)
    assert D.teacher.lora == {"expert": "adapters"}  # restored


def test_augment_images_matches_openpis_recipe_shape():
    """pi05_train/data.py augment_images: p = 0 leaves the frames alone; p = 1 changes every frame, keeps uint8 and
    shape, moves only the exterior camera geometrically (a flat wrist image stays flat: photometric only), and is
    reproducible from the torch seed."""
    import torch

    from pi05_train.data import augment_images

    g = torch.Generator().manual_seed(0)
    imgs = torch.randint(0, 256, (4, 2, 224, 224, 3), dtype=torch.uint8, generator=g)
    imgs[:, 1] = 128
    assert torch.equal(augment_images(imgs, 0.0), imgs)
    torch.manual_seed(3)
    a = augment_images(imgs, 1.0)
    torch.manual_seed(3)
    b = augment_images(imgs, 1.0)
    assert a.dtype == torch.uint8 and a.shape == imgs.shape and torch.equal(a, b)
    for f in range(4):
        assert not torch.equal(a[f, 0], imgs[f, 0])
        wrist = a[f, 1].reshape(-1, 3).float()
        assert (wrist - wrist[0]).abs().max() <= 1  # flat in, flat out (rounding)
    torch.manual_seed(4)
    half = augment_images(imgs, 0.5)
    torch.manual_seed(4)
    chosen = (torch.rand(4) < 0.5).tolist()  # the function's first draw picks the frames
    assert [not torch.equal(half[f], imgs[f]) for f in range(4)] == chosen


def test_trainer_energy_coefficient_is_r1s():
    """pi05_train/train_distill.py energy_coefficient: the same per-frame number as scripts/dist_gate.py per_frame
    (paired, whitened by the reference's pooled seed std), 0 for identical clouds."""
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    import dist_gate

    from pi05_train.train_distill import energy_coefficient

    rng = np.random.default_rng(0)
    ref = rng.normal(size=(5, 12, 15, 8)) * rng.uniform(0.2, 2, size=8)
    cand = ref + rng.normal(scale=0.4, size=ref.shape) + 0.2
    want = dist_gate.per_frame(ref, cand, dist_gate.seed_std(ref), paired=True)["energy"]
    got = energy_coefficient(torch.tensor(cand[:, :, :8]), torch.tensor(ref[:, :, :8])).numpy()
    assert np.allclose(got, want, atol=1e-5)
    r = torch.tensor(ref[:, :, :8])
    assert float(energy_coefficient(r, r).abs().max()) == 0.0



LIBERO_CK = ROOT / "checkpoints/pi05_libero_vllm"
LIBERO_FRAMES = ROOT / "data/libero_frames.npz"


@pytest.mark.skipif(not ((LIBERO_CK / "config.json").exists() and LIBERO_FRAMES.exists()),
                    reason="pi05_libero checkpoint or recorded LIBERO frames missing")
def test_libero_training_frames_round_trip(tmp_path):
    """bench/libero/libero_eval.py --record-jpeg episodes -> scripts/libero_train_shards.py -> pi05_train.data
    (train_frames picks LiberoTrainFrames, images within JPEG error, the engine's prompt ids); eval_frames picks
    LiberoEvalFrames for scripts/libero_frames.py's npz and DroidEvalFrames for a droid101 npz."""
    import subprocess
    import sys

    sys.path.insert(0, str(ROOT / "bench/libero"))
    from libero_eval import jpeg_blob

    from pi05_train.data import LiberoEvalFrames, LiberoTrainFrames, eval_frames, train_frames
    from pi05_vllm.io_processor import Pi05Tokenizer

    z = np.load(LIBERO_FRAMES)
    (tmp_path / "frames").mkdir()
    truth, k = [], 0
    for e, n in enumerate((3, 2)):
        img, wr, prompt = z["image"][k:k + n], z["wrist"][k:k + n], str(z["prompt"][k])
        ib, io_ = jpeg_blob(img, 95)
        wb, wo = jpeg_blob(wr, 95)
        np.savez_compressed(tmp_path / "frames" / f"libero_10_t{e}_trial{e}_s100.npz", chunk=np.arange(n),
                            image_jpeg=ib, image_off=io_, wrist_jpeg=wb, wrist_off=wo, state=z["state"][k:k + n],
                            prompt=prompt, success=e == 0, init="random")
        truth += [(img[i], wr[i], prompt) for i in range(n)]
        k += n
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/libero_train_shards.py"), str(tmp_path / "frames"),
                        "--out", str(tmp_path / "shards"), "--per-shard", "3", "--delete"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    assert not list((tmp_path / "frames").glob("*.npz"))
    fr = train_frames(tmp_path / "shards", LIBERO_CK)
    assert isinstance(fr, LiberoTrainFrames) and len(fr) == 5
    cfg = json.loads((LIBERO_CK / "config.json").read_text())
    tok = Pi05Tokenizer(str(LIBERO_CK / "paligemma_tokenizer.model"), cfg.get("max_token_len", 200))
    for n in range(5):
        imgs, ids, meta = fr[n]
        img, wr, prompt = truth[n]
        assert imgs.shape == (2, 224, 224, 3) and meta["n"] == n
        assert np.abs(imgs[0].astype(int) - img).mean() < 3 and np.abs(imgs[1].astype(int) - wr).mean() < 3
        assert list(ids) == tok.prompt_ids(prompt, None)
    assert isinstance(eval_frames(LIBERO_FRAMES, LIBERO_CK, 4), LiberoEvalFrames)


PROP_KERNEL_CHECK = r'''
import math, sys, torch
sys.path.insert(0, sys.argv[1])
from pi05_vllm.ops.expert_attn import _expert_attn_kernel
torch.manual_seed(0)
D, BM, BN, worst = 64, 16, 32, 0.0
for splits, pre, nbias, seqlen, rows in ((1, False, 0, 150, 40), (2, False, 48, 150, 40), (3, True, 70, 200, 24)):
    q, kv = torch.randn(rows, D), torch.randn(256, 2 * D)
    scale, bias, m_pad = D ** -0.5, 1.3828125, -(-rows // BM) * BM
    out = torch.empty(rows, D)
    _expert_attn_kernel[(m_pad // BM, splits)](
        q, kv, out, torch.empty(splits * m_pad * D), torch.empty(splits * m_pad * 2),
        torch.zeros(m_pad // BM, dtype=torch.int32), torch.tensor([seqlen], dtype=torch.int32), rows,
        scale * 1.4426950408889634, D=D, BLOCK_M=BM, BLOCK_N=BN, SPLITS=splits, M_PAD=m_pad, PDL=False, PRELOAD=pre,
        SUFFIX=15, PRE_BLOCKS=2 if pre else 1, BALANCED=False, COOP=False, coop_ptr=None, N_BIAS=nbias,
        BIAS_LOG2=bias * 1.4426950408889634 if nbias else 0.0)
    logits = q @ kv[:seqlen, :D].T * scale
    logits[:, :nbias] += bias
    worst = max(worst, (out - torch.softmax(logits, -1) @ kv[:seqlen, D:]).abs().max().item())
print(worst)
'''


def test_prop_attention_kernel_key_bias_matches_torch_in_the_interpreter():
    """Lever prop: the Triton attention kernel (expert and prefix) with +bias on keys [0, N_BIAS), run by Triton's
    interpreter in fp32 (a subprocess: TRITON_INTERPRET must be set before the kernel is defined), against torch;
    with split-KV, preloaded blocks and bias boundaries inside a key block."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    root = str(pathlib.Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-I", "-c", PROP_KERNEL_CHECK, root], env=env, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(out.stdout.strip().splitlines()[-1]) < 1e-4


def test_prop_lever_parses_and_biases_only_the_pooled_rows():
    import math
    import types

    import torch

    from pi05_train.model import assemble
    from pi05_vllm.lossy import PROP_BIAS, LossyConfig

    assert PROP_BIAS == float(torch.tensor(math.log(4.0), dtype=torch.bfloat16))  # what a bf16 mask adds
    both, pre = LossyConfig.parse("tokens=pool2,prop=both"), LossyConfig.parse("tokens=pool2,prop=prefix")
    assert both.prop_prefix and both.prop_expert and pre.prop_prefix and not pre.prop_expert
    assert both.digest() != LossyConfig.parse("tokens=pool2").digest()
    for bad in ("prop=both", "tokens=pool2,prop=all", "tokens=pool2,prop=expert,schedule=parz2"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)
    # the reference model's bias: PROP_BIAS on the image rows, 0 on the prompt rows (what the fast lane's kernels add
    # to stash slots [0, n_img))
    stub = types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32,
                                 text=lambda tok: torch.zeros(*tok.shape, 2048))
    h, pos, valid, bias, pos0 = assemble(stub, torch.zeros(2, 6, 2048), torch.arange(6.0),
                                         torch.full((6,), PROP_BIAS), [[2, 3], [2, 3, 4]], 1)
    assert bias.shape == (2, 9) and torch.all(bias[:, :6] == PROP_BIAS) and torch.all(bias[:, 6:] == 0)


def test_project_path_maps_saved_absolute_paths_into_this_root(tmp_path, monkeypatch):
    """Artifacts store absolute paths (the Slurm node's /users/.../pi0.5, Modal's /root/pi0.5): a missing one resolves
    from its checkpoints/, results/ or data/ part under the current root; existing and relative paths stay as given."""
    from pi05_vllm import quant_apply as qa

    (tmp_path / "checkpoints/pi05_droid_vllm").mkdir(parents=True)
    monkeypatch.setattr(qa, "ROOT", tmp_path)
    assert qa.project_path("/elsewhere/pi0.5/checkpoints/pi05_droid_vllm") == tmp_path / "checkpoints/pi05_droid_vllm"
    assert qa.project_path("/nonexistent/checkpoints/missing") == pathlib.Path("/nonexistent/checkpoints/missing")
    assert qa.project_path("checkpoints/pi05_droid_vllm") == pathlib.Path("checkpoints/pi05_droid_vllm")
    assert qa.project_path(tmp_path / "checkpoints/pi05_droid_vllm") == tmp_path / "checkpoints/pi05_droid_vllm"


def test_noisekeep_lever_validates_and_changes_the_digest():
    """noisekeep=D keeps one action dimension's noise unscaled under noise=G (2026-12-16, a1_k1's gripper)."""
    from pi05_vllm.lossy import LossyConfig

    base = LossyConfig.parse("schedule=euler1,noise=0.93")
    keep = LossyConfig.parse("schedule=euler1,noise=0.93,noisekeep=7")
    assert keep.noisekeep == "7" and base.digest() != keep.digest()
    assert LossyConfig.parse("schedule=euler1,noise=0.93,noisekeep=none").digest() == base.digest()
    for bad in ("noise=1,noisekeep=7", "noise=0.93,noisekeep=32", "noise=0.93,noisekeep=x",
                "head=t1c_k2,noisekeep=7"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def test_train_distill_letterbox_matches_the_fast_lane_layout():
    """--patches letterbox: SigLIP's kept patches and their RoPE positions are the fast lane's (enc_pos)."""
    import torch

    from pi05_train.train_distill import letterbox_patches, letterbox_positions
    from pi05_vllm.lossy import LossyConfig

    r0, r1 = LossyConfig.parse("patches=letterbox").patch_rows(16)
    want = np.concatenate([c * 256 + np.arange(r0 * 16, r1 * 16) for c in range(2)])  # fastpath.py enc_pos
    assert letterbox_patches(torch.device("cpu")).tolist() == list(range(r0 * 16, r1 * 16))
    assert letterbox_positions(2, torch.device("cpu")).long().tolist() == want.tolist()


def test_vitdrop_lever_validates_and_lists_layers():
    """vitdrop=A:B drops SigLIP layers A..B-1 (2026-12-16): range checks, patches=all and no merge, digest."""
    from pi05_vllm.lossy import LossyConfig

    c = LossyConfig.parse("tokens=pool2,vitdrop=15:21")
    assert c.vit_dropped == frozenset(range(15, 21)) and LossyConfig().vit_dropped == frozenset()
    assert c.digest() != LossyConfig.parse("tokens=pool2").digest()
    assert LossyConfig.parse("tokens=pool2,vitdrop=none").digest() == LossyConfig.parse("tokens=pool2").digest()
    for bad in ("vitdrop=2:5", "vitdrop=15:27", "vitdrop=10:10", "vitdrop=3:16", "vitdrop=15-21",
                "vitdrop=15:21,patches=letterbox", "tokens=pool2,merge=vit:6,vitdrop=15:21"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def test_energy_distance_skips_matched_noise_pairs():
    """train_distill.energy_distance with pair=: model samples equal to the teacher samples they share noise with are
    a zero-loss point with no net outward push; including the matched pairs (the loss before 2026-12-16) made the
    loss negative there and its gradient spread the samples (one-pass adapters came out 7-11% too wide)."""
    import torch

    from pi05_train.train_distill import energy_distance

    g = torch.Generator().manual_seed(0)
    y = torch.randn(4000, 8, 3, generator=g, dtype=torch.float64)
    pick = torch.randperm(8, generator=g)[:4]
    out = {}
    for name, pair in (("fixed", pick), ("old", None)):
        x = y[:, pick].clone().requires_grad_(True)
        loss = energy_distance(x, y, pair=pair)
        loss.sum().backward()
        # against the distribution's centre (0): a spread parameter s of x = s * f(eps) moves x along x itself;
        # < 0: gradient descent spreads the samples (in expectation 0 for the fixed loss, -1/16 E|X - X'| / 2 for old)
        radial = (x.grad * x).sum(-1).mean()
        out[name] = (float(loss.mean()), float(radial))
    scale = float(energy_distance(y[:, :4], y[:, 4:]).abs().mean()) + 1e-3
    assert out["old"][0] < -0.1 and out["old"][1] < -0.05, out
    assert abs(out["fixed"][0]) < 0.02 and abs(out["fixed"][1]) < 0.2 * abs(out["old"][1]), (out, scale)


def test_vitpar_lever_validates_and_groups_layers():
    """vitpar=A:K runs SigLIP layers from A on side by side in groups of K (2026-12-16)."""
    from pi05_vllm.lossy import LossyConfig, vit_layer_groups

    c = LossyConfig.parse("tokens=pool2,vitpar=3:2")
    assert c.vit_par == (3, 2) and LossyConfig().vit_par is None
    assert c.digest() != LossyConfig.parse("tokens=pool2").digest()
    assert LossyConfig.parse("tokens=pool2,vitpar=none").digest() == LossyConfig.parse("tokens=pool2").digest()
    for par, steps in ((None, 27), ((3, 2), 15), ((3, 3), 11), ((4, 2), 16)):
        groups = vit_layer_groups(27, par)
        assert len(groups) == steps and [i for g in groups for i in g] == list(range(27))
    for bad in ("vitpar=2:2", "vitpar=3:1", "vitpar=3:4", "vitpar=26:2", "vitpar=3", "vitpar=3:2,patches=letterbox",
                "vitpar=3:2,vitdrop=15:21", "tokens=pool2,merge=vit:6,vitpar=3:2"):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)


def _tiny_siglip(layers: int = 7, dtype=None):
    """A Pi05Torch holding random SigLIP weights only (vision() reads nothing else)."""
    import torch

    from pi05_train.model import Pi05Torch

    g = torch.Generator().manual_seed(0)
    d, ff, p = 1152, 64, "vision_tower.vision_model."
    w = {p + "embeddings.patch_embedding.weight": torch.randn(d, 3, 14, 14, generator=g) * 0.02,
         p + "embeddings.patch_embedding.bias": torch.zeros(d),
         p + "embeddings.position_embedding.weight": torch.randn(256, d, generator=g) * 0.1,
         "multi_modal_projector.weight": torch.randn(8, d, generator=g) * d**-0.5, "multi_modal_projector.bias": torch.zeros(8)}
    norms = [p + "post_layernorm"]
    for i in range(layers):
        q = f"{p}encoder.layers.{i}."
        norms += [q + "layer_norm1", q + "layer_norm2"]
        for name, (n, k) in {"self_attn.q_proj": (d, d), "self_attn.k_proj": (d, d), "self_attn.v_proj": (d, d),
                             "self_attn.out_proj": (d, d), "mlp.fc1": (ff, d), "mlp.fc2": (d, ff)}.items():
            w[f"{q}{name}.weight"] = torch.randn(n, k, generator=g) * k**-0.5
            w[f"{q}{name}.bias"] = torch.randn(n, generator=g) * 0.01
    for n in norms:
        w[n + ".weight"], w[n + ".bias"] = torch.ones(d), torch.zeros(d)
    cfg = {"text_config": {"num_hidden_layers": 1}, "vision_config": {"num_hidden_layers": layers}, "action_horizon": 15,
           "action_dim": 32, "action_expert_config": {"hidden_size": 1024}}
    return Pi05Torch(device="cpu", dtype=dtype or torch.float32, weights=w, cfg=cfg)


def test_vision_side_by_side_layers():
    """model.vision(par=, prev=): a group is x + sum_j (layer_j(x_j) - x_j); with the same frame's layer inputs as prev it
    is the sequential model (what the prepared mode computes when nothing moved); gradients flow with checkpointing."""
    import torch

    m = _tiny_siglip()
    g = torch.Generator().manual_seed(1)
    a = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8, generator=g)
    rec: list = []
    seq = m.vision(a, record=rec)
    assert len(rec) == 7 and torch.equal(seq, m.vision(a))
    par = m.vision(a, par=(3, 2))
    assert not torch.allclose(par, seq, rtol=1e-3)
    x = rec[3]  # by hand: layers 0-2 in order, then (3, 4), (5, 6)
    for i, j in ((3, 4), (5, 6)):
        x = x + (m._vision_layer(i, x) - x) + (m._vision_layer(j, x) - x)
    p = "vision_tower.vision_model.post_layernorm."
    want = m.lin(torch.nn.functional.layer_norm(x, (1152,), m.w[p + "weight"], m.w[p + "bias"], 1e-6),
                 "multi_modal_projector", True)
    torch.testing.assert_close(par, want, rtol=1e-4, atol=1e-5)
    for k in (2, 3):
        torch.testing.assert_close(m.vision(a, par=(3, k), prev=rec), seq, rtol=1e-4, atol=1e-5)
    b = (a.int() + torch.randint(-3, 4, a.shape, generator=g)).clamp(0, 255).to(torch.uint8)  # a frame that changed a little
    sb = m.vision(b)
    assert (m.vision(b, par=(3, 3), prev=rec) - sb).norm() < 0.5 * (m.vision(b, par=(3, 3)) - sb).norm()
    name = "vision_tower.vision_model.encoder.layers.5.mlp.fc1.weight"
    m.w[name] = m.w[name].clone().requires_grad_(True)
    m.vision(a, par=(3, 2), checkpoint=True).sum().backward()
    assert m.w[name].grad.abs().sum() > 0
    for bad in (dict(par=(3, 2), drop={4}), dict(par=(3, 2), pool_at=3), dict(prev=rec), dict(par=(3, 2), record=[])):
        with pytest.raises(ValueError):
            m.vision(a, **bad)


def test_weight_average_follows_the_formula_and_restores_raw_weights():
    """train_distill.WeightAverage (--ema): warm-up decay, applied() swaps the averages in and the raw values back (also
    after an error), and the state round-trips for --resume."""
    import torch

    from pi05_train.train_distill import WeightAverage

    g = torch.Generator().manual_seed(0)
    p = [torch.randn(3, 4, generator=g).requires_grad_(True), torch.randn(5, generator=g).requires_grad_(True)]
    ema = WeightAverage(p, 0.9)
    want = [x.detach().clone() for x in p]
    for t in range(200):
        with torch.no_grad():
            for x in p:
                x.add_(torch.randn(x.shape, generator=g) * 0.1)
        d = min(0.9, (1 + t) / (10 + t))
        want = [d * a + (1 - d) * x.detach() for a, x in zip(want, p)]
        ema.update()
    raw = [x.detach().clone() for x in p]
    with pytest.raises(RuntimeError):
        with ema.applied():
            for x, w in zip(p, want):
                torch.testing.assert_close(x.detach(), w)
            raise RuntimeError
    assert all(torch.equal(x.detach(), r) for x, r in zip(p, raw)) and all(x.requires_grad for x in p)
    again = WeightAverage(p, 0.9)
    again.load_state_dict(ema.state_dict())
    assert again.t == 200 and all(torch.equal(a, b) for a, b in zip(again.avg, ema.avg))
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            WeightAverage(p, bad)


def test_lin4_weight_format():
    """ops/w4a8.py: packing is lossless, the codes are the documented E4M3 numbers (never an infinity or NaN code), the
    base search is no worse than no clipping, and the error is near NVFP4's."""
    import torch

    from pi05_vllm.ops.w4a8 import BASE_MAX, lin4_codes, lin4_dequantize, lin4_pack, lin4_quantize

    w = torch.randn(40, 256, generator=torch.Generator().manual_seed(0)) * 0.02
    w[3] = 0.0  # an all-zero row stays finite and tiny
    nib, base, ws = lin4_quantize(w, rows=16)
    words = lin4_pack(nib)
    assert words.shape == (40, 32) and words.dtype == torch.int32
    u = words.long() & 0xFFFFFFFF
    back = torch.stack([(u >> (8 * b + 4 * h)) & 15 for h in range(2) for b in range(4)], -1).reshape(40, 256)
    assert torch.equal(back.to(torch.uint8), nib)
    codes = lin4_codes(nib, base)
    raw = codes.view(torch.uint8).int()
    assert int(base.max()) <= BASE_MAX and bool(((raw & 0x7F) <= 0x7E).all())
    assert torch.equal(raw & 0x7F, base.repeat_interleave(16, 1).int() + 4 * (nib.int() & 7))
    q = lin4_dequantize(nib, base, ws)
    assert torch.equal(q, codes.float() * ws[:, None]) and bool(torch.isfinite(q).all()) and float(q[3].abs().max()) < 1e-9
    err = lambda x: float((x - w).norm() / w.norm())  # noqa: E731
    plain = lin4_dequantize(*lin4_quantize(w, tries=1))
    assert err(q) <= err(plain) and err(q) < 0.1, (err(q), err(plain))


def test_depth_kv_lever():
    """depth=kv:A.B.C: validation, the layer set, and the trainer's prefix: skip:N is kv:<the last N before the end>, and a
    K/V-only layer changes neither the layers before it nor its own K/V."""
    import torch

    from pi05_train.distill import lora_targets
    from pi05_vllm.lossy import LossyConfig

    assert LossyConfig.parse("depth=kv:2.3.9").kv_only_layers(18) == {2, 3, 9, 17}
    assert LossyConfig.parse("depth=skip:2").kv_only_layers(18) == {15, 16, 17} and LossyConfig().kv_only_layers(18) == {17}
    for bad in ("kv:0.2", "kv:3.2", "kv:2.2", "kv:", "kv:2,", "kv:2.3,freeze=img:12"):
        with pytest.raises(ValueError):
            LossyConfig.parse("depth=" + bad)
    with pytest.raises(ValueError):
        LossyConfig.parse("depth=kv:17").kv_only_layers(18)

    m = _tiny_prefix(6)
    h, pos = torch.randn(2, 5, 2048), torch.arange(5).float().expand(2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    full = m.prefix(h, pos, valid)
    for a, b in zip(m.prefix(h, pos, valid, skip=2), m.prefix(h, pos, valid, kv_only=frozenset({3, 4}))):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    got = m.prefix(h, pos, valid, kv_only=frozenset({2}))
    assert all(torch.equal(got[i][j], full[i][j]) for i in (0, 1, 2) for j in (0, 1))
    assert not torch.allclose(got[3][0], full[3][0])
    names = lora_targets(m, ["prefix"], kv_only=frozenset({2}))
    assert [n for n in names if ".2." in n] == ["prefix_lm.layers.2.self_attn.k_proj", "prefix_lm.layers.2.self_attn.v_proj"]
    assert lora_targets(m, ["prefix"], 2) == lora_targets(m, ["prefix"], kv_only=frozenset({3, 4}))


def _tiny_prefix(n_layers: int):
    """Pi05Torch's prefix pass on random narrow-MLP weights (no checkpoint)."""
    import torch

    from pi05_train.model import Pi05Torch

    g = torch.Generator().manual_seed(0)
    m = Pi05Torch.__new__(Pi05Torch)
    m.L, m.VL, m.lora, m.dtype, m.w = n_layers, 0, {}, torch.float32, {}
    for i in range(n_layers):
        p = f"prefix_lm.layers.{i}."
        for n, (o, k) in {"self_attn.q_proj": (2048, 2048), "self_attn.k_proj": (256, 2048),
                          "self_attn.v_proj": (256, 2048), "self_attn.o_proj": (2048, 2048), "mlp.gate_proj": (64, 2048),
                          "mlp.up_proj": (64, 2048), "mlp.down_proj": (2048, 64)}.items():
            m.w[p + n + ".weight"] = torch.randn(o, k, generator=g) / k**0.5
        for n in ("input_layernorm", "post_attention_layernorm"):
            m.w[p + n + ".weight"] = torch.ones(2048)
    return m


def test_modal_rerun_resumes_in_place_of_init_adapter(tmp_path):
    """scripts/modal_app._resume: a preempted training step continues from its own save, dropping an --init-adapter
    start (train_distill refuses both); without a save the command is unchanged."""
    import ast

    src = (ROOT / "scripts/modal_app.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_resume")
    ns = {"pathlib": pathlib, "WORK": str(tmp_path)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "modal_app._resume", "exec"), ns)
    cmd = ["python", "-m", "pi05_train.train_distill", "--mode", "lora", "--init-adapter", "results/train/a/adapter.pt",
           "--out", "results/train/b", "--rank", "32"]
    assert ns["_resume"](list(cmd)) == (cmd, "")
    (tmp_path / "results/train/b").mkdir(parents=True)
    (tmp_path / "results/train/b/adapter.pt").write_bytes(b"")
    out, ck = ns["_resume"](list(cmd))
    assert ck == str(tmp_path / "results/train/b/adapter.pt")
    assert "--init-adapter" not in out and "results/train/a/adapter.pt" not in out
    assert out[-2:] == ["--resume", ck] and out[:5] == cmd[:5] and out[5:-2] == cmd[7:]


def test_bias_correct_folds_the_dev_offset_into_the_output_bias(tmp_path):
    """scripts/bias_correct.py: the dev offset (candidate - null, clean and perturbed weighted equally) is added to
    expert.action_out_proj.bias in normalised units for the chosen dims; every other tensor and file is unchanged.
    The sign rests on one pass being x = noise - v (euler1's single step is -1)."""
    import subprocess
    import sys

    import torch
    from safetensors.torch import load_file, save_file

    from pi05_vllm.sampler import get_schedule

    assert list(get_schedule("euler1").steps) == [-1.0]
    src = tmp_path / "ck"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"norm_stats_file": "norm_stats.json"}))
    q01 = np.linspace(-1.0, -0.3, 8).tolist() + [0.0] * 24
    q99 = np.linspace(0.5, 1.9, 8).tolist() + [1.0] * 24
    (src / "norm_stats.json").write_text(json.dumps({"norm_stats": {"actions": {"q01": q01, "q99": q99},
                                                                    "state": {"q01": q01, "q99": q99}}}))
    shard = "model-00001-of-00001.safetensors"
    bias = torch.linspace(-0.02, 0.02, 32).to(torch.bfloat16)
    other = torch.randn(4, 3).to(torch.bfloat16)
    save_file({"expert.action_out_proj.bias": bias, "x.weight": other}, str(src / shard), metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "expert.action_out_proj.bias": shard, "x.weight": shard}}))
    rng = np.random.default_rng(0)
    null = rng.normal(size=(6, 5, 15, 8)).astype(np.float32)
    off_clean, off_pert = np.linspace(0.01, 0.08, 8), np.linspace(-0.02, 0.05, 8)
    cand = null.copy()
    kind = np.asarray(["clean"] * 3 + ["blur"] * 3)
    cand[:3, :, :8] += off_clean
    cand[3:, :, :8] += off_pert
    cand[:, :, 8:] += 5.0  # beyond the executed horizon: ignored
    meta = {"episode": np.arange(6), "kind": kind, "frame": np.arange(6)}
    np.savez(tmp_path / "cand.npz", robot=cand, **meta)
    np.savez(tmp_path / "null.npz", robot=null, **meta)
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/bias_correct.py"), "--model", str(src), "--out", str(out),
                    "--cand", str(tmp_path / "cand.npz"), "--null", str(tmp_path / "null.npz")],
                   check=True, capture_output=True, cwd=ROOT)
    t = load_file(str(out / shard))
    assert torch.equal(t["x.weight"], other)
    half = (np.asarray(q99[:8]) - np.asarray(q01[:8]) + 1e-6) / 2
    want = bias.float().clone()
    want[:7] += torch.tensor(((off_clean + off_pert) / 2 / half)[:7], dtype=torch.float32)
    assert torch.allclose(t["expert.action_out_proj.bias"].float(), want.to(torch.bfloat16).float())
    assert torch.equal(t["expert.action_out_proj.bias"][7:], bias[7:])
    for f in ("config.json", "norm_stats.json", "model.safetensors.index.json"):
        assert (out / f).read_bytes() == (src / f).read_bytes()
    rep = json.loads((out / "bias_correction.json").read_text())
    assert rep["dims"] == [0, 1, 2, 3, 4, 5, 6]
    assert abs(rep["offset_robot"]["j7"] - (off_clean[6] + off_pert[6]) / 2) < 1e-6


# ==============================================================================
# Section 6: Experimental Prepared, Difference, & Derivative Policies
# ==============================================================================


def test_bridge_cells_and_zero_start():
    """The prepared track's network: cells() and its inverse, the engine's row permutation, and no effect at the start."""
    import dataclasses

    import torch

    from pi05_train.bridge import BridgeConfig, BridgeNet, cells, uncells

    x = torch.randn(2, 512, 3)
    assert torch.equal(uncells(cells(x, 2), 2), x)
    rows = torch.arange(512).view(2, 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(-1)  # pi05_vllm/prepared.py
    assert torch.equal(x[:, rows].reshape(2, 128, 12), cells(x, 2))
    cfg = BridgeConfig(width=64, depth=1, heads=4, layers=2, vit_dim=8, text_dim=16, expert_dim=32)
    net = BridgeNet(cfg)
    f = torch.randn(2, 2, 512, 8)
    dk, dv, cond = net(f[0], f[1], net.stale_tokens(torch.randn(2, 128, 48)), torch.randn(2, 8), torch.randn(2, 8))
    assert dk.shape == dv.shape == (2, 2, 512, 256) and cond.shape == (2, 32)
    assert not dk.any() and not dv.any() and not cond.any()
    # the second design: only the last layer corrected, the predicted state as a third input, no state token
    net = BridgeNet(dataclasses.replace(cfg, kv_from=1, predict=True, state_token=False))
    s = [torch.randn(2, 8) for _ in range(3)]
    dk, dv, cond = net(f[0], f[1], net.stale_tokens(torch.randn(2, 128, 48)), *s)
    assert dk.shape == dv.shape == (1, 2, 512, 256) and cond.shape == (2, 32) and not dk.any()


def test_predicted_state():
    import numpy as np

    from pi05_vllm.openpi_compat import predict_state

    s2, s1 = np.array([0.0] * 7 + [0.7]), np.array([0.1] * 7 + [0.9])
    assert np.allclose(predict_state(s1, s2), [0.2] * 7 + [1.0])  # the gripper stays within [0, 1]
    assert np.array_equal(predict_state(s1, s1), s1)  # an episode's first frames have no motion yet


def test_prompt_alignment_for_stale_prefixes():
    from bench.stale_probe import align

    assert align([1, 2, 3], [1, 2, 3]) == [0, 1, 2]
    assert align([1, 2, 9, 9, 5, 6], [1, 2, 8, 5, 6]) == [0, 1, 2, 2, 3, 4]
    assert align([1, 2, 8, 5, 6], [1, 2, 9, 9, 5, 6]) == [0, 1, 2, 4, 5]


def test_bridge_training_pairs_and_augment(tmp_path):
    """b3's training data: earlier frames from 4 steps back with the prompt unchanged, and changed newest images."""
    import io

    import numpy as np
    import pytest
    import torch
    from PIL import Image

    from pi05_train.train_bridge import Pairs, augment
    from scripts.fetch_droid_train import pack

    ck = ROOT / "checkpoints/pi05_droid_vllm"
    if not (ck / "paligemma_tokenizer.model").exists():
        pytest.skip("needs the converted checkpoint's tokenizer")

    def jpeg(level):
        buf = io.BytesIO()
        Image.fromarray(np.full((180, 320, 3), level, np.uint8)).save(buf, format="JPEG")
        return buf.getvalue()

    src = np.asarray([f"droid_101-train.tfrecord-00007-of-02048#0@{t}/50" for t in (10, 20)])

    def shard(name, level, joint, **extra):
        d = tmp_path / name
        d.mkdir()
        blob, off = pack([jpeg(level), jpeg(level + 10)])
        np.savez(d / "00007.npz", ext_jpeg=blob, ext_off=off, wrist_jpeg=blob, wrist_off=off, joint=np.full((2, 7), joint),
                 gripper=np.zeros((2, 1)), source=src, **extra)

    shard("set", 200, 0.4, prompt=np.asarray(["pick up the cup", "open the drawer"]))
    shard("set_prev", 100, 0.3)
    shard("set_prev4", 30, 0.0)
    (tmp_path / "set_hist").mkdir()
    np.savez(tmp_path / "set_hist/00007.npz", source=src,
             state=np.stack([np.stack([np.r_[np.full(7, x), 0.0] for x in (0.4, 0.3, 0.2, 0.1)])] * 2))
    near = Pairs([str(tmp_path / "set")], ck, predict=True)
    far = Pairs([str(tmp_path / "set")], ck, predict=True, far=1.0, far_lag=4)
    assert near.usable(range(2)) == far.usable(range(2)) == [0, 1]
    a, b = near[0], far[0]
    assert abs(int(a["old"][0, 112, 112, 0]) - 100) <= 2 and abs(int(b["old"][0, 112, 112, 0]) - 30) <= 2
    assert np.array_equal(a["new"], b["new"]) and a["ids"] == b["ids"] and a["ids_new"] == b["ids_new"]  # the prompts match
    assert np.array_equal(a["s_pred"], b["s_pred"]) and np.array_equal(a["s_pred"], a["s_new"])  # 2 * 0.3 - 0.2 = 0.4
    assert (b["s_old"][:7] != a["s_old"][:7]).any()
    with pytest.raises(ValueError):
        Pairs([str(tmp_path / "set")], ck, far=0.5)  # the prompt would hold the far frame's state
    with pytest.raises(ValueError):
        Pairs([str(tmp_path / "set")], ck, predict=True, far=0.5, far_lag=3)  # no such files

    gen = torch.Generator().manual_seed(0)
    x = torch.from_numpy(np.stack([a["new"]] * 40))
    y, used = augment(x, 0.0, gen)
    assert torch.equal(x, y) and not used.any()
    y, used = augment(x, 0.5, gen)
    changed = (y != x).flatten(1).any(1)
    assert torch.equal(changed, used) and 8 <= int(used.sum()) <= 32
    black = x[0, 0].amax(-1) == 0
    assert black.any() and not y[:, :, black].any()  # the letterbox stays black


def test_prepared_change_check_and_fallback():
    """The check that sends sudden changes to the full model, and when call_or_full() uses it."""
    import time

    import numpy as np

    from pi05_vllm.change import change, content_rows, sharpness
    from pi05_vllm.perturb import perturb_image
    from pi05_vllm.prepared import PreparedLane

    rng = np.random.default_rng(0)
    x = np.zeros((2, 224, 224, 3), np.uint8)
    x[:, 49:175] = np.kron(rng.integers(40, 200, (2, 18, 32, 3)), np.ones((1, 7, 7, 1)))
    x[:, 49:175] = x[:, 49:175] + rng.integers(0, 12, (2, 126, 224, 3))
    rows = [content_rows(i) for i in x]
    assert rows == [(49, 175)] * 2 and content_rows(np.zeros((224, 224, 3), np.uint8)) == (0, 224)
    s = sharpness(x, rows)
    assert np.allclose(s, sharpness(x)) and change(s, s) == 0.0
    g = (x[0, 49:175].astype(float) * [1, 2, 1]).sum(-1)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    assert np.isclose(s[0], np.abs(lap).mean())
    for kind in ("brightness", "contrast", "blur"):
        y = x.copy()
        y[1, 49:175] = perturb_image(x[1, 49:175], kind, np.random.default_rng(1))  # one camera is enough
        assert change(sharpness(y, rows), s) > 0.08, kind
    assert change(sharpness(np.zeros_like(x), rows), s) > 1.0  # a camera that goes black

    lane = object.__new__(PreparedLane)
    lane.rows, lane.sharp_old, lane.prepared_at = rows, s, time.perf_counter()
    lane._launch, lane._finish = lambda *a: None, lambda: "fast"
    assert lane.call_or_full(x, None, None, lambda: "full", max_age=60) == ("fast", "")
    assert lane.call_or_full(y, None, None, lambda: "full", max_age=60) == ("full", "change")
    assert lane.call_or_full(x, None, None, lambda: "full", max_age=60) == ("full", "age")  # full() used the K/V stash
    lane.prepared_at = time.perf_counter() - 1.0
    assert lane.call_or_full(x, None, None, lambda: "full") == ("full", "age")


def test_prepared_own_expert_shares_everything_else():
    """The prepared policy's expert: its own linears, the engine's other tensors, and the engine's expert untouched."""
    import torch
    from torch import nn

    from pi05_vllm.prepared import own_expert

    class Block(nn.Module):
        def __init__(self, **sizes):
            super().__init__()
            for k, (i, o) in sizes.items():
                setattr(self, k, nn.Linear(i, o, bias=False, dtype=torch.bfloat16))

    class Expert(nn.Module):
        use_fused_epilogues = splitk_rope = False

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.ModuleDict({}) for _ in range(2))
            for layer in self.layers:
                layer.self_attn, layer.mlp = Block(qkv_proj=(8, 12), o_proj=(4, 8)), Block(gate_up_proj=(8, 32), down_proj=(16, 8))
            self.action_in_proj = nn.Linear(3, 8)
            self.register_buffer("ada_table", torch.zeros(2))

    a = Expert()
    before = {k: v.clone() for k, v in a.state_dict().items()}
    new = {}
    for i in range(2):
        p = f"expert.layers.{i}."
        for n, shape in (("self_attn.q_proj", (4, 8)), ("self_attn.k_proj", (4, 8)), ("self_attn.v_proj", (4, 8)),
                         ("self_attn.o_proj", (8, 4)), ("mlp.gate_proj", (16, 8)), ("mlp.up_proj", (16, 8)), ("mlp.down_proj", (8, 16))):
            new[f"{p}{n}.weight"] = torch.randn(shape, dtype=torch.bfloat16)
    b = own_expert(a, new, fp8_mlp=False)
    b.ada_table, b.cond = torch.ones(2), torch.ones(1)
    assert all(torch.equal(v, before[k]) for k, v in a.state_dict().items()) and not hasattr(a, "cond")
    assert b.action_in_proj is a.action_in_proj
    p = "expert.layers.1."
    assert torch.equal(b.layers[1].self_attn.qkv_proj.weight, torch.cat([new[f"{p}self_attn.{x}_proj.weight"] for x in "qkv"]))
    assert torch.equal(b.layers[1].mlp.gate_up_proj.weight, torch.cat([new[f"{p}mlp.{x}_proj.weight"] for x in ("gate", "up")]))
    q = own_expert(a, new, fp8_mlp=True)
    assert q.layers[0].mlp.down_proj._pi05_kernel.fmt == "fp8_channel" and q.layers[0].self_attn.o_proj._pi05_kernel is None
    assert getattr(a.layers[0].mlp.down_proj, "_pi05_kernel", None) is None
    try:
        own_expert(a, {**new, "expert.norm.weight": torch.zeros(1)}, False)
        raise AssertionError("an unknown tensor was accepted")
    except ValueError:
        pass


def test_difference_student_alignment():
    """The difference policy: rows line up one step apart, gradients reach the masters through both frames, and an unchanged
    frame returns the finished actions if the model ignores a row's position (the real one does not)."""
    import types

    import torch

    from pi05_train.train_diff import DiffStudent

    st = object.__new__(DiffStudent)
    st.time, seen = 0.7, {}
    w = torch.tensor(2.0, requires_grad=True)

    def prefix(imgs, ids, checkpoint=False):
        return imgs, torch.ones(len(ids), 1, dtype=torch.bool), torch.zeros(len(ids))

    def velocity(kv, valid, pos0, x, t):
        seen["x"], seen["t"] = x, t
        return w * kv[:, None, None, None] + 0.5 * x  # each frame adds its own constant; otherwise a function of the row's input

    st.prefix, st.m = prefix, types.SimpleNamespace(velocity=velocity)
    x_old, noise, ids = torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 4), [[1], [2]]
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([1.5, -1.0])
    assert torch.allclose(st.correct(x_old, noise, a, ids, a, ids), x_old[:, :, 1:], atol=1e-6)
    y = st.correct(x_old, noise, b, ids, a, ids)
    assert torch.allclose(y, x_old[:, :, 1:] - 0.7 * 2.0 * (b - a)[:, None, None, None], atol=1e-5)
    x_t = 0.3 * x_old + 0.7 * noise
    assert torch.allclose(seen["x"][:2, :, :5], x_t[:, :, 1:]) and torch.equal(seen["x"][2:], x_t)  # newest frame first
    assert torch.allclose(seen["t"], torch.full((4, 3), 0.7))
    y.sum().backward()
    assert torch.isclose(w.grad, -0.7 * (b - a).sum() * 3 * 5 * 4, atol=1e-3)


def test_difference_student_mean_change():
    """--mean: all samples of a group move together, by the mean of their own corrections (avg) or by one pass on their mean (input);
    the loss sees only the frame's mean, and --calm raises the weight of frames whose samples agree."""
    import types

    import numpy as np
    import torch

    from pi05_train.train_diff import DiffStudent, mean_loss, out_of_cloud
    from scripts import dist_gate

    st = object.__new__(DiffStudent)
    st.time, st.group, seen = 0.7, 4, {}
    st.prefix = lambda imgs, ids, checkpoint=False: (imgs, torch.ones(len(ids), 1, dtype=torch.bool), torch.zeros(len(ids)))

    def velocity(kv, valid, pos0, x, t):
        seen["x"] = x
        return kv[:, None, None, None] * torch.tanh(x)  # nonlinear in the row's input

    st.m = types.SimpleNamespace(velocity=velocity)
    x_old, noise, ids = torch.randn(2, 8, 6, 4), torch.randn(2, 8, 6, 4), [[1], [2]]
    args = (x_old, noise, torch.tensor([1.5, -1.0]), ids, torch.tensor([1.0, 2.0]), ids)
    own = st.correct(*args) - x_old[:, :, 1:]
    st.mean = "avg"
    got = st.correct(*args) - x_old[:, :, 1:]
    assert torch.allclose(got[:, :4], own[:, :4].mean(1, keepdim=True).expand(-1, 4, -1, -1), atol=1e-6)
    assert torch.allclose(got[:, 4:], own[:, 4:].mean(1, keepdim=True).expand(-1, 4, -1, -1), atol=1e-6)
    st.mean = "input"
    got = st.correct(*args) - x_old[:, :, 1:]
    assert seen["x"].shape == (4, 2, 6, 4) and torch.allclose(seen["x"][2:, 0], 0.3 * x_old[:, :4].mean(1), atol=1e-6)
    assert torch.allclose(got[:, 0], got[:, 3], atol=1e-6) and not torch.allclose(got[:, 0], got[:, 4], atol=1e-3)

    y = torch.randn(2, 8, 14, 32) * torch.tensor([0.1, 2.0])[:, None, None, None]
    assert mean_loss(y + y.flip(1) - y, y, 8) < 1e-12  # the same samples in another order: no loss
    off, typical = torch.full_like(y, 0.3), torch.ones(8)
    one = lambda f, calm: mean_loss((y + off)[f: f + 1], y[f: f + 1], 8, typical, calm)  # noqa: E731
    assert torch.isclose(mean_loss(y + off, y, 8), torch.tensor(0.09), atol=1e-5) and one(0, 0.1) > 10 * one(1, 0.1)

    ref, null, cand = (torch.randn(5, 64, 8, 8) for _ in range(3))
    cand = cand * 1.5
    pf = dist_gate.per_frame(*(v.numpy().astype(float) for v in (ref, cand)), dist_gate.seed_std(ref.numpy().astype(float)), False,
                             null.numpy().astype(float))
    assert np.allclose(out_of_cloud(cand, ref, null).numpy(), pf["ooc_c"] - pf["ooc_n"], atol=1e-6)


def test_difference_lane_matches_the_training_side():
    """pi05_vllm/difference.py's two infer() calls and stored array give DiffStudent.correct()'s actions."""
    import types

    import numpy as np
    import pytest
    import torch

    from pi05_train.train_diff import DiffStudent
    from pi05_vllm.difference import DifferenceLane
    from pi05_vllm.sampler import get_schedule

    s = get_schedule("once070")
    assert (s.times, s.steps, s.betas) == ((0.7,), (-1.0,), (0.0,))
    rng = np.random.default_rng(0)
    img = [np.full((2, 224, 224, 3), v, np.uint8) for v in (100, 130)]

    def v_small(x, level):  # any function of the frame, the row's input and its position, as the expert's
        return np.tanh(x) * 0.5 + level / 100.0 + 0.1 * np.arange(len(x), dtype=np.float32)[:, None]

    def small_infer(im, ids, noise, during=None):
        during and during()
        return noise - v_small(noise, float(im[0][0, 0, 0]))

    full = types.SimpleNamespace(infer=lambda im, ids, noise: 0.3 * noise + im[0][0, 0, 0] / 200.0)
    small = types.SimpleNamespace(infer=small_infer, schedule="once070", head=None, lossy=types.SimpleNamespace(noise_scale=1.0))
    lane, noise = DifferenceLane(full, small, 0.7), rng.standard_normal((6, 4)).astype(np.float32)
    with pytest.raises(RuntimeError):
        lane.call(img[1], [1])  # nothing prepared
    strict = types.SimpleNamespace(infer=lambda im, ids, noise: noise + 7.0)
    assert lane.call_or_full(img[1], [1], noise, strict)[1] == "age"
    lane.prepare(img[0], [1], noise)
    got = lane.call(img[1], [1])
    x, why = lane.call_or_full(img[1], [1], noise, strict, max_age=60.0)  # two flat images: no change in sharpness
    assert why == "" and lane.moved == 0.0 and np.array_equal(x, got)
    noisy = rng.integers(0, 255, (2, 224, 224, 3), np.uint8)
    x, why = lane.call_or_full(noisy, [1], noise, strict, max_age=60.0)
    assert why == "change" and np.array_equal(x, noise + 7.0)
    assert lane.call_or_full(img[1], [1], noise, strict, max_age=0.0)[1] == "age"
    for x in (full, small):  # 2 noises for one pair of frames, as the R1 sampler draws them
        x.infer_many = lambda im, ids, noises, one=x.infer: np.stack([one(im, ids, noise=z) for z in noises])
    many = lane.sample_many(img[0], [1], img[1], [1], np.stack([noise, noise[::-1]]))
    assert np.allclose(many[0], got, atol=1e-6) and not np.allclose(many[1], got, atol=1e-2)
    lane_m, group = DifferenceLane(full, small, 0.7, mean="input"), rng.standard_normal((2, 6, 4)).astype(np.float32)
    lane_m.prepare(img[0], [1], group)  # the change of two noises' mean, added to the first one's actions
    got_m = lane_m.call(img[1], [1])
    assert np.allclose(lane_m.sample_many(img[0], [1], img[1], [1], group, group=2)[0], got_m, atol=1e-6)
    e = np.roll(noise, 1, axis=0)
    x_old = full.infer(img[0], [1], e)
    st = object.__new__(DiffStudent)
    st.time = 0.7
    st.prefix = lambda imgs, ids, checkpoint=False: (imgs.float()[:, 0, 0, 0, 0], torch.ones(2, 1, dtype=torch.bool), torch.zeros(2))
    st.m = types.SimpleNamespace(velocity=lambda kv, valid, pos0, x, t: torch.tanh(x) * 0.5 + kv[:, None, None, None] / 100.0
                                 + 0.1 * torch.arange(x.shape[2])[:, None])
    frames = (torch.from_numpy(img[1])[None], [[1]], torch.from_numpy(img[0])[None], [[1]])
    want = st.correct(*(torch.from_numpy(a)[None, None] for a in (x_old, e)), *frames)[0, 0].numpy()
    assert np.allclose(got, want, atol=1e-5)
    st.mean, st.group, eg = "input", 2, np.roll(group, 1, axis=1)
    want = st.correct(torch.from_numpy(np.stack([full.infer(img[0], [1], z) for z in eg]))[None], torch.from_numpy(eg)[None], *frames)
    assert np.allclose(got_m, want[0, 0].numpy(), atol=1e-5)
    with pytest.raises(ValueError):
        DifferenceLane(full, small, 0.5)  # the lane's schedule is another time's


def test_layer_reuse_across_frames():
    """pi05_train/reuse.py: all layers give the model's own passes, an unchanged frame gives them with any set of layers, skipped layers
    get gradients through the earlier frame, and prompt rows are matched by token."""
    import torch

    from pi05_train import reuse as R

    assert R.parse("0:27:2/0:16:2", 27, 16) == (frozenset(range(0, 27, 2)), frozenset(range(0, 16, 2)))
    assert R.parse(":/:", 3, 2) == (frozenset(range(3)), frozenset(range(2)))
    assert R.row_map([7, 1, 2, 9], [7, 1, 5, 2, 9], 2, 8, 6)[:4] == [0, 1, 2, 3]
    assert R.row_map([7, 1, 2, 9], [7, 1, 5, 2, 9], 2, 8, 6)[5:] == [4, 5, 5]  # tokens 2 and 9, then padding
    assert R.row_map([7, 8, 9], [7, 9], 1, 3, 4) == [0, 1, 3]

    m = _tiny_siglip()
    g = torch.Generator().manual_seed(0)
    a, b = (torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8, generator=g) for _ in range(2))
    with torch.no_grad():
        added = []
        full = R.vision(m, a, record=added)
        assert torch.equal(full, m.vision(a)) and len(added) == m.VL
        assert torch.allclose(R.vision(m, a, frozenset([1, 4]), added), full, atol=1e-4)
        assert torch.allclose(R.vision(m, b, frozenset(range(m.VL)), added), m.vision(b), atol=1e-6)
        assert not torch.allclose(R.vision(m, b, frozenset([1, 4]), added), m.vision(b), atol=1e-3)

    m, h = _tiny_prefix(4), torch.randn(2, 6, 2048, generator=g)
    pos, valid = torch.arange(6).float().expand(2, -1), torch.tensor([[True] * 6, [True] * 5 + [False]])
    for skip in (0, 1):
        n, added = m.L - 1 - skip, []
        with torch.no_grad():
            want = m.prefix(h, pos, valid, skip=skip)
            got = R.gemma(m, h, pos, valid, skip, record=added)
            assert len(added) == n and all(torch.equal(x, y) for p, q in zip(got, want) for x, y in zip(p, q))
            same = torch.arange(h.shape[1]).expand(len(h), -1)
            got = R.gemma(m, h, pos, valid, skip, frozenset([0]), added, same)
            assert all(torch.allclose(x, y, atol=1e-4) for p, q in zip(got, want) for x, y in zip(p, q))
    w = h.clone().requires_grad_(True)
    added = []
    R.gemma(m, w, pos, valid, 0, record=added, checkpoint=True)
    R.gemma(m, h + 0.1, pos, valid, 0, frozenset([0]), added, same, checkpoint=True)[-1][0].sum().backward()
    assert w.grad is not None and float(w.grad.abs().sum()) > 0


def test_fakequant_install_splits_fused_weights_and_quantises_inputs(monkeypatch, tmp_path):
    """pi05_train/fakequant.py (strict 5 ms plan, stage 2): an artifact's fused gate_up weights land on the
    checkpoint's gate / up names, the recipe's activation quantisation runs on their inputs with straight-through
    gradients, and reference() restores the original weights and plain linears."""
    import torch
    import torch.nn.functional as F

    from pi05_train import fakequant
    from pi05_vllm import quant_apply as qa
    from pi05_vllm.quant_formats import act_fake_quant

    torch.manual_seed(0)
    m = _tiny_gemma(L=2, mlp=128)
    m.dir, m.cfg, m._cond_cache = tmp_path, {"text_config": {"num_hidden_layers": 2}}, {}
    gu = torch.randn(256, 2048) * 0.02
    meta = {"recipe": {"transforms": {}, "act": {"prefix_mlp_in": "fp8_token"}}, "checkpoint": str(tmp_path)}
    monkeypatch.setattr(qa, "read_meta", lambda name: meta)
    monkeypatch.setattr(qa, "artifact_tensors",
                        lambda name, cfg: (meta, {"prefix_lm.layers.1.mlp.gate_up_proj.weight": gu}))
    p = "prefix_lm.layers.1.mlp."
    ref_gate, ref_down = m.w[p + "gate_proj.weight"], m.w[p + "down_proj.weight"]
    info = fakequant.install(m, "toy")
    assert info["weights"] == 2 and info["act_quantised"] == 4 and info["extra_bias"] == 0
    assert torch.equal(m.w[p + "gate_proj.weight"], gu[:128]) and torch.equal(m.w[p + "up_proj.weight"], gu[128:])
    assert m.w[p + "down_proj.weight"] is ref_down  # unchanged tensors are shared
    x = torch.randn(3, 2048, requires_grad=True)
    y = m.lin(x, p + "gate_proj")
    assert torch.allclose(y, F.linear(act_fake_quant(x.detach(), "fp8_token"), gu[:128]))
    assert not torch.allclose(y, F.linear(x, gu[:128]))
    assert torch.allclose(m.lin(x, p + "up_proj"), F.linear(act_fake_quant(x.detach(), "fp8_token"), gu[128:]))
    y.sum().backward()
    assert torch.allclose(x.grad, gu[:128].sum(0).expand(3, -1), atol=1e-5)  # straight through (fp32 sum order)
    h = torch.randn(3, 128)
    assert torch.allclose(m.lin(h, p + "down_proj"), F.linear(h, ref_down))  # no activation format: plain
    with fakequant.reference(m):
        assert m.w[p + "gate_proj.weight"] is ref_gate and "lin" not in m.__dict__
        assert torch.allclose(m.lin(x, p + "gate_proj"), F.linear(x, ref_gate))
    assert "lin" in m.__dict__ and torch.equal(m.w[p + "gate_proj.weight"], gu[:128])


def test_lora_kv_tower_covers_only_the_kv_only_layers():
    """distill.lora_targets tower "kv" (strict 5 ms plan, stage 3): k and v of the layers depth=skip:N / kv:A.B.C leave
    K/V-only, and of the last layer; nothing of the full layers."""
    from pi05_train.distill import lora_targets

    m = _tiny_gemma(L=6)
    names = lora_targets(m, ["kv"], skip=2)
    assert names == [f"prefix_lm.layers.{i}.self_attn.{s}_proj" for i in (3, 4, 5) for s in "kv"]
    names = lora_targets(m, ["kv"], skip=0, kv_only=frozenset([1]))
    assert names == [f"prefix_lm.layers.{i}.self_attn.{s}_proj" for i in (1, 5) for s in "kv"]


def test_difference_student_derivative():
    """--derivative: the newest frame enters only through its first layers, as a central difference around the earlier frame, with the prepared
    prompt; on a model that is linear in them it is the plain difference policy."""
    import types

    import torch

    from pi05_train.train_diff import DiffStudent, calm_loss, capped, weighted_mse

    st = object.__new__(DiffStudent)
    st.time, st.cut, st.dstep, asked = 0.7, 14, 0.5, []

    def rest(h, ids, checkpoint=False):
        asked.append(list(ids))
        n = len(ids)
        return [(h.view(n, 2, -1).mean(dim=(1, 2)), torch.zeros(n))], torch.ones(n, 1, dtype=torch.bool), torch.zeros(n)

    st.hidden, st.rest = lambda imgs, checkpoint=False: imgs.float(), rest
    power = 1
    st.m = types.SimpleNamespace(velocity=lambda kv, valid, pos0, x, t: kv[0][0][:, None, None, None] ** power * 0.1 + 0.5 * x)
    new, old = torch.randn(2, 2, 4, 3), torch.randn(2, 2, 4, 3)
    x_old, noise = torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 4)
    got = st.correct(x_old, noise, new, [["new"], ["new"]], old, [["old"], ["old"]])
    mean = lambda v: v.mean(dim=(1, 2, 3))[:, None, None, None]  # noqa: E731
    assert torch.allclose(got, x_old[:, :, 1:] - 0.7 * 0.1 * (mean(new) - mean(old)), atol=1e-5)
    assert asked == [[["old"], ["old"]] * 3]
    power = 2
    got = st.correct(x_old, noise, new, [["new"], ["new"]], old, [["old"], ["old"]])
    assert torch.allclose(got, x_old[:, :, 1:] - 0.7 * 0.1 * 2 * mean(old) * (mean(new) - mean(old)), atol=1e-5)

    x, sd = torch.ones(1, 1, 8, 8), torch.full((8,), 0.5)
    assert torch.isclose(((capped(x, 0 * x, sd, 5.0) / sd) ** 2).sum().sqrt(), torch.tensor(5.0)) and torch.equal(capped(x, 0 * x, sd, 50.0), x)
    y = torch.randn(2, 4, 14, 32)
    one = torch.ones(8)
    flat = y[:, :1].expand(-1, 4, -1, -1)  # no variance across noises: every frame divided by calm alone
    assert torch.isclose(calm_loss(y + 0.3, y, flat, 8, one, 0.5), weighted_mse(y + 0.3, y, 8) / 0.5, atol=1e-5)


def _tiny_policy(layers: int = 3, vit: int = 4, width: int = 64):
    """A whole Pi05Torch with small random weights: SigLIP, projector, Gemma and the action expert."""
    import torch

    from pi05_train.model import Pi05Torch

    g = torch.Generator().manual_seed(3)
    w = dict(_tiny_siglip(vit).w)
    rnd = lambda out, inp: torch.randn(out, inp, generator=g) * inp**-0.5  # noqa: E731
    w["multi_modal_projector.weight"], w["multi_modal_projector.bias"] = rnd(2048, 1152), torch.zeros(2048)
    w["prefix_lm.embed_tokens.weight"] = torch.randn(50, 2048, generator=g) * 2048**-0.5
    for tower, d in (("prefix_lm", 2048), ("expert", width)):
        for i in range(layers):
            q = f"{tower}.layers.{i}."
            for name, (n, k) in {"self_attn.q_proj": (2048, d), "self_attn.k_proj": (256, d), "self_attn.v_proj": (256, d),
                                 "self_attn.o_proj": (d, 2048), "mlp.gate_proj": (96, d), "mlp.up_proj": (96, d), "mlp.down_proj": (d, 96)}.items():
                w[f"{q}{name}.weight"] = rnd(n, k)
            for n in ("input_layernorm", "post_attention_layernorm"):
                if tower == "prefix_lm":
                    w[f"{q}{n}.weight"] = 0.1 * torch.randn(d, generator=g)
                else:
                    w[f"{q}{n}.dense.weight"], w[f"{q}{n}.dense.bias"] = rnd(3 * d, d), 0.5 * torch.randn(3 * d, generator=g)
    w["expert.norm.dense.weight"], w["expert.norm.dense.bias"] = rnd(3 * width, width), 0.1 * torch.randn(3 * width, generator=g)
    for name, (n, k) in {"time_mlp_in": (width, width), "time_mlp_out": (width, width), "action_in_proj": (width, 32),
                         "action_out_proj": (32, width)}.items():
        w[f"expert.{name}.weight"], w[f"expert.{name}.bias"] = rnd(n, k), 0.1 * torch.randn(n, generator=g)
    cfg = {"text_config": {"num_hidden_layers": layers}, "vision_config": {"num_hidden_layers": vit}, "action_horizon": 15,
           "action_dim": 32, "action_expert_config": {"hidden_size": width}}
    return Pi05Torch(device="cpu", dtype=torch.float32, weights=w, cfg=cfg)


def test_difference_student_same_rows_and_extra():
    """--rows same: the model's own change at the same noise rows, whole or as a derivative; --extra changes nothing until it is trained, its
    state vector enters the derivative like the images, and its correction lands on the robot's dimensions."""
    import types

    import torch

    from pi05_train.train_diff import DiffStudent, Extra

    st = object.__new__(DiffStudent)
    st.time, st.cut, st.dstep, st.rows, st.sets = 0.7, 14, 0.5, "same", None

    def rest(h, ids, checkpoint=False):
        n = len(ids)
        return [(h.view(n, 2, -1).mean(dim=(1, 2)), torch.zeros(n))], torch.ones(n, 1, dtype=torch.bool), torch.zeros(n)

    def velocity(kv, valid, pos0, x, t, cond=None):
        more = 0.0 if cond is None else cond.mean(1)
        return (kv[0][0] + more)[:, None, None, None] * 0.1 + 0.5 * x

    st.hidden, st.rest = lambda imgs, checkpoint=False: imgs.float(), rest
    st.prefix = lambda imgs, ids, checkpoint=False: rest(imgs.float(), ids)
    st.m = types.SimpleNamespace(velocity=velocity)
    new, old, ids = torch.randn(2, 2, 4, 3), torch.randn(2, 2, 4, 3), [["p"], ["q"]]
    eps, x_old = torch.randn(2, 3, 15, 32), torch.randn(2, 3, 15, 32)
    assert torch.equal(st.to_rows(eps), eps) and torch.equal(st.start(x_old), x_old[:, :, :-1])
    mean = lambda v: v.mean(dim=(1, 2, 3))[:, None, None, None]  # noqa: E731
    want = x_old[:, :, :-1] - 0.07 * (mean(new) - mean(old))
    for cut in (14, 0):
        st.cut = cut
        assert torch.allclose(st.correct(x_old, eps, new, ids, old, ids), want, atol=1e-5)
    states = {"s_new": torch.full((2, 8), 0.1), "s_pred": torch.zeros(2, 8), "s_old": torch.zeros(2, 8)}
    st.extra = Extra(16, 14)
    for cut in (14, 0):
        st.cut = cut
        assert torch.allclose(st.correct(x_old, eps, new, ids, old, ids, states=states), want, atol=1e-5)
    torch.nn.init.constant_(st.extra.enc[-1].bias, 2.0)
    torch.nn.init.constant_(st.extra.head[-1].bias, 1.0)
    more = torch.zeros(32)
    more[:8] = 0.15
    for cut in (14, 0):
        st.cut = cut
        assert torch.allclose(st.correct(x_old, eps, new, ids, old, ids, states=states), want - 0.07 * 2.0 + more, atol=1e-5)
    st.lora = types.SimpleNamespace(ab={})
    assert {k.split(".")[0] for k in st.trained()} == {"extra"}
    net = Extra(16, 14, image=True)  # the image part: zero until trained, then on the first 8 actions, gradients everywhere
    h0, h1, start = torch.randn(2, 2, 256, 1152), torch.randn(2, 2, 256, 1152), x_old[:, :, :-1]
    assert not net.fix(states, start, (h0, h1)).any()
    torch.nn.init.normal_(net.image.out.weight, std=0.1)
    got = net.fix(states, start, (h0, h1))
    assert got.shape == (2, 3, 14, 8) and got[:, :, :8].any() and not got[:, :, 8:].any()
    got.square().sum().backward()
    assert all(v.grad is not None and v.grad.any() for k, v in net.image.named_parameters())


def test_fast_vjp_matches_autograd():
    """pi05_train/fast_vjp.py: the hand-written forward pass gives the model's actions, and its backward pass autograd's gradients, for every
    cotangent, through the expert's steps, Gemma and SigLIP's last layers; choose() keeps the whole row space when it may."""
    import torch
    import torch.nn.functional as F

    from pi05_train.fast_vjp import FastVJP
    from pi05_train.model import assemble

    m, cut, g = _tiny_policy(), 2, torch.Generator().manual_seed(5)
    h1, ids, eps = torch.randn(2, 256, 1152, generator=g), [3, 7, 11, 2], torch.randn(15, 32, generator=g)
    for schedule in ("euler10", "warp4s070"):
        V = FastVJP(m, cut, schedule)
        f = V.forward(h1, ids, eps)
        leaf = h1.clone().requires_grad_(True)
        x = leaf
        for i in range(cut, m.VL):
            x = m._vision_layer(i, x)
        p = "vision_tower.vision_model.post_layernorm."
        tok = m.lin(F.layer_norm(x, (1152,), m.w[p + "weight"], m.w[p + "bias"], 1e-6), "multi_modal_projector", True)
        h, pos, valid, _, pos0 = assemble(m, tok.view(1, 512, -1), torch.arange(512).float(), None, [ids])
        want = m.sample(m.prefix(h, pos, valid), valid, pos0, eps[None, None], schedule)[0, 0]
        assert torch.allclose(f["x"], want.detach(), atol=2e-4, rtol=2e-4)
        c = torch.randn(3, 15, 32, generator=g)
        kv = V.expert_backward(f, c)
        got = V.prefix_backward(f, kv)
        ref = torch.stack([torch.autograd.grad((want * ci).sum(), leaf, retain_graph=True)[0] for ci in c])
        assert got.shape == ref.shape == (3, 2, 256, 1152) and float(ref.norm()) > 0
        assert float((got - ref).norm() / ref.norm()) < 2e-3
        n = f["n"]
        near = lambda a, b: float((a - b).norm() / b.norm()) < 1e-4  # noqa: E731
        assert near(V.prefix_backward(f, kv, rows=torch.arange(n)), got)
        cut_f, small = {**f, "gemma": list(f["gemma"])}, V.compact(f, units=0.5)
        for i, s in enumerate(f["gemma"][:-1]):  # half the MLP units = the others' slopes and activations at 0
            keep = torch.stack([(small[i][-1]["down"] == c[:, None]).all(0).any() for c in m.w[f"prefix_lm.layers.{i}.mlp.down_proj.weight"].T])
            assert int(keep.sum()) == 48
            cut_f["gemma"][i] = (*s[:-2], s[-2] * keep, s[-1] * keep)
        assert near(V.prefix_backward(f, kv, units=0.5), V.prefix_backward(cut_f, kv))
        assert not near(V.prefix_backward(f, kv, units=0.5), got)
        few = V.prefix_backward(f, kv, units=0.25, rows=torch.cat([torch.arange(100, 400), torch.arange(512, n)]), text=True)
        assert few[0].shape == got.shape and few[1].shape == (3, len(ids), 2048)
        u = V.choose(kv, 3)  # all 3 directions: U (U' J) = J
        again = V.prefix_backward(f, [tuple(torch.einsum("or,o...->r...", u, t) for t in pair) for pair in kv])
        assert float((torch.einsum("or,r...->o...", u, again) - ref).norm() / ref.norm()) < 2e-3


def _last_row(V, f, c, d, vec):
    """The part of the products that belongs to the last action row (training drops it)."""
    import torch

    last = torch.zeros_like(c)
    last[:, -1] = c[:, -1]
    back, more = V.expert_backward(f, last, cond=True)
    return torch.einsum("rjkl,jkl->r", V.prefix_backward(f, back), d) + more @ vec[0]


def test_fast_vjp_of_the_small_model():
    """FastVJP(time=, skip=, pool=): the difference policy's S (pooled tokens, a skipped layer, one expert pass) against autograd through
    DiffStudent's own forward pass, with the gradient for the --extra vector."""
    import torch

    from pi05_train.fast_vjp import FastVJP
    from pi05_train.train_diff import DiffStudent

    st = object.__new__(DiffStudent)
    st.m, st.cut, st.skip, st.time, st.tokens = _tiny_policy(layers=4), 2, 1, 0.7, "pool2"
    g = torch.Generator().manual_seed(6)
    h1, ids, x_t, c = torch.randn(2, 256, 1152, generator=g), [3, 7, 11, 2, 9], torch.randn(15, 32, generator=g), torch.randn(3, 15, 32, generator=g)
    leaf, cond = h1.clone().requires_grad_(True), torch.zeros(1, 64, requires_grad=True)
    kv, valid, pos0 = st.rest(leaf, [ids])
    want = x_t - 0.7 * st.m.velocity(kv, valid, pos0, x_t[None, None], torch.full((1, 1), 0.7), cond=cond)[0, 0]
    V = FastVJP(st.m, 2, time=0.7, skip=1, pool=True)
    f = V.forward(h1, ids, x_t)
    assert torch.allclose(f["x"], want.detach(), atol=2e-4, rtol=2e-4)
    back, more = V.expert_backward(f, c, cond=True)
    got = V.prefix_backward(f, back)
    ref = [torch.autograd.grad((want * ci).sum(), (leaf, cond), retain_graph=True) for ci in c]
    for a, b in ((got, torch.stack([r[0] for r in ref])), (more, torch.cat([r[1] for r in ref]))):
        assert a.shape == b.shape and float(b.norm()) > 0 and float((a - b).norm() / b.norm()) < 2e-3

    # training's forward-mode derivative is the same product, and gradients reach the weights through it
    st.rows, st.dstep, st.lora = "same", 0.0, None
    d, vec = 0.3 * torch.randn(2, 256, 1152, generator=g), torch.randn(1, 64, generator=g)
    st.hidden = lambda imgs, checkpoint=False: torch.cat([h1 + d, h1])
    name = "prefix_lm.layers.1.mlp.down_proj.weight"
    st.m.w[name].requires_grad_(True)
    imgs = torch.zeros(1, 2, 2)
    dv = st._change_by_derivative(x_t[None, None], imgs, imgs, [ids], False, vec)[0, 0]
    want = torch.einsum("rjkl,jkl->r", got, d) + more @ vec[0]
    assert torch.allclose(-0.7 * (dv * c[:, :-1]).sum((1, 2)), want - _last_row(V, f, c, d, vec), rtol=5e-3, atol=1e-4)
    dv.square().sum().backward()
    assert float(st.m.w[name].grad.norm()) > 0


def test_derivative_policy_parts():
    """pi05_train/derivative.py: the images' part is the derivative at the older frame times the newest change, the state's part a slope per
    bin times the bins off, and capped() shortens only the samples that moved too far."""
    import numpy as np
    import torch

    from pi05_train.derivative import Derivative, capped

    D = object.__new__(Derivative)
    D.step, D.bins = 0.1, 4
    w = torch.randn(3, 5, 8)

    def actions(h, ids, eps, robot=8, schedule="euler10"):  # quadratic in the hidden state, quadratic in the first state value, linear in the second
        a = h.flatten(1).sum(1)[:, None, None, None] ** 2 * w
        s = torch.tensor([0.01 * v[0] ** 2 + 0.5 * v[1] for v in ids])[:, None, None, None]
        return a + s

    D.actions = actions
    h0, h1, h4 = (torch.randn(2, 4, 6) for _ in range(3))
    vals, old_vals, off = [10, 20, 0, 0, 0, 0, 0, 0], [6, 25, 0, 0, 0, 0, 0, 0], np.array([2, -3, 0, 0, 0, 0, 0, 0])
    base, ((lin1, st1, grip), (lin4, st4, _)) = D.parts((h1, vals), [(h1, vals), (h4, old_vals)], h0 - h1, off, list, torch.zeros(1), batch=3)
    assert torch.allclose(base, h1.sum() ** 2 * w + 1.0 + 10.0, atol=1e-4)
    assert torch.allclose(lin1, 2 * h1.sum() * (h0 - h1).sum() * w, atol=1e-2) and torch.allclose(lin4, 2 * h4.sum() * (h0 - h1).sum() * w, atol=1e-2)
    assert torch.allclose(st1, torch.full_like(st1, 0.02 * 10 * 2 - 1.5), atol=1e-4)
    assert torch.allclose(st4, torch.full_like(st4, 0.02 * 6 * 2 - 1.5), atol=1e-4) and not grip.any()

    d, sd = np.ones((2, 10, 8)), np.full(8, 0.5)
    d[1] *= 0.01
    c = capped(d, sd, cap=4.0)
    assert np.isclose(np.sqrt(((c[0, :8] / sd) ** 2).sum()), 4.0) and np.array_equal(c[1], d[1]) and np.allclose(c[0, 9], c[0, 0])


# ------------------------------------------------------------------ the fixes of 2026-12-19 (derivative policy opt-in, A17 default)
def test_derivative_stale_rule():
    """A prep serves only the call on the next frame number, captured after it and at most 1.5 periods later."""
    from pi05_vllm.derivative_rules import PERIOD, stale

    t = 0.0
    assert not stale(5, t, 6, t + PERIOD) and not stale(5, t, 6, t + 1.45 * PERIOD)
    assert stale(5, t, 6, t + 1.55 * PERIOD)  # the camera stalled
    assert stale(5, t, 7, t + 2 * PERIOD)  # a dropped frame: the derivative would be two frames old
    assert stale(5, t, 5, t) and stale(5, t, 4, t - PERIOD)  # the prep's own frame again; out of order
    assert stale(5, t, 6, t) and stale(5, t, 6, t - PERIOD)  # captured with or before the prep's frame
    assert stale(None, None, 6, t) and stale(5, t, None, t) and stale(5, t, 6, None) and stale(5, None, 6, t)
    assert stale(5, t, 6, float("nan")) and stale(5, float("nan"), 6, t) and stale(5, t, 6, float("inf"))
    assert not stale(5, t, 6, t + 1 / 30, period=1 / 30) and stale(5, t, 6, t + PERIOD, period=1 / 30)  # a 30 Hz camera


def test_prep_clock_deadline_rule():
    """A prepare starts only if it ends, at its median plus the margin, before the next frame; a fallback before it does not stop it."""
    from pi05_vllm.derivative_rules import PERIOD, PrepClock

    c = PrepClock(PERIOD, margin_s=0.002)
    assert c.median == float("inf") and not c.may_start(0.0, 0.0)  # never measured: the strict lane serves
    for _ in range(9):
        c.record(0.0544)  # the RTX PRO 6000's median prepare
    assert abs(c.median - 0.0544) < 1e-12
    assert c.may_start(0.0102, 0.0) and not c.may_start(0.0104, 0.0)  # up to 10.3 ms after the frame arrived
    assert c.may_start(0.0100, 0.0)  # after a call that fell back to A17 (8.4 to 10 ms)
    assert not c.may_start(5.0102, 5.0 - 0.001)  # measured from the frame's arrival, not from now
    w = PrepClock(PERIOD, 0.002, window=3, seed=[1.0, 1.0, 1.0])
    for x in (0.01, 0.01):
        w.record(x)
    assert w.median == 0.01 and len(w.times) == 3  # the window keeps the last measurements
    slow = PrepClock(PERIOD, 0.002, seed=[0.08])  # a slower GPU: no prepare fits, every call goes to the strict lane
    assert not slow.may_start(0.0, 0.0) and not slow.may_start(0.0, 0.0) and slow.last == "skip"  # never forced
    # the window's 10th percentile, not its median: 12 prepares on a busy GPU and 12 run seldom (job clock: 53.7 and 56.7 ms p50)
    mixed = PrepClock(PERIOD, 0.002, seed=[0.054] * 12 + [0.0567] * 12)
    assert mixed.median > 0.0553 and mixed.expected == 0.054
    assert mixed.may_start(0.0105, 0.0) and mixed.last == "fits"  # the prepare after a fallback answered 10.5 ms after its frame arrived
    # after a deadline skip, the next prepare runs if one started on its frame's arrival would fit; then the rule applies again
    stale = PrepClock(PERIOD, 0.002, seed=[0.0567] * 64)  # only seldom prepares measured: 8.0 ms after arrival at most
    assert not stale.may_start(0.0090, 0.0) and stale.last == "skip"
    assert stale.may_start(0.0757, 0.0667) and stale.last == "forced"
    stale.record(0.0567)  # the forced prepare ran seldom-slow too
    assert not stale.may_start(0.1424, 0.1334) and stale.last == "skip"  # skipped and forced alternate while the window stays slow
    for _ in range(7):
        stale.record(0.0537)  # prepares on a busy GPU: 7 of 64 bring the 10th percentile down (32 for the median)
    assert stale.expected == 0.0537 and stale.may_start(0.0090, 0.0) and stale.last == "fits"


def test_scene_stat():
    import numpy as np

    from pi05_vllm.derivative_rules import scene_stat

    dh, h = np.zeros(512), np.ones(512)
    dh[3] = 0.9  # one patch of camera 0
    dh[256 + 10: 256 + 18] = 0.5  # eight patches of camera 1
    assert scene_stat(dh, h, "max") == 0.9
    assert np.isclose(scene_stat(dh, h, "top8"), 0.5) and np.isclose(scene_stat(dh, h, "mean"), 4.0 / 256)
    h[3] = 0.0  # a zero norm is floored, not a division by zero
    assert np.isfinite(scene_stat(dh, h, "max"))
    with pytest.raises(ValueError):
        scene_stat(dh, h, "median")


def test_fast_sharpness_equals_the_reference():
    """pi05_vllm/change.py's compiled check gives exactly the reference's values (all 628 dev frames were checked once, 2026-12-19)."""
    import numpy as np

    from pi05_vllm import change

    rng = np.random.default_rng(0)
    box = np.zeros((224, 224, 3), np.uint8)
    box[49:175] = rng.integers(0, 256, (126, 224, 3), dtype=np.uint8)
    dot = np.zeros((224, 224, 3), np.uint8)
    dot[100, 7] = 3
    wide = rng.integers(0, 256, (224, 448, 3), dtype=np.uint8)
    cases = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8), box, dot, np.zeros((224, 224, 3), np.uint8),
             rng.integers(0, 256, (3, 3, 3), dtype=np.uint8), rng.integers(0, 256, (2, 5, 3), dtype=np.uint8), wide[:, ::2],
             rng.integers(0, 256, (224, 224, 3)).astype(np.float32)]
    for x in cases:
        assert change.content_rows(x) == change.content_rows_reference(x)
        for rows in (None, [change.content_rows_reference(x)], [(0, x.shape[0])]):
            assert np.array_equal(change.sharpness([x], rows), change.sharpness_reference([x], rows)), (x.shape, x.dtype, rows)
    pair = np.stack([box, cases[0]])
    assert np.array_equal(change.sharpness(pair), change.sharpness_reference(pair))


def test_paste_is_deterministic_and_changes_one_camera():
    import numpy as np

    from pi05_vllm.perturb import CAMERA_KEYS, KINDS, SCENE_KINDS, paste_observation

    assert "paste" in SCENE_KINDS and "paste" not in KINDS  # the six gate kinds stay as they were
    rng = np.random.default_rng(0)
    obs = {k: rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for k in CAMERA_KEYS}
    donor = {k: rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for k in CAMERA_KEYS}
    a, b = paste_observation(obs, donor, 7), paste_observation(obs, donor, 7)
    assert all(np.array_equal(a[k], b[k]) for k in CAMERA_KEYS)
    changed = [k for k in CAMERA_KEYS if not np.array_equal(a[k], obs[k])]
    assert len(changed) == 1
    diff = np.argwhere((a[changed[0]] != obs[changed[0]]).any(-1))
    (y0, x0), (y1, x1) = diff.min(0), diff.max(0)
    assert y1 - y0 + 1 <= 224 // 3 and x1 - x0 + 1 <= 224 // 4 and len(diff) > 0.9 * (224 // 3) * (224 // 4)
    assert any(not all(np.array_equal(paste_observation(obs, donor, s)[k], a[k]) for k in CAMERA_KEYS) for s in range(8, 12))
    with pytest.raises(ValueError):
        paste_observation(obs, {k: v[:100] for k, v in donor.items()}, 7)


def _fake_derivative_lane(calls: list):
    """A DerivativeLane without a GPU: prepare() and call() replaced, everything call_or_full() decides with kept."""
    import time

    import numpy as np

    from pi05_vllm import change
    from pi05_vllm.derivative_lane import DerivativeLane

    lane = object.__new__(DerivativeLane)
    lane.invalidate()
    lane.captured, lane.size_next, lane.dh_next = 0, 0.5, 0.1

    def prepare(images, ids, s_old, s_pred, noise, *, seq=None, t_capture=None, key=None):
        calls.append(("prepare", seq))
        lane.sharp_old = change.sharpness(images)
        lane.prep_seq, lane.prep_t, lane.prep_key, lane.prepared_at = seq, t_capture, key, time.perf_counter()

    def call(images, s_new, check=False):
        calls.append(("call", None))
        lane.size, lane.dh, lane.h1n = lane.size_next, np.full(512, lane.dh_next), np.ones(512)
        if check:
            lane.moved = lane.change_of(images)
        return np.full((8, 8), 1.0)

    lane.prepare, lane.call = prepare, call
    return lane


class _FakeStrict:
    device = "cpu"

    def __init__(self, calls):
        self.calls = calls

    def infer(self, images, ids, noise=None):
        import numpy as np

        self.calls.append(("strict", None))
        return np.full((15, 32), 2.0)


def test_derivative_lane_call_or_full_order():
    """Stale and prompt first; then the call, with the image change measured beside it, and change, size and scene decided after it (fix
    4A, the change decided before the call, was reverted on 2026-12-19)."""
    import numpy as np

    from pi05_vllm.derivative_rules import PERIOD

    calls = []
    lane, strict = _fake_derivative_lane(calls), _FakeStrict(calls)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    dark = (x // 3).astype(np.uint8)  # sharpness falls by about 3x: an image change

    def go(images=x, seq=6, t=PERIOD, key="p", **kw):
        calls.clear()
        out, why = lane.call_or_full(images, None, None, None, strict, 0.05, 1.85, seq=seq, t_capture=t, key=key, **kw)
        return float(out[0, 0]), why, [c[0] for c in calls]

    assert go() == (2.0, "age", ["strict"])  # never prepared
    lane.prepare(x, None, None, None, None, seq=5, t_capture=0.0, key="p")
    assert go() == (1.0, "", ["call"])
    assert go(key="q") == (2.0, "prompt", ["strict"])
    assert go(seq=7, t=2 * PERIOD) == (2.0, "age", ["strict"])
    assert go(seq=7, t=2 * PERIOD, key="q") == (2.0, "age", ["strict"])  # another frame: "age" whatever the prompt
    assert go(images=dark) == (2.0, "change", ["call", "strict"]) and lane.moved > 0.05
    lane.size_next = 2.0
    assert go(images=dark)[1] == "change"  # the change before the size, as the scorer counts them
    lane.size_next = 0.5
    lane.size_next = 2.0
    assert go() == (2.0, "size", ["call", "strict"])
    lane.size_next = 0.5
    assert go(max_scene=0.05) == (2.0, "scene", ["call", "strict"]) and np.isclose(lane.scene, 0.1)
    assert go(max_scene=0.2) == (1.0, "", ["call"])
    assert go(seq=None, t=None)[1] == ""  # no frame number: the old wall-clock rule (0.1 s since prepare ended)
    lane.prepared_at -= 1.0
    assert go(seq=None, t=None)[1] == "age"
    lane.invalidate()
    assert go()[1] == "age"


def _fake_engine(calls, lane):
    import types

    import numpy as np

    e = types.SimpleNamespace(lane=lane, strict=_FakeStrict(calls), max_change=0.05, max_size=1.85, max_scene=float("inf"), scene="max")
    e.strict_policy = types.SimpleNamespace(infer=lambda obs: np.full((15, 8), 3.0))
    e.strict_ids = e.ids = lambda prompt, state: [len(prompt)]
    e.norm = lambda s: np.asarray(s, np.float32)
    e.noise = lambda n: np.zeros((15, 32), np.float32) if n is None else n
    e.robot = lambda actions, strict=False: np.asarray(actions)[:8, :8]
    e.warm_prompt = lambda prompt: 0
    return e


def test_stream_protocol_round_trip_and_service():
    """StreamClient.send() through the wire format and frame_from_message() into DerivativeService (a fake engine on the CPU), replies back."""
    import queue
    import time

    import numpy as np

    from pi05_vllm import msgpack_numpy
    from pi05_vllm.derivative_rules import PERIOD
    from pi05_vllm.derivative_serve import DerivativeService, frame_from_message
    from pi05_vllm.samples import droid_observation
    from pi05_vllm.stream_client import StreamClient

    calls = []
    lane = _fake_derivative_lane(calls)
    service = DerivativeService(_fake_engine(calls, lane), prep_seed=[0.001])
    packer = msgpack_numpy.Packer()

    class Loop:  # the websocket and the server's handler (scripts/serve_openpi_ws.py, DerivativePolicy.handle) in one
        def __init__(self):
            self.replies, self.frames = queue.Queue(), []

        def send(self, b):
            fr = frame_from_message(msgpack_numpy.unpackb(b), time.perf_counter())
            fr.reply = lambda r: self.replies.put(packer.pack(r))
            self.frames.append(fr)
            service.submit(fr)

        def recv(self):
            return self.replies.get(timeout=30)

    def wait(key):
        for _ in range(500):
            if service.stats[key]:
                return
            time.sleep(0.01)

    client = object.__new__(StreamClient)
    client.ws, client.packer, client.every, client.seq = Loop(), msgpack_numpy.Packer(), 8, 0
    assert [client.schedule(s) for s in (0, 6, 7, 8)] == [(True, False), (False, False), (False, True), (True, False)]
    client.every = 1
    assert client.schedule(3) == (True, True)

    obs = droid_observation(0)
    assert client.send(obs, answer=False, prepare=False, t_capture=0.0) is None
    fr = client.ws.frames[-1]
    assert fr.images is None and fr.seq == 0 and fr.prompt == obs["prompt"] and fr.state.shape == (8,)  # no images on the wire
    assert np.allclose(fr.state[:7], obs["observation/joint_position"])
    assert fr.state[7] == np.asarray(obs["observation/gripper_position"]).item()
    noise = np.random.default_rng(1).standard_normal((15, 32)).astype(np.float32)
    client.send(obs, answer=False, prepare=True, t_capture=PERIOD, noise=noise)
    fr = client.ws.frames[-1]
    assert fr.seq == 1 and fr.images.shape == (2, 224, 224, 3) and fr.images.dtype == np.uint8 and np.array_equal(fr.noise, noise)
    wait("prepared")
    assert service.stats["prepared"] == 1 and lane.prep_seq == 1 and lane.prep_t == PERIOD
    rep = client.send(obs, answer=True, prepare=False, t_capture=2 * PERIOD)
    assert rep["why"] == "" and rep["seq"] == 2 and rep["actions"].shape == (8, 8) and float(rep["actions"][0, 0]) == 1.0
    assert set(rep["server_timing"]) == {"wait_ms", "call_ms", "total_ms"}
    rep = client.send(obs, answer=True, prepare=False, t_capture=3 * PERIOD)
    assert rep["why"] == "age" and float(rep["actions"][0, 0]) == 2.0  # a prep serves only the frame after its own
    client.send(obs, answer=False, prepare=True, t_capture=5 * PERIOD, seq=5)  # frame 4 never came: no state to predict from
    wait("prep_skipped_history")
    assert service.stats["prep_skipped_history"] == 1 and service.stats["prepared"] == 1
    service.clock.times.extend([10.0] * 64)  # a prepare that cannot end before the next frame
    client.send(obs, answer=False, prepare=True, t_capture=6 * PERIOD)
    wait("prep_skipped_deadline")
    assert service.stats["prep_skipped_deadline"] == 1 and service.stats["prepared"] == 1
    rep = client.send(obs, answer=True, prepare=False, t_capture=7 * PERIOD)
    assert rep["why"] == "age"  # the skipped prep's frame: the strict lane answers
    service.close()
    assert service.error is None and service.stats["errors"] == 0 and service.stats["answer_age"] == 2


# ==============================================================================
# Section 7: Roofline & LIBERO Derivative Logic
# ==============================================================================


def test_roofline_counts_a_small_checkpoint(tmp_path):
    """bench/roofline.py: the config's shapes against the safetensors headers, and the floors of a hand-counted lane."""
    import importlib.util
    import json

    import numpy as np
    from safetensors.numpy import save_file

    spec = importlib.util.spec_from_file_location("roofline", ROOT / "bench/roofline.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    v = {"hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 2, "image_size": 28, "patch_size": 14}
    p = {"hidden_size": 16, "intermediate_size": 32, "head_dim": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "num_hidden_layers": 3}
    e = {"hidden_size": 8, "intermediate_size": 16, "head_dim": 4, "num_attention_heads": 2, "num_key_value_heads": 1}
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": v, "text_config": p, "action_expert_config": e, "action_horizon": 3,
                                                      "action_dim": 4, "num_images": 2}))
    w = {}
    for i in range(2):
        pre = f"vision_tower.vision_model.encoder.layers.{i}."
        w |= {pre + f"self_attn.{n}_proj.weight": np.zeros((8, 8), np.float32) for n in ("q", "k", "v", "out")}
        w |= {pre + "mlp.fc1.weight": np.zeros((16, 8), np.float32), pre + "mlp.fc2.weight": np.zeros((8, 16), np.float32),
              pre + "mlp.fc1.bias": np.zeros(16, np.float32)}
    for name, d, f in (("prefix_lm", 16, 32), ("expert", 8, 16)):
        for i in range(3):
            pre = f"{name}.layers.{i}."
            w |= {pre + "self_attn.q_proj.weight": np.zeros((8, d), np.float32), pre + "self_attn.k_proj.weight": np.zeros((4, d), np.float32),
                  pre + "self_attn.v_proj.weight": np.zeros((4, d), np.float32), pre + "self_attn.o_proj.weight": np.zeros((d, 8), np.float32)}
            w |= {pre + f"mlp.{n}_proj.weight": np.zeros((f, d) if n != "down" else (d, f), np.float32) for n in ("gate", "up", "down")}
    save_file(w, str(tmp_path / "model.safetensors"))
    s = rl.shapes(tmp_path)
    got = rl.check_shapes(tmp_path, s)["gemm_params"]
    assert got == {"siglip": 2 * (4 * 64 + 2 * 128), "prefix": 3 * (16 * 16 + 8 * 16 + 3 * 512), "expert": 3 * (8 * 16 + 8 * 8 + 3 * 128)}
    st = rl.lane(s, "bf16", 3, 0, 2, text=5)
    tot = rl.Count()
    for c in st.values():
        tot.add(c)
    patch, proj, act = 3 * 14 * 14 * 8, 8 * 16, 2 * 4 * 8
    assert tot.w8 == 0 and tot.w16 == patch + got["siglip"] + proj + got["prefix"] + 2 * (got["expert"] + act)
    fp8 = rl.lane(s, "q1v", 2, 1, 1, text=5)
    assert sum(c.w8 for c in fp8.values()) == 2 * (64 * 3 + 2 * 128) + 2 * 3 * 512 + 3 * 3 * 128  # SigLIP qkv + MLPs, prefix and expert MLPs
    c = rl.Count()
    c.w16, c.f16 = 1e9, 1e12
    dev = {"bw": 1000.0, "fp8": 200.0, "bf16": 100.0}
    assert np.isclose(c.floor_ms(dev), 10.0)  # compute-bound: 1 TFLOP at 100 TFLOPS against 2 GB at 1000 GB/s
    c.f16 = 1e11
    assert np.isclose(c.floor_ms(dev), 2.0)
    c.w8, c.w16 = 1e9, 0.0
    assert np.isclose(c.floor_ms(dict(dev, fp8=None)), 2.0) and np.isclose(c.floor_ms(dev), 1.0)  # no FP8: the weights stay bf16
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": v, "text_config": dict(p, intermediate_size=64),
                                                      "action_expert_config": e, "action_horizon": 3, "num_images": 2}))
    with pytest.raises(SystemExit):
        rl.check_shapes(tmp_path, rl.shapes(tmp_path))


def test_libero_derivative_policy_logic():
    """pi05_vllm/derivative_libero.py on fakes: X(f0) + J dh equals X(f1) for a model linear in h, the change is decided before the
    derivative runs, the size covers the executed actions and robot dims, and the noise is the fast lane's draw from the seed."""
    import types

    import numpy as np
    import torch

    from pi05_train.derivative import Derivative
    from pi05_vllm import change
    from pi05_vllm.derivative_libero import PREV, LiberoDerivativePolicy

    w = torch.linspace(-1.0, 1.0, 10 * 8).view(1, 10, 8)
    D = object.__new__(Derivative)
    D.step, D.bins, D.schedule, D.m = 0.1, 4, "euler10", types.SimpleNamespace(device="cpu")
    D.hidden = lambda imgs: imgs.float().mean(dim=(2, 3, 4))[:, :, None, None].expand(-1, -1, 4, 6) / 255.0
    D.actions = lambda h, ids, eps, robot=8, schedule="euler10": (h.flatten(1).sum(1)[:, None, None, None] * w)[:, None, 0] + 0 * eps.sum()
    calls = []
    pol = object.__new__(LiberoDerivativePolicy)
    pol.d, pol.torch, pol.change = D, torch, change
    pol.max_change, pol.max_size, pol.replan, pol.robot_dim = 0.05, float("inf"), 5, 7
    pol.policy = types.SimpleNamespace(prepare=lambda o: ([o["observation/image"], o["observation/wrist_image"]], [1, 2, 3]))
    pol.fast = types.SimpleNamespace(horizon=10, action_dim=32, infer=lambda new, ids, noise: calls.append("fast") or np.full((10, 32), 5.0))
    pol.codec = types.SimpleNamespace(actions=lambda x, ref: np.asarray(x)[:, :7])
    real = pol.derivative
    pol.derivative = lambda *a: calls.append("derivative") or real(*a)

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    obs = {"observation/image": img, "observation/wrist_image": img[::-1].copy(), "observation/state": np.zeros(8), "prompt": "p", "seed": 3}
    brighter = {**obs, "observation/image": np.clip(img.astype(int) + 2, 0, 255).astype(np.uint8)}  # a small change: under 0.05
    req = {**brighter, **{v: obs[k] for k, v in PREV.items()}}
    out = pol.infer(req)
    h1 = D.hidden(torch.from_numpy(np.stack([np.stack([brighter["observation/image"], obs["observation/wrist_image"]])])))
    want = (h1.flatten(1).sum(1)[:, None, None] * w)[0, :, :7].numpy()
    assert out["why"] == "" and calls == ["derivative"] and np.allclose(out["actions"], want, atol=1e-5)
    dh = float(h1.sum() - D.hidden(torch.from_numpy(np.stack([np.stack([img, obs["observation/wrist_image"]])]))).sum())
    assert np.isclose(out["size"], abs(dh) * float(torch.sqrt((w[0, :5, :7] ** 2).sum())), rtol=1e-4)
    assert np.array_equal(pol.noise({"seed": 3}), np.random.default_rng(3).standard_normal((10, 32), dtype=np.float32))
    calls.clear()
    dark = {**obs, "observation/image": (img // 3).astype(np.uint8)}
    out = pol.infer({**dark, **{v: obs[k] for k, v in PREV.items()}})
    assert out["why"] == "change" and calls == ["fast"] and np.isnan(out["size"]) and np.all(out["actions"] == 5.0)
    calls.clear()
    pol.max_size = 0.5 * out_size if (out_size := abs(dh) * float(torch.sqrt((w[0, :5, :7] ** 2).sum()))) else 0.0
    out = pol.infer(req)
    assert out["why"] == "size" and calls == ["derivative", "fast"]
    with pytest.raises(ValueError):
        pol.infer(obs)
