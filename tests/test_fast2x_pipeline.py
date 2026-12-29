"""CPU and live-CUDA tests for the pi0.5 `fast2x` 2.0x+ multi-GPU acceleration stack.

Covers:
  1. `LossyConfig` SHA-256 digest preservation + `asym192`, `merge=vit:K`, and 2-tier `prop` validation.
  2. `q4a8_v` / `q8i4e` recipes, `bench/roofline.py` Orin INT8 85 TOPS roof, `manifest.py` 2x presets,
     and `scripts/run_2x_program.py` dry-run / ledger / scorecard generation.
  3. Native Ampere/Orin W8A8 INT8 Triton kernels (`int8_token_quant`, `add_rmsnorm_int8`, `gelu_mul_int8`,
     `layer_norm_int8`, split-K `int8_gemm`, and padded `Int8W8A8Op`) vs fp32 references on live CUDA GPU.
  4. Live CUDA-graph `EdgeEngine` vs `Pi05Torch` parity for `pool2`, `asym192` (`merge=vit:2`, `prop=both`,
     `depth=skip:1`), and calibrated `q8i4e` INT8 + int4-expert execution.
  5. Mini end-to-end pipeline on live GPU: 6L/8L teacher -> 4L/5L `asym192` QAT student distillation ->
     zero-vLLM `calibrate_quant.py --engine torch` -> 2-pass `SamplerHead` training -> `EdgeEngine` CUDA-graph
     inference verifying real measured >2.0x GPU speedup.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAS_CUDA = torch.cuda.is_available()
DEV = torch.device("cuda") if HAS_CUDA else torch.device("cpu")


# ============================================================================== Synthetic Checkpoint Helpers


def _build_tiny_tokenizer(model_dir: pathlib.Path, vocab_size: int = 128) -> None:
    """Train a tiny char-level SentencePiece model (~20 ms) so Pi05DroidCodec runs without external files."""
    import sentencepiece as spm

    corpus = [
        "Task: pick up the red cup and put it in the bowl, State: 0 12 128 255 -1;\nAction: ",
        "Task: open the middle drawer of the cabinet, State: 1 2 3 4 5 6 7 8 9 0;\nAction: ",
        "Task: put the marker in the pot, State: 10 20 30 40 50 60 70 80 90 100;\nAction: ",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.:;-_\n",
    ] * 16
    prefix = str(model_dir / "paligemma_tokenizer")
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_prefix=prefix,
        vocab_size=vocab_size,
        model_type="char",
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3,
        minloglevel=2,
    )


def _write_synthetic_checkpoint(
    out_dir: pathlib.Path,
    *,
    n_vit: int = 5,
    n_text: int = 4,
    vit_mlp: int = 256,
    text_mlp: int = 256,
    exp_mlp: int = 256,
    vocab_size: int = 256,
    seed: int = 7,
    with_codec_files: bool = False,
) -> pathlib.Path:
    """Create a realistic-width, small-layer-count pi0.5 safetensors checkpoint for live GPU testing."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    def randw(*shape: int, std: float = 0.03) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    def randb(*shape: int, std: float = 0.01) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    v_d, t_d, e_d = 1152, 2048, 1024
    horizon, action_dim = 15, 32

    cfg = {
        "model_type": "pi05",
        "action_dim": action_dim,
        "action_horizon": horizon,
        "num_steps": 10,
        "robot_action_dim": 8,
        "delta_action_dims": 0,
        "max_token_len": 200,
        "discrete_state_input": True,
        "num_images": 2,
        "observation_format": "droid",
        "norm_stats_file": "norm_stats.json",
        "max_prefix_len": 768,
        "projection_dim": t_d,
        "vision_config": {
            "hidden_size": v_d,
            "intermediate_size": vit_mlp,
            "num_hidden_layers": n_vit,
            "num_attention_heads": 16,
            "image_size": 224,
            "patch_size": 14,
            "layer_norm_eps": 1e-6,
        },
        "text_config": {
            "hidden_size": t_d,
            "intermediate_size": text_mlp,
            "num_hidden_layers": n_text,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "vocab_size": vocab_size,
        },
        "action_expert_config": {
            "hidden_size": e_d,
            "intermediate_size": exp_mlp,
            "num_hidden_layers": n_text,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    vt = "vision_tower.vision_model."
    w: dict[str, torch.Tensor] = {
        vt + "embeddings.patch_embedding.weight": randw(v_d, 3, 14, 14, std=0.02),
        vt + "embeddings.patch_embedding.bias": randb(v_d),
        vt + "embeddings.position_embedding.weight": randw(256, v_d, std=0.02),
        vt + "post_layernorm.weight": torch.ones(v_d, dtype=torch.bfloat16),
        vt + "post_layernorm.bias": torch.zeros(v_d, dtype=torch.bfloat16),
        "multi_modal_projector.weight": randw(t_d, v_d),
        "multi_modal_projector.bias": randb(t_d),
        "prefix_lm.embed_tokens.weight": randw(vocab_size, t_d, std=0.02),
        "expert.time_mlp_in.weight": randw(e_d, e_d),
        "expert.time_mlp_in.bias": randb(e_d),
        "expert.time_mlp_out.weight": randw(e_d, e_d),
        "expert.time_mlp_out.bias": randb(e_d),
        "expert.action_in_proj.weight": randw(e_d, action_dim),
        "expert.action_in_proj.bias": randb(e_d),
        "expert.action_out_proj.weight": randw(action_dim, e_d),
        "expert.action_out_proj.bias": randb(action_dim),
        "expert.norm.dense.weight": randw(3 * e_d, e_d, std=0.02),
        "expert.norm.dense.bias": randb(3 * e_d),
    }
    for i in range(n_vit):
        p = f"{vt}encoder.layers.{i}."
        w[p + "layer_norm1.weight"] = torch.ones(v_d, dtype=torch.bfloat16)
        w[p + "layer_norm1.bias"] = torch.zeros(v_d, dtype=torch.bfloat16)
        for s in ("q", "k", "v", "out"):
            w[p + f"self_attn.{s}_proj.weight"] = randw(v_d, v_d)
            w[p + f"self_attn.{s}_proj.bias"] = randb(v_d)
        w[p + "layer_norm2.weight"] = torch.ones(v_d, dtype=torch.bfloat16)
        w[p + "layer_norm2.bias"] = torch.zeros(v_d, dtype=torch.bfloat16)
        w[p + "mlp.fc1.weight"] = randw(vit_mlp, v_d)
        w[p + "mlp.fc1.bias"] = randb(vit_mlp)
        w[p + "mlp.fc2.weight"] = randw(v_d, vit_mlp)
        w[p + "mlp.fc2.bias"] = randb(v_d)

    for i in range(n_text):
        p = f"prefix_lm.layers.{i}."
        w[p + "input_layernorm.weight"] = randb(t_d, std=0.02)
        w[p + "self_attn.q_proj.weight"] = randw(t_d, t_d)
        w[p + "self_attn.k_proj.weight"] = randw(256, t_d)
        w[p + "self_attn.v_proj.weight"] = randw(256, t_d)
        w[p + "self_attn.o_proj.weight"] = randw(t_d, t_d)
        w[p + "post_attention_layernorm.weight"] = randb(t_d, std=0.02)
        w[p + "mlp.gate_proj.weight"] = randw(text_mlp, t_d)
        w[p + "mlp.up_proj.weight"] = randw(text_mlp, t_d)
        w[p + "mlp.down_proj.weight"] = randw(t_d, text_mlp)

        ep = f"expert.layers.{i}."
        w[ep + "input_layernorm.dense.weight"] = randw(3 * e_d, e_d, std=0.02)
        w[ep + "input_layernorm.dense.bias"] = randb(3 * e_d)
        w[ep + "self_attn.q_proj.weight"] = randw(t_d, e_d)
        w[ep + "self_attn.k_proj.weight"] = randw(256, e_d)
        w[ep + "self_attn.v_proj.weight"] = randw(256, e_d)
        w[ep + "self_attn.o_proj.weight"] = randw(e_d, t_d)
        w[ep + "post_attention_layernorm.dense.weight"] = randw(3 * e_d, e_d, std=0.02)
        w[ep + "post_attention_layernorm.dense.bias"] = randb(3 * e_d)
        w[ep + "mlp.gate_proj.weight"] = randw(exp_mlp, e_d)
        w[ep + "mlp.up_proj.weight"] = randw(exp_mlp, e_d)
        w[ep + "mlp.down_proj.weight"] = randw(e_d, exp_mlp)

    save_file(w, str(out_dir / "model.safetensors"))
    if with_codec_files:
        _build_tiny_tokenizer(out_dir, vocab_size=min(vocab_size, 128))
        norm = {
            "norm_stats": {
                "state": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
                "actions": {"q01": [-1.0] * action_dim, "q99": [1.0] * action_dim},
            }
        }
        (out_dir / "norm_stats.json").write_text(json.dumps(norm))
    return out_dir


def _write_mini_droid_npz(path: pathlib.Path, n_frames: int = 4) -> pathlib.Path:
    rng = np.random.default_rng(123)
    np.savez(
        path,
        exterior=rng.integers(0, 256, (n_frames, 224, 224, 3), dtype=np.uint8),
        wrist=rng.integers(0, 256, (n_frames, 224, 224, 3), dtype=np.uint8),
        joint_position=rng.uniform(-0.8, 0.8, (n_frames, 7)).astype(np.float32),
        gripper_position=rng.uniform(0.0, 1.0, (n_frames, 1)).astype(np.float32),
        prompt=np.array(["pick up the red cup", "put the marker in the pot"] * (n_frames // 2 + 1))[:n_frames],
    )
    return path


# ============================================================================== 1. CPU Unit Tests


def test_lossy_and_token_select_asym192_and_digests_preserved():
    from pi05_vllm.lossy import PROP_BIAS, PROP_BIAS_2, LossyConfig
    from pi05_vllm.token_select import asym192_pool, merged_image_positions, merged_key_bias_tiers

    # Existing digests must stay byte-identical (no new fields on LossyConfig).
    assert LossyConfig().digest() == "2ebc01e7b104"
    assert LossyConfig(patches="letterbox").digest() == "b5d847a24ed8"

    cfg = LossyConfig.parse("tokens=asym192,merge=vit:3,prop=both,depth=skip:2,schedule=euler2")
    assert cfg.tokens == "asym192"
    assert cfg.merge_layer == 3
    assert cfg.prop_prefix and cfg.prop_expert
    assert cfg.num_image_tokens(256, 2, 16) == 192
    assert cfg.num_image_tokens(16, 2, 4) == 12

    for bad in (
        "tokens=asym192,patches=letterbox",
        "tokens=asym192,patches=stride:64",
        "tokens=asym192,compress=c1",
    ):
        with pytest.raises(ValueError):
            LossyConfig.parse(bad)
    with pytest.raises(ValueError):
        cfg.num_image_tokens(256, 1, 16)

    # asym192_pool matches explicit camera-0 2x2 and camera-1 1x2 fp32 means (both flat & batched).
    g = torch.Generator().manual_seed(9)
    flat = torch.randn(512, 32, generator=g, dtype=torch.bfloat16)
    pooled_flat = asym192_pool(flat, grid=16)
    assert pooled_flat.shape == (192, 32) and pooled_flat.dtype == torch.bfloat16
    c0_ref = flat[:256].view(8, 2, 8, 2, 32).float().mean(dim=(1, 3)).reshape(64, 32).to(torch.bfloat16)
    c1_ref = flat[256:].view(16, 8, 2, 32).float().mean(dim=2).reshape(128, 32).to(torch.bfloat16)
    assert torch.equal(pooled_flat[:64], c0_ref)
    assert torch.equal(pooled_flat[64:], c1_ref)

    batched = flat.view(1, 2, 256, 32).repeat(3, 1, 1, 1)
    pooled_batch = asym192_pool(batched, grid=16)
    assert pooled_batch.shape == (3, 192, 32)
    assert torch.equal(pooled_batch[0], pooled_flat)

    pos = merged_image_positions("asym192", num_cameras=2, grid=16)
    assert len(pos) == 192 and pos[:2] == [0, 2] and pos[63] == 14 * 16 + 14 and pos[64] == 256 and pos[-1] == 510
    assert merged_key_bias_tiers("pool2", 2, 16) == ((128, PROP_BIAS), (0, 0.0))
    assert merged_key_bias_tiers("asym192", 2, 16) == ((64, PROP_BIAS), (192, PROP_BIAS_2))


def test_int8_recipes_roofline_manifest_and_modal_program(tmp_path):
    from pi05_vllm import manifest, quant_apply as qa
    from pi05_vllm.lossy import LossyConfig

    cfg_ns = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(hidden_size=1152, intermediate_size=4304, num_hidden_layers=14),
        text_config=types.SimpleNamespace(hidden_size=2048, intermediate_size=16384, num_hidden_layers=10),
        action_expert_config=types.SimpleNamespace(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=10, num_attention_heads=8, head_dim=256,
        ),
    )
    for rec in ("q1v", "q4a8_v", "q8i4e"):
        assert rec in qa.RECIPES
        assert qa.recipe_formats_ok(qa.RECIPES[rec], cfg_ns) == []

    # Manifest 2x presets resolve cleanly and parse valid LossyConfigs.
    for pname in ("libero-2x", "libero-2x-rtx", "libero-2x-orin", "droid-2x", "droid-2x-rtx", "droid-2x-orin"):
        entry = manifest.resolve_preset(pname)
        lcfg = LossyConfig.parse(entry["lossy"])
        assert lcfg.tokens == "asym192" and lcfg.merge_layer == 3 and lcfg.prop == "both"

    # Roofline confirms >= 2.0x hardware floor reduction on every GPU class (incl. Orin INT8 85 TOPS).
    spec = importlib.util.spec_from_file_location("roofline", ROOT / "bench/roofline.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    assert rl.DEVICES["orin"]["int8"] == 85.0

    base_s = {
        "v": {"hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
              "num_hidden_layers": 27, "image_size": 224, "patch_size": 14},
        "p": {"hidden_size": 2048, "intermediate_size": 16384, "head_dim": 256,
              "num_attention_heads": 8, "num_key_value_heads": 1, "num_hidden_layers": 18},
        "e": {"hidden_size": 1024, "intermediate_size": 4096, "head_dim": 256,
              "num_attention_heads": 8, "num_key_value_heads": 1, "num_hidden_layers": 18},
        "horizon": 15, "action_dim": 32, "patches": 256, "cams": 2,
    }
    fast_s = json.loads(json.dumps(base_s))
    fast_s["v"]["num_hidden_layers"] = 14
    fast_s["p"]["num_hidden_layers"] = 10
    fast_s["e"]["num_hidden_layers"] = 10

    a17 = rl.lane(base_s, "q1v", 15, 3, 2, text=60, head_params=1_500_000)
    a17_orin = rl.lane(base_s, "q4w16", 15, 3, 2, text=60, head_params=1_500_000, head_bf16=True)
    f2x_q1v = rl.lane(fast_s, "q1v", 7, 3, 2, text=60, head_params=1_500_000, head_bf16=True,
                      merge_vit=3, img_tokens=192)
    f2x_q4 = rl.lane(fast_s, "q4a8_v", 7, 3, 2, text=60, head_params=1_500_000, head_bf16=True,
                     merge_vit=3, img_tokens=192)
    f2x_i8 = rl.lane(fast_s, "q8i4e", 7, 3, 2, text=60, head_params=1_500_000, head_bf16=True,
                     merge_vit=3, img_tokens=192)

    assert sum(c.floor_ms(rl.DEVICES["rtx"]) for c in a17.values()) / sum(
        c.floor_ms(rl.DEVICES["rtx"]) for c in f2x_q1v.values()
    ) >= 2.0
    for dk in ("rtx", "l40s", "l4", "thor"):
        dev = rl.DEVICES[dk]
        base_ms = sum(c.floor_ms(dev) for c in a17.values())
        cand_ms = sum(c.floor_ms(dev) for c in f2x_q4.values())
        assert base_ms / cand_ms >= 2.0, (dk, base_ms, cand_ms)
    orin_dev = rl.DEVICES["orin"]
    orin_base = sum(c.floor_ms(orin_dev) for c in a17_orin.values())
    orin_cand = sum(c.floor_ms(orin_dev) for c in f2x_i8.values())
    assert orin_base / orin_cand >= 2.0, (orin_base, orin_cand)

    # run_2x_program.py dry-run, ledger, and scorecard generation.
    prog_spec = importlib.util.spec_from_file_location("run_2x_program", ROOT / "scripts/run_2x_program.py")
    prog = importlib.util.module_from_spec(prog_spec)
    sys.modules["run_2x_program"] = prog
    prog_spec.loader.exec_module(prog)
    ledger_p = tmp_path / "ledger.json"
    score_p = tmp_path / "SCORECARD.md"
    ledger = prog.load_ledger(ledger_p, 500.0, "asym192")
    prog.save_ledger(ledger_p, ledger)
    assert ledger_p.exists()
    sc = prog.generate_scorecard(score_p, ledger, results_dir=tmp_path)
    assert score_p.exists() and score_p.with_suffix(".json").exists()
    assert len(sc["gpu_matrix"]) == 5 and all(row["meets_2x"] for row in sc["gpu_matrix"])

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_2x_program.py"), "--dry-run", "--budget-usd", "500"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fast2x" in proc.stdout and "Modal" in proc.stdout


# ============================================================================== 2. Live CUDA Kernel Tests


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_int8_cuda_kernels_match_reference():
    from pi05_vllm.ops.int8_gemm import (
        Int8GemmConfig,
        add_rmsnorm_int8,
        gelu_mul_int8,
        int8_gemm,
        int8_token_quant,
        layer_norm_int8,
    )
    from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul
    from pi05_vllm.ops.quant_linear import Int8W8A8Op
    from pi05_vllm.quant_formats import act_fake_quant, decode, encode

    torch.manual_seed(0)
    # 1. int8_token_quant vs act_fake_quant
    x = (torch.randn(192, 1152, device=DEV) * 0.8).to(torch.bfloat16)
    xq, xs = int8_token_quant(x)
    assert xq.dtype == torch.int8 and xs.dtype == torch.float32
    ref_q = act_fake_quant(x, "int8_token").float()
    got_q = (xq.float() * xs[:, None]).to(torch.bfloat16).float()
    torch.testing.assert_close(got_q, ref_q, atol=2e-2, rtol=1e-2)

    # 2. add_rmsnorm_int8 matches add_rmsnorm + int8_token_quant and mutates residual in place
    h = (torch.randn(192, 2048, device=DEV) * 0.5).to(torch.bfloat16)
    res_a = (torch.randn(192, 2048, device=DEV) * 0.5).to(torch.bfloat16)
    res_b = res_a.clone()
    w_rms = (1.0 + 0.05 * torch.randn(2048, device=DEV)).float()
    q_rms, s_rms = add_rmsnorm_int8(h, res_a, w_rms, 1e-6)
    y_ref = add_rmsnorm(h, res_b, w_rms, 1e-6)
    torch.testing.assert_close(res_a.float(), res_b.float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close((q_rms.float() * s_rms.reshape(-1, 1)).to(torch.bfloat16).float(),
                               act_fake_quant(y_ref, "int8_token").float(), atol=2e-2, rtol=1e-2)

    # 3. gelu_mul_int8 matches gelu_mul + int8_token_quant
    gu = (torch.randn(192, 2048, device=DEV) * 0.5).to(torch.bfloat16)
    q_gm, s_gm = gelu_mul_int8(gu)
    gm_ref = gelu_mul(gu)
    torch.testing.assert_close((q_gm.float() * s_gm.reshape(-1, 1)).to(torch.bfloat16).float(),
                               act_fake_quant(gm_ref, "int8_token").float(), atol=2e-2, rtol=1e-2)

    # 4. layer_norm_int8 matches F.layer_norm + int8_token_quant
    ln_w = (1.0 + 0.05 * torch.randn(1152, device=DEV)).to(torch.bfloat16)
    ln_b = (0.05 * torch.randn(1152, device=DEV)).to(torch.bfloat16)
    q_ln, s_ln = layer_norm_int8(x, ln_w, ln_b, 1e-6)
    ln_ref = torch.nn.functional.layer_norm(x.float(), (1152,), ln_w.float(), ln_b.float(), 1e-6).to(torch.bfloat16)
    torch.testing.assert_close((q_ln.float() * s_ln[:, None]).to(torch.bfloat16).float(),
                               act_fake_quant(ln_ref, "int8_token").float(), atol=2e-2, rtol=1e-2)

    # 5. int8_gemm (split=1 and split=2) with bias, GELU, and in-place residual epilogues
    w = (torch.randn(512, 1152, device=DEV) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(512, device=DEV) * 0.05).to(torch.bfloat16)
    res = (torch.randn(192, 512, device=DEV) * 0.5).to(torch.bfloat16)
    wc, ws = encode(w, "int8_channel")
    w_ref = decode(wc, ws, "int8_channel", torch.float32)
    x_ref = xq.float() * xs[:, None]
    for sp in (1, 2):
        cfg = Int8GemmConfig(64, 64, 64, sp, 4, 3)
        out_g = int8_gemm(xq, xs, wc.to(DEV), ws.to(DEV), cfg, bias=bias, gelu=True)
        ref_g = torch.nn.functional.gelu((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float(),
                                         approximate="tanh").to(torch.bfloat16)
        torch.testing.assert_close(out_g.float(), ref_g.float(), atol=4e-2, rtol=2e-2)

        out_r = res.clone()
        int8_gemm(xq, xs, wc.to(DEV), ws.to(DEV), cfg, bias=bias, residual=out_r, out=out_r)
        ref_r = ((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float() + res.float()).to(torch.bfloat16)
        torch.testing.assert_close(out_r.float(), ref_r.float(), atol=4e-2, rtol=2e-2)

    # 6. Int8W8A8Op with SigLIP fc2 non-64-multiple K=4304 -> padded K=4352
    x4304 = (torch.randn(192, 4304, device=DEV) * 0.5).to(torch.bfloat16)
    w4304 = (torch.randn(1152, 4304, device=DEV) * 0.03).to(torch.bfloat16)
    b4304 = (torch.randn(1152, device=DEV) * 0.05).to(torch.bfloat16)
    wc4, ws4 = encode(w4304, "int8_channel")
    op = Int8W8A8Op(wc4, ws4, DEV, bias=b4304)
    assert op.kp == 4352
    got4 = op(x4304)
    ref4 = (act_fake_quant(x4304, "int8_token").float() @ decode(wc4, ws4, "int8_channel", torch.float32).T
            + b4304.float()).to(torch.bfloat16)
    torch.testing.assert_close(got4.float(), ref4.float(), atol=4e-2, rtol=2e-2)


# ============================================================================== 3. EdgeEngine vs Pi05Torch Parity


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_edge_engine_vs_pi05torch_parity_merged_and_int8(tmp_path, monkeypatch):
    from pi05_train import fakequant
    from pi05_train.model import Pi05Torch
    from pi05_train.train_sampler import encode_student_prefix
    from pi05_vllm import quant_apply as qa
    from pi05_vllm.codec import load_hf_config_dict
    from pi05_vllm.edge import EdgeEngine
    from pi05_vllm.quant_formats import rtn

    ckpt = _write_synthetic_checkpoint(tmp_path / "ckpt_mini", n_vit=5, n_text=4, vit_mlp=256, text_mlp=256, exp_mlp=256)
    rng = np.random.default_rng(77)
    imgs_np = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    ids = [1, 14, 27, 42, 7, 19, 33, 55, 11, 29, 44, 62]
    noise_np = rng.standard_normal((15, 32)).astype(np.float32)

    ref_model = Pi05Torch(ckpt, device=DEV, dtype=torch.bfloat16)
    imgs_t = torch.from_numpy(imgs_np).unsqueeze(0).to(DEV)
    noise_t = torch.from_numpy(noise_np).view(1, 1, 15, 32).to(DEV)

    # BF16 parity: both pool2 and asym192 with early merge=vit:2, prop=both, depth=skip:1, schedule=euler2.
    for tok_mode in ("pool2", "asym192"):
        spec = f"tokens={tok_mode},merge=vit:2,prop=both,depth=skip:1,schedule=euler2"
        with torch.inference_mode():
            kv, valid, pos0, exp_bias = encode_student_prefix(
                ref_model, imgs_t, [ids], tokens=tok_mode, merge_vit=2, prop="both", skip=1,
            )
            ref_act = ref_model.sample(kv, valid, pos0, noise_t, "euler2", bias=exp_bias)[0, 0].float().cpu().numpy()

        with EdgeEngine(str(ckpt), lossy=spec, device=DEV, max_text_tokens=64) as eng:
            eng.capture(len(ids))
            got_act = eng.infer([imgs_np[0], imgs_np[1]], ids, noise=noise_np)

        assert np.isfinite(got_act).all()
        rel = float(np.linalg.norm(got_act - ref_act) / max(np.linalg.norm(ref_act), 1e-12))
        assert rel < 2e-2, f"{tok_mode} bf16 EdgeEngine vs Pi05Torch rel_l2={rel:.4e}"

    # Quantized q8i4e (W8A8 INT8 + int4_g128 expert) parity vs Pi05Torch + fakequant.
    monkeypatch.setattr(qa, "QUANT_DIR", tmp_path / "quant")
    cfg = load_hf_config_dict(ckpt)
    recipe = qa.RECIPES["q8i4e"]
    tensors = {}
    with qa.CheckpointReader(ckpt) as reader:
        for cls, (fmt, method) in recipe["weights"].items():
            for _, path in qa.target_modules(cfg, [cls]):
                pname = path + ".weight"
                w = qa.fused_checkpoint_tensor(reader, pname, torch.float32)
                codes, scales, _ = rtn(w, fmt)
                tensors[pname] = {"codes": codes, "scales": scales, "format": fmt, "method": method, "class": cls}
    qa.save_artifact("q8i4e_mini", recipe, str(ckpt), tensors, {"note": "unit_test"})

    fakequant.install(ref_model, "q8i4e_mini")
    try:
        with torch.inference_mode():
            kv, valid, pos0, exp_bias = encode_student_prefix(
                ref_model, imgs_t, [ids], tokens="asym192", merge_vit=2, prop="both", skip=1,
            )
            ref_q = ref_model.sample(kv, valid, pos0, noise_t, "euler2", bias=exp_bias)[0, 0].float().cpu().numpy()
    finally:
        fakequant._disable(ref_model)
        ref_model.__dict__.pop("_fq", None)

    q_spec = "tokens=asym192,merge=vit:2,prop=both,weights=q8i4e_mini,kernels=triton,depth=skip:1,schedule=euler2"
    with EdgeEngine(str(ckpt), lossy=q_spec, device=DEV, max_text_tokens=64) as eng:
        eng.capture(len(ids))
        got_q = eng.infer([imgs_np[0], imgs_np[1]], ids, noise=noise_np)
    assert np.isfinite(got_q).all()
    rel_q = float(np.linalg.norm(got_q - ref_q) / max(np.linalg.norm(ref_q), 1e-12))
    assert rel_q < 3e-2, f"q8i4e asym192 EdgeEngine vs Pi05Torch+fakequant rel_l2={rel_q:.4e}"


# ============================================================================== 4. End-to-End Mini Pipeline + Speedup


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_end_to_end_mini_fast2x_pipeline_and_gpu_speedup(tmp_path, monkeypatch):
    from pi05_train.data import augment_images_multicam
    from pi05_train.heads import SamplerHead
    from pi05_train.model import Pi05Torch
    from pi05_train.train_distill import Distilled, online_targets
    from pi05_train.train_sampler import Grid, encode_student_prefix, evaluate as eval_sampler, loss_fn, student
    from pi05_vllm import addons, quant_apply as qa
    from pi05_vllm.edge import EdgeEngine

    monkeypatch.setattr(qa, "QUANT_DIR", tmp_path / "quant")
    monkeypatch.setattr(addons, "ARTIFACT_DIR", tmp_path / "train")

    # 1. Mini teacher (6L Gemma/Expert + 8L SigLIP) with tokenizer + norm stats.
    teacher_dir = _write_synthetic_checkpoint(
        tmp_path / "teacher", n_vit=8, n_text=6, vit_mlp=512, text_mlp=1024, exp_mlp=512,
        seed=11, with_codec_files=True,
    )
    student_s1_dir = tmp_path / "student_fast2x_s1"
    student_dir = tmp_path / "student_fast2x"
    npz_path = _write_mini_droid_npz(tmp_path / "calib.npz", n_frames=4)

    # 2a. Stage-1 distillation on 4L/5L asym192 student (no QAT) -> export student_s1_dir.
    teacher = Pi05Torch(teacher_dir, device=DEV, dtype=torch.bfloat16)
    s1_args = types.SimpleNamespace(
        mode="student",
        model=str(teacher_dir),
        keep_text="0,1,3,5",
        keep_vit="0,1,3,5,7",
        init_weights=None,
        qat_recipe=None,
        ffn_keep=0,
        ffn_ls=False,
        freeze_vision=False,
        tokens="asym192",
        patches="all",
        merge_vit=2,
        prop="both",
        skip=1,
        kv_only="none",
        vit_drop="none",
        vit_par="none",
        tok_weight=1.0,
        kv_weight=1.0,
    )
    d_s1 = Distilled(s1_args, teacher)
    rng = np.random.default_rng(99)
    imgs_np = rng.integers(0, 256, (1, 2, 224, 224, 3), dtype=np.uint8)
    imgs_t = torch.from_numpy(imgs_np).to(DEV)
    ids = [[1, 10, 12, 15, 20, 25, 30, 35, 40, 45]]

    d_s1.refresh()
    d_s1.export(
        str(student_s1_dir),
        {"mode": "student", "tokens": "asym192", "merge_vit": 2, "prop": "both", "skip": 1,
         "levers": "tokens=asym192,merge=vit:2,prop=both,depth=skip:1"},
    )
    del d_s1

    # 2b. Verify multi-camera content-box augmentation (full-frame LIBERO & letterboxed DROID) + S2 online QAT.
    torch.manual_seed(42)
    aug_full = augment_images_multicam(imgs_t, p=1.0)
    assert aug_full.shape == imgs_t.shape and aug_full.dtype == torch.uint8
    assert not torch.equal(aug_full[:, 0], imgs_t[:, 0]) and not torch.equal(aug_full[:, 1], imgs_t[:, 1])

    lb_imgs = imgs_t.clone()
    lb_imgs[:, :, :49, :, :] = 0
    lb_imgs[:, :, 175:, :, :] = 0
    aug_lb = augment_images_multicam(lb_imgs, p=1.0)
    assert aug_lb[:, :, :49, :, :].sum().item() == 0 and aug_lb[:, :, 175:, :, :].sum().item() == 0
    assert aug_lb[:, :, 49:175, :, :].sum().item() > 0

    d_args = types.SimpleNamespace(**{**vars(s1_args), "init_weights": str(student_s1_dir), "qat_recipe": "q8i4e"})
    d = Distilled(d_args, teacher)
    opt = torch.optim.AdamW(d.parameters(), lr=1e-4)

    d.refresh()
    kv_s, valid_s, pos0_s, tok_s = d.prefix(aug_full, ids, checkpoint=False)
    assert tok_s.shape == (1, 192, 2048)
    with torch.no_grad(), d.teacher_view() as t_mod:
        tf = d.teacher_features(t_mod, aug_full, ids)
    x_on, t_on, v_on = online_targets(d, tf, b=1, samples=2, points=2)
    v_s = d.model.velocity(kv_s, valid_s, pos0_s, x_on, t_on, bias=d.exp_bias)
    loss = (v_s - v_on).pow(2).mean() + (tok_s - tf[4]).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in d.parameters())
    opt.step()

    d.export(
        str(student_dir),
        {"mode": "student", "tokens": "asym192", "merge_vit": 2, "prop": "both", "skip": 1,
         "levers": "tokens=asym192,merge=vit:2,prop=both,depth=skip:1"},
    )
    assert (student_dir / "config.json").exists()
    assert (student_dir / "paligemma_tokenizer.model").exists()

    # 3. Zero-vLLM PyTorch calibration (`calibrate_quant.py --engine torch --calib-lossy distilled`).
    cal_spec = importlib.util.spec_from_file_location("calibrate_quant", ROOT / "scripts/calibrate_quant.py")
    cal_mod = importlib.util.module_from_spec(cal_spec)
    cal_spec.loader.exec_module(cal_mod)
    cal_args = types.SimpleNamespace(
        model=str(student_dir),
        data=str(npz_path),
        frames=2,
        perturbed=0,
        noises=1,
        recipes="q8i4e",
        source="droid",
        calib_trials=None,
        suffix="_e2e",
        calib_lossy="distilled",
        engine="torch",
        device=str(DEV),
        gptq_block=128,
        damp=0.01,
        check_frames=2,
        out=str(tmp_path / "calib_e2e.json"),
    )
    cal_mod._calibrate_torch(cal_args, ["q8i4e"])
    assert (tmp_path / "quant" / "q8i4e_e2e.json").exists()
    assert (tmp_path / "quant" / "q8i4e_e2e.safetensors").exists()

    # 4. 2-pass SamplerHead training + teacher-referenced eval -> head.pt.
    s_model = Pi05Torch(student_dir, device=DEV, dtype=torch.bfloat16)
    head = SamplerHead(s_model.width, s_model.action_dim, s_model.horizon, hidden=128, blocks=1).to(DEV)
    grid = Grid(passes=2, t_mid=0.5, noise_scale=1.0, learn=True).to(DEV)
    h_opt = torch.optim.AdamW(list(head.parameters()) + list(grid.parameters()), lr=1e-3)
    with torch.no_grad():
        kv_st, valid_st, pos0_st, exp_b = encode_student_prefix(
            s_model, imgs_t, ids, tokens="asym192", merge_vit=2, prop="both", skip=1,
        )
        eps = torch.randn(1, 2, 15, 32, device=DEV)
        target = s_model.sample(kv_st, valid_st, pos0_st, eps, "euler10", bias=exp_b)
    for _ in range(2):
        pred = student(s_model, kv_st, valid_st, pos0_st, eps, grid, head, grad=True, bias=exp_b)
        l_h = loss_fn(pred, target, robot=8)
        assert torch.isfinite(l_h)
        h_opt.zero_grad(set_to_none=True)
        l_h.backward()
        h_opt.step()

    dev_item = (torch.from_numpy(imgs_np[0]), ids[0], {"n": 0})
    ev = eval_sampler(
        s_model, [dev_item], head.eval(), grid, robot=8, samples=2, batch=1, skip=1,
        tokens="asym192", merge_vit=2, prop="both", ref_model=teacher,
    )
    assert np.isfinite(ev["head"]["mse"])

    head_dir = tmp_path / "train" / "e2e_h"
    head_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"head": head.state_dict(), "head_config": head.config, "grid": grid.describe(),
         "args": {"tokens": "asym192", "merge_vit": 2, "prop": "both"}, "step": 2, "model": str(student_dir)},
        head_dir / "head.pt",
    )

    # 5. Live GPU CUDA-graph speedup: 4L/5L asym192 + q8i4e + 2-pass head vs 6L/8L bf16 euler10 teacher.
    del teacher, s_model, d
    torch.cuda.empty_cache()

    def bench_gpu_ms(model_path: pathlib.Path, lossy_spec: str) -> float:
        with EdgeEngine(str(model_path), lossy=lossy_spec, device=DEV, max_text_tokens=64) as eng:
            eng.capture(len(ids[0]))
            eng.time_gpu = True
            for _ in range(5):
                out = eng.infer([imgs_np[0, 0], imgs_np[0, 1]], ids[0], seed=0)
                assert np.isfinite(out).all()
            times = []
            for k in range(25):
                eng.infer([imgs_np[0, 0], imgs_np[0, 1]], ids[0], seed=k)
                times.append(eng.last_gpu_ms)
            return float(np.median(times))

    base_ms = bench_gpu_ms(teacher_dir, "lossless")
    fast_spec = (
        "tokens=asym192,merge=vit:2,prop=both,weights=q8i4e_e2e,kernels=triton,"
        "depth=skip:1,head=e2e_h,head_dtype=bf16"
    )
    fast_ms = bench_gpu_ms(student_dir, fast_spec)
    speedup = base_ms / fast_ms
    assert speedup > 2.0, f"expected >2.0x live GPU speedup, got {speedup:.2f}x ({base_ms:.2f} ms -> {fast_ms:.2f} ms)"
