"""CPU and live-CUDA tests for the pi0.5 Phase-2 (`fast3x`) 3.0x+ acceleration stack.

Covers:
  1. `LossyConfig` digest preservation, `*-3x*` manifest presets, `q1v_p2`/`q4a8_p2`/`q4i8` validation,
     progressive `FAST3X` subset invariant, and `bench/roofline.py` `w4a8_int8` >= 3.0x floors.
  2. Live CUDA kernel parity: `int4_w4a8_int8_gemm` & `Int4W4A8Int8Op` (`split=1,2,4`, bias/GELU/residual),
     single-kernel `vk.patch_embed`, single-launch 2-camera `vk.vit_attention_varlen` (`(64,64)` & `(64,128)`),
     and batched 3-layer KV-only tail `rope_stash_kv_batch`.
  3. Live CUDA-graph `EdgeEngine` vs `Pi05Torch` (`fakequant`) parity on an `8L/10L` `ffn_keep=256` synthetic
     checkpoint (`depth=skip:2` fused 3-layer KV-only tail, `pool2`, `merge=vit:2`, `prop=both`) for `q1v_p2`,
     `q4a8_p2`, and `q4i8` + compact 1-pass `--per-dim-noise` `SamplerHead(hidden=384, heads=6, blocks=1)`.
  4. Live GPU progressive pruning (`6L/8L` -> `5L/6L` -> `4L/5L` with `init_m`-consistent `--ffn-keep --ffn-ls`),
     joint trajectory + `t=1` MeanFlow + off-diagonal energy-distance loss, and per-dim noise `Grid` training.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.test_fast2x_pipeline import _write_synthetic_checkpoint

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAS_CUDA = torch.cuda.is_available()
DEV = torch.device("cuda") if HAS_CUDA else torch.device("cpu")


# ============================================================================== 1. CPU Unit Tests


def test_fast3x_presets_recipes_subsets_and_roofline():
    from pi05_train.train_distill import (
        FAST2X_KEEP_TEXT,
        FAST2X_KEEP_VIT,
        FAST3X_ASYM_KEEP_TEXT,
        FAST3X_ASYM_KEEP_VIT,
        FAST3X_KEEP_TEXT,
        FAST3X_KEEP_VIT,
    )
    from pi05_vllm import manifest, quant_apply as qa
    from pi05_vllm.lossy import LossyConfig

    # Backward-compatible digests must remain byte-identical.
    assert LossyConfig().digest() == "2ebc01e7b104"
    assert LossyConfig(patches="letterbox").digest() == "b5d847a24ed8"

    # FAST3X and FAST3X_ASYM layers must be exact subsets of FAST2X layers for progressive warm-start.
    kt2 = [int(x) for x in FAST2X_KEEP_TEXT.split(",")]
    kv2 = [int(x) for x in FAST2X_KEEP_VIT.split(",")]
    kt3 = [int(x) for x in FAST3X_KEEP_TEXT.split(",")]
    kv3 = [int(x) for x in FAST3X_KEEP_VIT.split(",")]
    kt3a = [int(x) for x in FAST3X_ASYM_KEEP_TEXT.split(",")]
    kv3a = [int(x) for x in FAST3X_ASYM_KEEP_VIT.split(",")]
    assert len(kt3) == 8 and len(kv3) == 10
    assert len(kt3a) == 9 and len(kv3a) == 12
    assert kv3a[:3] == [0, 1, 2]
    assert set(kt3).issubset(kt2) and set(kv3).issubset(kv2)
    assert set(kt3a).issubset(kt2) and set(kv3a).issubset(kv2)

    cfg_ns = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(hidden_size=1152, intermediate_size=4304, num_hidden_layers=10),
        text_config=types.SimpleNamespace(hidden_size=2048, intermediate_size=8192, num_hidden_layers=8),
        action_expert_config=types.SimpleNamespace(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=8, num_attention_heads=8, head_dim=256,
        ),
    )
    for rec in ("q1v_p2", "q4a8_p2", "q4i8", "q4i8_rtn"):
        assert rec in qa.RECIPES
        assert qa.recipe_formats_ok(qa.RECIPES[rec], cfg_ns) == [], rec

    for pname in ("libero-3x", "libero-3x-rtx", "libero-3x-orin", "droid-3x", "droid-3x-rtx", "droid-3x-orin"):
        entry = manifest.resolve_preset(pname)
        lcfg = LossyConfig.parse(entry["lossy"])
        assert lcfg.tokens == "asym192" and lcfg.merge_layer == 3 and lcfg.prop == "both" and lcfg.skip_layers == 2

    # Roofline confirms >= 3.0x hardware floor reduction across all 5 GPU classes (incl. Orin q4i8 w4a8_int8).
    spec = importlib.util.spec_from_file_location("roofline", ROOT / "bench/roofline.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)

    base_s = {
        "v": {"hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
              "num_hidden_layers": 27, "image_size": 224, "patch_size": 14},
        "p": {"hidden_size": 2048, "intermediate_size": 16384, "head_dim": 256,
              "num_attention_heads": 8, "num_key_value_heads": 1, "num_hidden_layers": 18},
        "e": {"hidden_size": 1024, "intermediate_size": 4096, "head_dim": 256,
              "num_attention_heads": 8, "num_key_value_heads": 1, "num_hidden_layers": 18},
        "horizon": 15, "action_dim": 32, "patches": 256, "cams": 2,
    }
    fast3_s = json.loads(json.dumps(base_s))
    fast3_s["v"]["num_hidden_layers"] = 10
    fast3_s["p"]["num_hidden_layers"] = 8
    fast3_s["p"]["intermediate_size"] = 8192
    fast3_s["e"]["num_hidden_layers"] = 8

    a17 = rl.lane(base_s, "q1v", 15, 3, 2, text=60, head_params=1_500_000)
    a17_orin = rl.lane(base_s, "q4w16", 15, 3, 2, text=60, head_params=1_500_000, head_bf16=True)
    f3_q1v = rl.lane(fast3_s, "q1v_p2", 5, 3, 1, text=60, head_params=1_900_000, head_bf16=True,
                     merge_vit=2, img_tokens=128)
    f3_q4 = rl.lane(fast3_s, "q4a8_p2", 5, 3, 1, text=60, head_params=1_900_000, head_bf16=True,
                    merge_vit=2, img_tokens=128)
    f3_q4i8 = rl.lane(fast3_s, "q4i8", 5, 3, 1, text=60, head_params=1_900_000, head_bf16=True,
                      merge_vit=2, img_tokens=128)

    # Check q4i8 actually accounts for int8 ops and reduced 0.53 B/w DRAM bytes.
    assert sum(c.f_i8 for c in f3_q4i8.values()) > 0
    assert sum(c.bytes() for c in f3_q4i8.values()) < sum(c.bytes() for c in f3_q1v.values())

    for dk, lane_cand in (("rtx", f3_q1v), ("l40s", f3_q4), ("l4", f3_q4), ("thor", f3_q4)):
        dev = rl.DEVICES[dk]
        base_ms = sum(c.floor_ms(dev) for c in a17.values())
        cand_ms = sum(c.floor_ms(dev) for c in lane_cand.values())
        assert base_ms / cand_ms >= 3.0, (dk, base_ms, cand_ms)
    orin_dev = rl.DEVICES["orin"]
    assert sum(c.floor_ms(orin_dev) for c in a17_orin.values()) / sum(
        c.floor_ms(orin_dev) for c in f3_q4i8.values()
    ) >= 3.0

    # Also verify 9L/12L asym192 FFN=8192 (`fast3x_asym`) >= 3.0x hardware floor across all 5 GPUs.
    fast3a_s = json.loads(json.dumps(base_s))
    fast3a_s["v"]["num_hidden_layers"] = 12
    fast3a_s["p"]["num_hidden_layers"] = 9
    fast3a_s["p"]["intermediate_size"] = 8192
    fast3a_s["e"]["num_hidden_layers"] = 9
    f3a_q1v = rl.lane(fast3a_s, "q1v_p2", 6, 3, 1, text=60, head_params=1_900_000, head_bf16=True,
                      merge_vit=3, img_tokens=192)
    f3a_q4i8 = rl.lane(fast3a_s, "q4i8", 6, 3, 1, text=60, head_params=1_900_000, head_bf16=True,
                       merge_vit=3, img_tokens=192)
    for dk in ("rtx", "l40s", "l4", "thor"):
        dev = rl.DEVICES[dk]
        base_ms = sum(c.floor_ms(dev) for c in a17.values())
        cand_ms = sum(c.floor_ms(dev) for c in f3a_q1v.values())
        assert base_ms / cand_ms >= 3.0, ("asym", dk, base_ms, cand_ms)
    assert sum(c.floor_ms(orin_dev) for c in a17_orin.values()) / sum(
        c.floor_ms(orin_dev) for c in f3a_q4i8.values()
    ) >= 3.0


# ============================================================================== 2. Live CUDA Kernel Parity Tests


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_w4a8_int8_patch_embed_varlen_attn_and_kv_batch_kernels():
    from pi05_vllm.ops import vit_kernels as vk
    from pi05_vllm.ops.int8_gemm import Int8GemmConfig, int4_w4a8_int8_gemm, int8_token_quant
    from pi05_vllm.ops.quant_linear import Int4W4A8Int8Op, pack_int4
    from pi05_vllm.ops.rope_stash import rope_cos_sin, rope_stash_kv_batch, rope_stash_kv_only
    from pi05_vllm.quant_formats import act_fake_quant, decode, encode

    torch.manual_seed(17)

    # 1. int4_w4a8_int8_gemm (split=1, 2, 4; bias, GELU, residual) & Int4W4A8Int8Op
    m, n, k = 192, 512, 1024
    x = (torch.randn(m, k, device=DEV) * 0.6).to(torch.bfloat16)
    w = (torch.randn(n, k, device=DEV) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(n, device=DEV) * 0.05).to(torch.bfloat16)
    res = (torch.randn(m, n, device=DEV) * 0.4).to(torch.bfloat16)
    codes, scales = encode(w, "int4_g128")
    packed = pack_int4(codes).contiguous()
    w_ref = decode(codes, scales, "int4_g128", torch.float32)
    xq, xs = int8_token_quant(x)
    x_ref = (xq.float() * xs[:, None])

    for sp in (1, 2, 4):
        cfg = Int8GemmConfig(64, 64, 64, sp, 4, 3)
        got = int4_w4a8_int8_gemm(xq, xs, packed, scales.float().contiguous(), cfg, bias=bias, gelu=True)
        ref = F.gelu((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float(), approximate="tanh").to(torch.bfloat16)
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=3e-2)

        out_r = res.clone()
        int4_w4a8_int8_gemm(xq, xs, packed, scales.float().contiguous(), cfg, bias=bias, residual=out_r, out=out_r)
        ref_r = ((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float() + res.float()).to(torch.bfloat16)
        torch.testing.assert_close(out_r.float(), ref_r.float(), atol=5e-2, rtol=3e-2)

    op = Int4W4A8Int8Op(codes, scales, DEV, bias=bias)
    got_op = op(x)
    ref_op = (act_fake_quant(x, "int8_token").float() @ w_ref.T + bias.float()).to(torch.bfloat16)
    torch.testing.assert_close(got_op.float(), ref_op.float(), atol=5e-2, rtol=3e-2)

    # 2. Single-kernel vk.patch_embed vs PyTorch F.conv2d + pos_emb
    pixels = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8, device=DEV)
    pw32 = (torch.randn(1152, 3, 14, 14, device=DEV) * 0.02).float()
    pb32 = (torch.randn(1152, device=DEV) * 0.01).float()
    pos32 = (torch.randn(256, 1152, device=DEV) * 0.02).float()
    pw_flat = pw32.permute(0, 2, 3, 1).reshape(1152, -1)
    pw_pad = F.pad(pw_flat, (0, 640 - pw_flat.shape[1])).to(torch.bfloat16).contiguous()

    got_pe = vk.patch_embed(pixels, pw_pad, pb32, pos32, patch_size=14)
    x_ref_pe = pixels.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    ref_pe = (F.conv2d(x_ref_pe, pw32, pb32, stride=14).flatten(2).transpose(1, 2) + pos32).to(torch.bfloat16).reshape(512, 1152)
    torch.testing.assert_close(got_pe.float(), ref_pe.float(), atol=3e-2, rtol=2e-2)

    # 3. Single-launch 2-camera vk.vit_attention_varlen for (64, 64) & (64, 128) vs vit_attention_sdpa
    for cam_seqs in ((64, 64), (64, 128)):
        rows = sum(cam_seqs)
        qkv = (torch.randn(rows, 3 * 1152, device=DEV) * 0.3).to(torch.bfloat16)
        got_a = vk.vit_attention_varlen(qkv, cam_seqs, heads=16, hd=72, scale=72 ** -0.5)
        ref_parts = []
        off = 0
        for s in cam_seqs:
            ref_parts.append(vk.vit_attention_sdpa(qkv[off : off + s], 1, s, 16, 72, 72 ** -0.5))
            off += s
        ref_a = torch.cat(ref_parts, dim=0)
        torch.testing.assert_close(got_a.float(), ref_a.float(), atol=2e-2, rtol=1e-2)

    # 4. Batched 3-layer KV-only tail rope_stash_kv_batch vs per-layer rope_stash_kv_only
    n_tok, n_tail, hd, n_slots = 188, 3, 256, 256
    kv_all = (torch.randn(n_tok, n_tail * 2 * hd, device=DEV) * 0.5).to(torch.bfloat16)
    positions = torch.arange(n_tok, dtype=torch.int64, device=DEV)
    cos, sin = rope_cos_sin(512, hd)
    cos, sin = cos.to(DEV), sin.to(DEV)
    stash_batch = torch.zeros(n_tail, n_slots, 2 * hd, dtype=torch.bfloat16, device=DEV)
    stash_loop = torch.zeros_like(stash_batch)
    rope_stash_kv_batch(kv_all, positions, cos, sin, stash_batch, hd)
    for li in range(n_tail):
        sl = kv_all[:, li * 2 * hd : (li + 1) * 2 * hd].contiguous()
        rope_stash_kv_only(sl, positions, cos, sin, stash_loop[li], hd)
    assert torch.equal(stash_batch, stash_loop)


# ============================================================================== 3. EdgeEngine CUDA-Graph Parity (8L/10L)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_edge_engine_fast3x_parity_recipes_and_per_dim_noise_head(tmp_path, monkeypatch):
    from pi05_train import fakequant
    from pi05_train.heads import SamplerHead
    from pi05_train.model import Pi05Torch
    from pi05_train.train_sampler import Grid, encode_student_prefix, student
    from pi05_vllm import addons, quant_apply as qa
    from pi05_vllm.codec import load_hf_config_dict
    from pi05_vllm.edge import EdgeEngine
    from pi05_vllm.quant_formats import rtn

    monkeypatch.setattr(qa, "QUANT_DIR", tmp_path / "quant")
    monkeypatch.setattr(addons, "ARTIFACT_DIR", tmp_path / "train")

    ckpt = _write_synthetic_checkpoint(
        tmp_path / "ckpt_8l10l", n_vit=10, n_text=8, vit_mlp=256, text_mlp=256, exp_mlp=256, seed=23,
    )
    rng = np.random.default_rng(101)
    imgs_np = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    ids = [1, 14, 27, 42, 7, 19, 33, 55, 11, 29, 44, 62]
    noise_np = rng.standard_normal((15, 32)).astype(np.float32)

    ref_model = Pi05Torch(ckpt, device=DEV, dtype=torch.bfloat16)
    imgs_t = torch.from_numpy(imgs_np).unsqueeze(0).to(DEV)
    noise_t = torch.from_numpy(noise_np).view(1, 1, 15, 32).to(DEV)

    # Save a compact 1-pass per-dim-noise SamplerHead (hidden=384, heads=6, blocks=1) with non-trivial weights & noise vec.
    torch.manual_seed(5)
    head = SamplerHead(width=1024, action_dim=32, horizon=15, hidden=384, mix=True, heads=6, blocks=1).to(DEV).eval()
    with torch.no_grad():
        head.out[-1].weight.normal_(0.0, 0.02)
        head.out[-1].bias.normal_(0.0, 0.01)
    grid = Grid(passes=1, t_mid=0.5, noise_scale=1.0, learn=True, per_dim_noise=True, action_dim=32).to(DEV)
    with torch.no_grad():
        grid.log_g_vec.copy_(torch.linspace(-0.2, 0.25, 32, device=DEV))
    head_dir = tmp_path / "train" / "h3x_p1"
    head_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"head": head.state_dict(), "head_config": head.config, "grid": grid.describe(),
         "args": {"tokens": "pool2", "merge_vit": 2, "prop": "both"}, "step": 10, "model": str(ckpt)},
        head_dir / "head.pt",
    )

    cfg = load_hf_config_dict(ckpt)
    for rec_name in ("q1v_p2", "q4a8_p2", "q4i8_rtn"):
        recipe = qa.RECIPES[rec_name]
        tensors = {}
        with qa.CheckpointReader(ckpt) as reader:
            for cls, (fmt, method) in recipe["weights"].items():
                for _, path in qa.target_modules(cfg, [cls]):
                    pname = path + ".weight"
                    w = qa.fused_checkpoint_tensor(reader, pname, torch.float32)
                    codes, scales, _ = rtn(w, fmt)
                    tensors[pname] = {"codes": codes, "scales": scales, "format": fmt, "method": method, "class": cls}
        art_name = f"{rec_name}_p2test"
        qa.save_artifact(art_name, recipe, str(ckpt), tensors, {"note": "fast3x_test"})

        fakequant.install(ref_model, art_name)
        try:
            with torch.inference_mode():
                kv, valid, pos0, exp_bias = encode_student_prefix(
                    ref_model, imgs_t, [ids], tokens="pool2", merge_vit=2, prop="both", skip=2,
                )
                ref_act = student(ref_model, kv, valid, pos0, noise_t, grid, head, grad=False, bias=exp_bias)[0, 0]
                ref_np = ref_act.float().cpu().numpy()
        finally:
            fakequant._disable(ref_model)
            ref_model.__dict__.pop("_fq", None)

        spec = (
            f"tokens=pool2,merge=vit:2,prop=both,weights={art_name},kernels=triton,"
            f"depth=skip:2,head=h3x_p1,head_dtype=bf16"
        )
        with EdgeEngine(str(ckpt), lossy=spec, device=DEV, max_text_tokens=64) as eng:
            # Verify 3-layer fused KV-only tail (layers 5, 6, 7) and per-dim noise vector are active.
            assert eng.w.tail_kv_start == 5 and eng.w.tail_kv_w is not None
            assert eng.noise_gvec is not None and eng.noise_gvec.shape == (32,)
            if rec_name == "q4i8_rtn":
                from pi05_vllm.ops.quant_linear import Int4W4A8Int8Op, Int8W8A8Op

                assert isinstance(eng.w.prefix_layers[0].gate_up, Int4W4A8Int8Op)
                assert isinstance(eng.w.prefix_layers[0].qkv, Int8W8A8Op)
                assert isinstance(eng.w.prefix_layers[0].o, Int8W8A8Op)
                assert isinstance(eng.w.vit_layers[0].fc1, Int4W4A8Int8Op)
                assert isinstance(eng.w.vit_layers[0].o, Int8W8A8Op)
                assert isinstance(eng.w.proj, Int8W8A8Op)
            eng.capture(len(ids))
            got_np = eng.infer([imgs_np[0], imgs_np[1]], ids, noise=noise_np)

        assert np.isfinite(got_np).all()
        rel = float(np.linalg.norm(got_np - ref_np) / max(np.linalg.norm(ref_np), 1e-12))
        assert rel < 4e-2, f"{rec_name} EdgeEngine vs Pi05Torch+fakequant rel_l2={rel:.4e}"


# ============================================================================== 4. Progressive Pruning + MeanFlow Test


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_progressive_pruning_ffn_ls_meanflow_and_per_dim_sampler(tmp_path):
    from pi05_train.heads import SamplerHead
    from pi05_train.model import Pi05Torch
    from pi05_train.train_distill import Distilled, energy_distance
    from pi05_train.train_sampler import Grid, encode_student_prefix, loss_fn, student
    from pi05_train.train_tokens import weighted_mse

    teacher_dir = _write_synthetic_checkpoint(
        tmp_path / "teacher_6l8l", n_vit=8, n_text=6, vit_mlp=256, text_mlp=256, exp_mlp=256,
        seed=31, with_codec_files=True,
    )
    mid_dir = tmp_path / "student_5l6l"
    final_dir = tmp_path / "student_4l5l_ffn128"

    teacher = Pi05Torch(teacher_dir, device=DEV, dtype=torch.bfloat16)
    rng = np.random.default_rng(55)
    calib_items = [
        (torch.from_numpy(rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)),
         [1, 10, 12, 15, 20, 25, 30, 35], {"n": i})
        for i in range(4)
    ]

    # Stage A: 6L/8L -> 5L/6L intermediate student (`fast2x`-style)
    s_mid_args = types.SimpleNamespace(
        mode="student", model=str(teacher_dir), keep_text="0,1,2,4,5", keep_vit="0,1,2,4,6,7",
        init_weights=None, qat_recipe=None, ffn_keep=0, ffn_ls=False, freeze_vision=False,
        tokens="asym192", patches="all", merge_vit=2, prop="both", skip=1, kv_only="none",
        vit_drop="none", vit_par="none", tok_weight=1.0, kv_weight=1.0,
    )
    d_mid = Distilled(s_mid_args, teacher)
    d_mid.refresh()
    d_mid.export(
        str(mid_dir),
        {"mode": "student", "tokens": "asym192", "merge_vit": 2, "prop": "both", "skip": 1,
         "levers": "tokens=asym192,merge=vit:2,prop=both,depth=skip:1"},
    )
    del d_mid

    # Stage B: progressive warm-start 5L/6L -> 4L/5L (subset of keep_text/keep_vit) + init_m-consistent ffn_keep=128 --ffn-ls
    s_fin_args = types.SimpleNamespace(
        mode="student", model=str(teacher_dir), keep_text="0,1,4,5", keep_vit="0,1,4,6,7",
        init_weights=str(mid_dir), qat_recipe="q4i8_rtn", ffn_keep=128, ffn_ls=True, freeze_vision=False,
        tokens="pool2", patches="all", merge_vit=2, prop="both", skip=1, kv_only="none",
        vit_drop="none", vit_par="none", tok_weight=1.0, kv_weight=1.0,
    )
    d_fin = Distilled(s_fin_args, teacher, calib_frames=calib_items)
    assert d_fin.cfg["text_config"]["intermediate_size"] == 128
    assert d_fin.model.w["prefix_lm.layers.0.mlp.gate_proj.weight"].shape == (128, 2048)
    assert d_fin.model.w["prefix_lm.layers.0.mlp.down_proj.weight"].shape == (2048, 128)

    # Joint trajectory velocity + t=1 MeanFlow + off-diagonal paired energy-distance step
    opt = torch.optim.AdamW(d_fin.parameters(), lr=1e-4)
    imgs_b = torch.stack([it[0] for it in calib_items[:2]], dim=0).to(DEV)
    ids_b = [it[1] for it in calib_items[:2]]
    d_fin.refresh()
    kv_s, valid_s, pos0_s, _ = d_fin.prefix(imgs_b, ids_b, checkpoint=False)
    b, s_n, j_n = 2, 3, 2
    x_sel = torch.randn(b, s_n * j_n, 15, 32, device=DEV)
    t_sel = torch.full((b, s_n * j_n), 0.5, device=DEV)
    v_t = torch.randn_like(x_sel)
    eps = torch.randn(b, s_n, 15, 32, device=DEV)
    fin_all = torch.randn(b, 4, 15, 32, device=DEV)
    pick = torch.tensor([0, 1, 2])
    v_all = d_fin.model.velocity(
        kv_s, valid_s, pos0_s,
        torch.cat([x_sel, eps], dim=1),
        torch.cat([t_sel, torch.ones((b, s_n), device=DEV)], dim=1),
        bias=d_fin.exp_bias,
    )
    v_s, v_mf = v_all[:, : s_n * j_n], v_all[:, s_n * j_n :]
    x0_hat = eps.float() - v_mf.float()
    loss_v = weighted_mse(v_s, v_t, robot=8)
    loss_mf = weighted_mse(x0_hat, fin_all[:, pick], robot=8)
    loss_e = energy_distance(x0_hat[:, :, :8, :8], fin_all[:, :, :8, :8].float(), pair=pick).mean()
    loss = loss_v + 0.35 * loss_mf + 0.05 * loss_e
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in d_fin.parameters())
    opt.step()

    d_fin.export(
        str(final_dir),
        {"mode": "student", "tokens": "pool2", "merge_vit": 2, "prop": "both", "skip": 1,
         "meanflow_weight": 0.35, "levers": "tokens=pool2,merge=vit:2,prop=both,depth=skip:1"},
    )
    assert (final_dir / "config.json").exists()

    # Compact 1-pass SamplerHead(hidden=384, heads=6, blocks=1) + per-dim noise Grid + energy distance
    s_mod = Pi05Torch(final_dir, device=DEV, dtype=torch.bfloat16)
    head = SamplerHead(s_mod.width, s_mod.action_dim, s_mod.horizon, hidden=384, heads=6, blocks=1).to(DEV)
    grid = Grid(passes=1, t_mid=0.5, noise_scale=1.0, learn=True, per_dim_noise=True, action_dim=32).to(DEV)
    assert grid.log_g_vec is not None and grid.log_g_vec.requires_grad
    h_opt = torch.optim.AdamW(list(head.parameters()) + [grid.log_g_vec], lr=1e-3)
    with torch.no_grad():
        kv_h, valid_h, pos0_h, exp_b = encode_student_prefix(
            s_mod, imgs_b[:1], ids_b[:1], tokens="pool2", merge_vit=2, prop="both", skip=1,
        )
    pred = student(s_mod, kv_h, valid_h, pos0_h, eps[:1], grid, head, grad=True, bias=exp_b)
    lh = loss_fn(pred, fin_all[:1, pick], robot=8) + 0.05 * energy_distance(
        pred[:, :, :8, :8].float(), fin_all[:1, :, :8, :8].float(), pair=pick
    ).mean()
    assert torch.isfinite(lh)
    h_opt.zero_grad(set_to_none=True)
    lh.backward()
    assert grid.log_g_vec.grad is not None and grid.log_g_vec.grad.abs().sum().item() > 0
    h_opt.step()
    desc = grid.describe()
    assert "noise_scale_vec" in desc and len(desc["noise_scale_vec"]) == 32
