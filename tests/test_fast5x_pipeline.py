"""Local CPU & GPU verification suite for Phase-3 (`fast5x` + `droid-r1-2x`) components.

Covers:
  1. `TreeWY64` orthogonality, zero-mean LayerNorm commutation, non-singular identity init + step-0 gradients,
     and exact end-to-end function preservation of `TreeWY64Rotator` + offline `export_weights()` in fp64.
  2. Blockwise GPTQ for `lin4` (`quant_formats.gptq(..., fmt="lin4")`): decode consistency and strictly lower
     Hessian-weighted output error than RTN `encode(..., "lin4")`.
  3. Two-stage hierarchical ViT merging (`tokens=hier128`) & `patches=letterbox` parity between `Pi05Torch` and
     standalone `EdgeEngine` (including Triton `patch_embed(row_start=3, row_end=13)` and `vit_attention_varlen`).
  4. Pinned in-graph `GpuImageResizer` bit-exactness against `resize_with_pad_gpu` on 256x256 and 180x320 frames
     plus interleaved 224x224 safety, and `wait_mode="hybrid"`.
  5. `SamplerHead(blocks=0, hidden=0)` & `SamplerHead(blocks=0, hidden=128)` + `EdgeEngine` integration.
  6. Greedy Tower-Aware Model Soup (`pi05_train/soup.py`), `augment_images_r1_perturb`, Phase-3 recipes (`q1v_p3`,
     `q4a8_p3`, `q4i8_p3`), and manifest presets (`libero-5x*`, `droid-5x*`, `droid-r1-2x*`).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pi05_train.data import augment_images_r1_perturb
from pi05_train.model import Pi05Torch, pack_prefix
from pi05_train.soup import blend_checkpoints, greedy_tower_soup
from pi05_train.train_sampler import Grid, encode_student_prefix
from pi05_vllm.addons import SamplerHead
from pi05_vllm.edge.preprocess import GpuImageResizer, prepare_raw_images_for_engine, resize_with_pad_gpu
from pi05_vllm.edge.runtime import EdgeEngine
from pi05_vllm.lossy import LossyConfig, hier128_stage2_layer
from pi05_vllm.manifest import load_manifest
from pi05_vllm.ops.vit_kernels import patch_embed, vit_attention_sdpa, vit_attention_varlen
from pi05_vllm.quant_apply import RECIPES
from pi05_vllm.quant_formats import decode, encode, gptq, weighted_error
from pi05_vllm.token_select import asym192_pool, hier128_wrist_pool, merged_image_positions, merged_key_bias_tiers
from pi05_vllm.treewy import TreeWY64Rotator, init_tree_wy64_identity, prefold_checkpoint_for_treewy, tree_wy64
from tests.test_fast2x_pipeline import _write_synthetic_checkpoint


def test_treewy64_orthogonality_zero_mean_and_step0_gradients():
    torch.manual_seed(0)
    # 1. Exact orthogonality in fp64 for unconstrained random reflections
    V = torch.randn(4, 64, 64, dtype=torch.float64)
    Q = tree_wy64(V, zero_mean=False)
    eye = torch.eye(64, dtype=torch.float64).expand_as(Q)
    assert (Q @ Q.transpose(-1, -2) - eye).abs().max().item() < 1e-13
    assert (Q.transpose(-1, -2) @ Q - eye).abs().max().item() < 1e-13

    # 2. Zero-mean reflections commute to machine precision with LayerNorm(..., ones, zeros)
    Q_zm = tree_wy64(V, zero_mean=True)
    ones = torch.ones(4, 64, 1, dtype=torch.float64)
    assert (Q_zm @ ones - ones).abs().max().item() < 1e-13
    assert (Q_zm.transpose(-1, -2) @ ones - ones).abs().max().item() < 1e-13

    # Verify full 1152-dim (18x64) LayerNorm commutation
    V18 = torch.randn(18, 64, 64, dtype=torch.float64)
    Q18 = tree_wy64(V18, zero_mean=True)
    x = torch.randn(5, 1152, dtype=torch.float64) * 3.5 + 7.2
    x_rot = torch.einsum("nbk,bmk->nbm", x.view(5, 18, 64), Q18).reshape(5, 1152)
    ln_x = F.layer_norm(x, (1152,), torch.ones(1152, dtype=torch.float64), torch.zeros(1152, dtype=torch.float64), 1e-6)
    ln_x_rot = torch.einsum("nbk,bmk->nbm", ln_x.view(5, 18, 64), Q18).reshape(5, 1152)
    ln_rot_x = F.layer_norm(x_rot, (1152,), torch.ones(1152, dtype=torch.float64), torch.zeros(1152, dtype=torch.float64), 1e-6)
    assert (ln_x_rot - ln_rot_x).abs().max().item() < 1e-13

    # 3. Identity init gives exact I_64 AND non-zero opposite gradients on paired reflections at step 0
    Vp = init_tree_wy64_identity((2,), num_reflections=64, zero_mean=True, seed=7, dtype=torch.float64)
    Qp = tree_wy64(Vp, zero_mean=True)
    assert (Qp - torch.eye(64, dtype=torch.float64)).abs().max().item() < 1e-14
    target_g = torch.randn_like(Qp)
    loss = (Qp * target_g).sum()
    loss.backward()
    assert Vp.grad is not None and Vp.grad.abs().max().item() > 1e-2
    assert (Vp.grad[:, 0::2] + Vp.grad[:, 1::2]).abs().max().item() < 1e-13


def test_treewy64_rotator_exact_function_preservation_fp64(tmp_path: pathlib.Path):
    ckpt = _write_synthetic_checkpoint(tmp_path, n_text=3, n_vit=4, text_mlp=256, vit_mlp=512, exp_mlp=256)
    m_orig = Pi05Torch(ckpt, device="cpu", dtype=torch.float64)
    imgs = torch.randint(0, 256, (1, 2, 224, 224, 3), dtype=torch.uint8)
    ids = [[2, 10, 20, 30, 40]]
    eps = torch.randn(1, 2, m_orig.horizon, m_orig.action_dim, dtype=torch.float64)

    with torch.no_grad():
        h0, pos0, valid0, p0 = pack_prefix(m_orig, imgs, ids)
        kv0 = m_orig.prefix(h0, pos0, valid0)
        y0 = m_orig.velocity(kv0, valid0, p0, eps, torch.ones(1, 2, dtype=torch.float64))

    # Pre-fold norms + global Hadamard(2048) + NON-TRIVIAL random TreeWY64 rotations & GeGLU scales
    folded, _ = prefold_checkpoint_for_treewy(m_orig.w, already_folded=False, fold_vit=True, hadamard_prefix=True,
                                              hadamard_seed=3, dtype=torch.float64)
    rot = TreeWY64Rotator(
        m_orig.L, m_orig.VL, d_prefix=2048, d_vit=1152, head_dim=256, num_heads=8, ffn_width=256,
        seed=5, device="cpu", dtype=torch.float64,
    )
    with torch.no_grad():
        rot.v_pre.add_(0.25 * torch.randn_like(rot.v_pre))
        rot.v_vit.add_(0.25 * torch.randn_like(rot.v_vit))
        rot.v_vo.add_(0.25 * torch.randn_like(rot.v_vo))
        rot.log_s_up.copy_(0.4 * torch.randn_like(rot.log_s_up))
        exported = rot.export_weights(folded, {}, dtype=torch.float64)

    m_rot = Pi05Torch(ckpt, device="cpu", dtype=torch.float64, weights=exported, cfg=m_orig.cfg)
    with torch.no_grad():
        h1, pos1, valid1, p1 = pack_prefix(m_rot, imgs, ids)
        kv1 = m_rot.prefix(h1, pos1, valid1)
        y1 = m_rot.velocity(kv1, valid1, p1, eps, torch.ones(1, 2, dtype=torch.float64))

    rel_err = float((y1 - y0).norm() / y0.norm().clamp(min=1e-12))
    # Pi05Torch.rms_norm and rope internally cast to fp32, so fp32 machine epsilon (~1e-6) is exact parity.
    assert rel_err < 5e-6, f"TreeWY64+Hadamard+GeGLU folding changed output by rel_err={rel_err:.3e}"


def test_treewy64_freeze_vision_qat_preserves_static_quant_and_clean_export(tmp_path: pathlib.Path):
    import types
    from pi05_train.train_distill import Distilled

    ckpt = _write_synthetic_checkpoint(tmp_path / "src", n_text=3, n_vit=4, text_mlp=256, vit_mlp=512, exp_mlp=256)
    teacher = Pi05Torch(ckpt, device="cpu", dtype=torch.bfloat16)
    args = types.SimpleNamespace(
        mode="student", model=str(ckpt), keep_text="all", keep_vit="all", init_weights=None,
        qat_recipe="q1v_p2", ffn_keep=0, ffn_ls=False, freeze_vision=True, treewy=True, seed=0,
        tokens="all", patches="all", merge_vit=None, prop="none", skip=0, kv_only="none",
        vit_drop="none", vit_par="none", tok_weight=0.0, kv_weight=0.0,
    )
    d = Distilled(args, teacher)
    k_vis = "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight"
    q_vis_before = d.model.w[k_vis].clone()
    clean_vis = d._frozen_clean[k_vis].clone()
    assert not torch.equal(q_vis_before, clean_vis)  # statically quantized by _setup_qat

    d.refresh()
    # refresh() must NOT overwrite statically fake-quantized frozen vision weights with clean copies
    assert torch.equal(d.model.w[k_vis], q_vis_before)

    exp_dir = tmp_path / "exported"
    d.export(str(exp_dir), {"test": True})
    m_exp = Pi05Torch(exp_dir, device="cpu", dtype=torch.bfloat16)
    # export() restores clean unquantized bf16 vision weights ready for calibrate_quant
    assert torch.equal(m_exp.w[k_vis], clean_vis)


def test_lin4_gptq_beats_rtn_and_decodes_cleanly():
    torch.manual_seed(42)
    n, k = 128, 256
    w = torch.randn(n, k, dtype=torch.float32) * 0.2
    # Correlated low-rank + diagonal input covariance so GPTQ error compensation has strong signal
    a = torch.randn(512, k, dtype=torch.float32)
    mix = torch.randn(k, k, dtype=torch.float32) * 0.08 + torch.eye(k)
    x = a @ mix
    x[:, :16] *= 5.0
    h = (x.T @ x) / len(x)

    c_rtn, s_rtn = encode(w, "lin4")
    q_rtn = decode(c_rtn, s_rtn, "lin4", dtype=torch.float32)
    c_gptq, s_gptq = gptq(w, h, "lin4", block=128, damp=0.01)
    q_gptq = decode(c_gptq, s_gptq, "lin4", dtype=torch.float32)

    assert c_gptq.shape == (n, k) and c_gptq.dtype == torch.uint8
    assert s_gptq.shape == (n, k // 16 + 1) and s_gptq.dtype == torch.float32
    err_rtn = weighted_error(w, q_rtn, h)
    err_gptq = weighted_error(w, q_gptq, h)
    assert err_gptq < 0.75 * err_rtn, f"Expected lin4 GPTQ ({err_gptq:.4e}) << RTN ({err_rtn:.4e})"


def test_lossy_digests_hier128_recipes_and_presets():
    # Backward-compatible digest invariants
    assert LossyConfig().digest() == "2ebc01e7b104"
    assert LossyConfig(patches="letterbox").digest() == "b5d847a24ed8"

    cfg = LossyConfig.parse("tokens=hier128,merge=vit:2,prop=both,depth=skip:2")
    assert cfg.num_image_tokens(256, 2, 16) == 128
    assert hier128_stage2_layer(2, 10) == 6
    assert hier128_stage2_layer(2, 4) == 4
    assert merged_image_positions("hier128", 2, 16) == merged_image_positions("pool2", 2, 16)
    assert merged_key_bias_tiers("hier128", 2, 16) == merged_key_bias_tiers("pool2", 2, 16)

    with pytest.raises(ValueError):
        LossyConfig.parse("tokens=hier128")  # requires merge=vit:K

    # Pooling consistency: asym192_pool followed by hier128_wrist_pool equals pool2
    x = torch.randn(2 * 256, 32)
    a192 = asym192_pool(x, 16)
    h128 = hier128_wrist_pool(a192, 16)
    p128 = torch.cat([
        x[:256].view(8, 2, 8, 2, 32).mean(dim=(1, 3)).reshape(64, 32),
        x[256:].view(8, 2, 8, 2, 32).mean(dim=(1, 3)).reshape(64, 32),
    ], dim=0)
    assert torch.allclose(h128, p128, atol=1e-6)

    for rec in ("q1v_p3", "q4a8_p3", "q4a8_p3_rtn", "q4i8_p3", "q4i8_p3_rtn"):
        assert rec in RECIPES
    presets = load_manifest()["presets"]
    for name in ("libero-5x", "libero-5x-rtx", "libero-5x-orin", "droid-5x", "droid-5x-rtx", "droid-5x-orin",
                 "droid-r1-2x", "droid-r1-2x-rtx", "droid-r1-2x-orin"):
        assert name in presets


def test_blocks0_sampler_head_and_r1_perturb_and_greedy_soup():
    # blocks=0 hidden=0 (pure linear residual) and blocks=0 hidden=128 (per-row MLP)
    for hidden in (0, 128):
        head = SamplerHead(width=1024, action_dim=32, horizon=15, hidden=hidden, blocks=0)
        hid = torch.randn(2, 15, 1024)
        x = torch.randn(2, 15, 32)
        eps = torch.randn(2, 15, 32)
        # Zero-init guarantees identity at step 0
        assert torch.allclose(head(hid, x, eps), x, atol=1e-6)
        head.cast_params_(torch.bfloat16)
        y = head(hid.bfloat16(), x, eps)
        assert y.dtype == torch.float32 and y.shape == (2, 15, 32)

    # r1_perturb preserves letterbox black bars as exact zeros
    imgs = torch.zeros(12, 2, 224, 224, 3, dtype=torch.uint8)
    imgs[:, :, 49:175, :, :] = torch.randint(10, 240, (12, 2, 126, 224, 3), dtype=torch.uint8)
    aug = augment_images_r1_perturb(imgs, 1.0)
    assert aug.shape == imgs.shape and aug.dtype == torch.uint8
    assert aug[:, :, :49, :, :].sum().item() == 0
    assert aug[:, :, 175:, :, :].sum().item() == 0

    # Greedy tower-aware model soup strictly improves over every individual candidate on a synthetic quadratic
    ckpts = [
        {"vision_tower.w": torch.tensor([1.0, 0.0]), "prefix_lm.w": torch.tensor([0.0, 1.0]), "prefix_lm.embed_tokens.weight": torch.tensor([5.0])},
        {"vision_tower.w": torch.tensor([0.0, 1.0]), "prefix_lm.w": torch.tensor([1.0, 0.0]), "prefix_lm.embed_tokens.weight": torch.tensor([5.0])},
    ]
    v_star, b_star = torch.tensor([0.5, 0.5]), torch.tensor([0.7, 0.3])

    def fake_eval(wv, wb):
        m = blend_checkpoints(ckpts, wv, wb, dtype=torch.float32)
        sc = float((m["vision_tower.w"] - v_star).pow(2).sum() + (m["prefix_lm.w"] - b_star).pow(2).sum())
        return {"combined_score": sc}

    wv, wb, rep = greedy_tower_soup(ckpts, fake_eval)
    assert rep["selected"]["combined_score"] < min(r["combined_score"] for r in rep["individual"])
    assert abs(sum(wv) - 1.0) < 1e-6 and abs(sum(wb) - 1.0) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_resizer_patch_embed_letterbox_hier128_and_hybrid_wait(tmp_path: pathlib.Path, monkeypatch):
    from pi05_vllm import addons

    dev = torch.device("cuda")
    # 1. GpuImageResizer bit-exactness vs resize_with_pad_gpu on 256x256 and 180x320 + interleaved 224x224 safety
    pixels = torch.full((2, 224, 224, 3), 99, dtype=torch.uint8, device=dev)
    for h_in, w_in in ((256, 256), (180, 320)):
        imgs = [np.random.default_rng(h_in).integers(0, 256, (h_in, w_in, 3), dtype=np.uint8) for _ in range(2)]
        resizer = GpuImageResizer(2, h_in, w_in, 224, pixels)
        pixels.fill_(123)  # dirty buffer to ensure in-graph zero_() restores clean letterbox bars
        resizer.stage_and_replay(imgs)
        torch.cuda.synchronize()
        ref = torch.stack([resize_with_pad_gpu(im, 224, 224, device=dev) for im in imgs], dim=0)
        assert torch.equal(pixels, ref), f"GpuImageResizer mismatch on {h_in}x{w_in}"
        normed = prepare_raw_images_for_engine(imgs, 224, gpu_resize=True, device=dev)
        assert isinstance(normed, list) and all(isinstance(a, np.ndarray) and a.shape == (h_in, w_in, 3) for a in normed)

    # 2. Triton patch_embed(row_start=3, row_end=13) and vit_attention_varlen((160, 160)) parity
    pix_u8 = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8, device=dev)
    pw32 = torch.randn(1152, 3, 14, 14, dtype=torch.float32, device=dev) * 0.05
    pw_nhwc = F.pad(pw32.permute(0, 2, 3, 1).reshape(1152, -1), (0, 64 - (14 * 14 * 3) % 64)).to(torch.bfloat16).contiguous()
    pb32 = torch.randn(1152, dtype=torch.float32, device=dev) * 0.05
    pos32 = torch.randn(256, 1152, dtype=torch.float32, device=dev) * 0.05
    got_pe = patch_embed(pix_u8, pw_nhwc, pb32, pos32, patch_size=14, row_start=3, row_end=13)
    x_f = pix_u8.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    ref_pe = (F.conv2d(x_f, pw32, pb32, stride=14).flatten(2).transpose(1, 2) + pos32)[:, 48:208].to(torch.bfloat16).reshape(320, 1152)
    assert (got_pe.float() - ref_pe.float()).abs().max().item() < 3e-2

    qkv = torch.randn(320, 3 * 1152, dtype=torch.bfloat16, device=dev) * 0.2
    got_att = vit_attention_varlen(qkv, (160, 160), 16, 72, 72 ** -0.5)
    ref_att = vit_attention_sdpa(qkv, 2, 160, 16, 72, 72 ** -0.5)
    assert (got_att.float() - ref_att.float()).abs().max().item() < 2e-2

    # 3. End-to-end EdgeEngine vs Pi05Torch parity for tokens=hier128, patches=letterbox, blocks=0 head, and wait_mode="hybrid"
    ckpt = _write_synthetic_checkpoint(tmp_path, n_text=4, n_vit=6, text_mlp=256, vit_mlp=512, exp_mlp=256)
    m = Pi05Torch(ckpt, device=dev, dtype=torch.bfloat16)
    raw_imgs = [np.random.default_rng(1).integers(0, 256, (180, 320, 3), dtype=np.uint8) for _ in range(2)]
    resized_imgs = [resize_with_pad_gpu(im, 224, 224, device=dev).cpu().numpy() for im in raw_imgs]
    imgs_t = torch.from_numpy(np.stack(resized_imgs))[None].to(dev)
    ids = [2, 11, 22, 33, 44, 55]
    noise = np.random.default_rng(99).standard_normal((m.horizon, m.action_dim)).astype(np.float32)
    noise_t = torch.from_numpy(noise)[None, None].to(dev)

    # 3a. tokens=hier128,merge=vit:2,prop=both,depth=skip:1 + blocks=0 head + in-graph 180x320 resize + hybrid wait
    monkeypatch.setattr(addons, "ARTIFACT_DIR", tmp_path)
    (tmp_path / "h_b0").mkdir(exist_ok=True)
    head_p = tmp_path / "h_b0" / "head.pt"
    head_b0 = SamplerHead(m.width, m.action_dim, m.horizon, hidden=0, blocks=0)
    grid_1 = Grid(1, 0.5, 1.0, learn=False, per_dim_noise=True, action_dim=m.action_dim)
    torch.save({"head": head_b0.state_dict(), "head_config": head_b0.config, "grid": grid_1.describe()}, head_p)

    with torch.no_grad():
        kv_h, valid_h, pos0_h, eb_h = encode_student_prefix(
            m, imgs_t, [ids], tokens="hier128", merge_vit=2, prop="both", skip=1
        )
        ref_h = m.sample(kv_h, valid_h, pos0_h, noise_t, "euler1", bias=eb_h)[0, 0].float().cpu().numpy()

    spec_h = "tokens=hier128,merge=vit:2,prop=both,depth=skip:1,head=h_b0,head_dtype=bf16"
    with EdgeEngine(str(ckpt), lossy=spec_h, device=dev, max_text_tokens=32, wait_mode="hybrid", gpu_resize=True) as eng:
        out_raw = eng.infer(raw_imgs, ids, noise=noise)
        out_224 = eng.infer(resized_imgs, ids, noise=noise)
        assert np.allclose(out_raw, out_224, atol=1e-4)
        assert np.max(np.abs(out_raw - ref_h)) < 4e-2, f"hier128 EdgeEngine vs Pi05Torch diff {np.max(np.abs(out_raw - ref_h))}"

    # 3b. patches=letterbox,depth=skip:1 parity
    with torch.no_grad():
        kv_l, valid_l, pos0_l, _ = encode_student_prefix(m, imgs_t, [ids], patches="letterbox", skip=1)
        ref_l = m.sample(kv_l, valid_l, pos0_l, noise_t, "euler2")[0, 0].float().cpu().numpy()

    with EdgeEngine(str(ckpt), lossy="patches=letterbox,depth=skip:1,schedule=euler2", device=dev, max_text_tokens=32,
                    wait_mode="hybrid", gpu_resize=True) as eng:
        out_l = eng.infer(raw_imgs, ids, noise=noise)
        rel_l2 = float(np.linalg.norm(out_l - ref_l) / max(np.linalg.norm(ref_l), 1e-6))
        assert rel_l2 < 2.5e-2 and np.max(np.abs(out_l - ref_l)) < 8e-2, (
            f"letterbox EdgeEngine vs Pi05Torch rel_l2={rel_l2:.4f}, max_abs={np.max(np.abs(out_l - ref_l)):.4f}"
        )

    # 3c. Selective depth=kv:1.2 (middle + tail KV-only layers) + asym192 parity & default wait_mode="event"
    kv_only_set = LossyConfig.parse("depth=kv:1.2").kv_only_layers(m.L)
    assert kv_only_set == frozenset({1, 2, 3})
    with torch.no_grad():
        kv_k, valid_k, pos0_k, eb_k = encode_student_prefix(
            m, imgs_t, [ids], tokens="asym192", merge_vit=1, prop="both", kv_only=kv_only_set,
        )
        ref_k = m.sample(kv_k, valid_k, pos0_k, noise_t, "euler2", bias=eb_k)[0, 0].float().cpu().numpy()

    spec_k = "tokens=asym192,merge=vit:1,prop=both,depth=kv:1.2,schedule=euler2"
    with EdgeEngine(str(ckpt), lossy=spec_k, device=dev, max_text_tokens=32, gpu_resize=True) as eng:
        assert eng.wait_mode == "event"
        out_k = eng.infer(raw_imgs, ids, noise=noise)
        rel_k = float(np.linalg.norm(out_k - ref_k) / max(np.linalg.norm(ref_k), 1e-6))
        assert rel_k < 2.5e-2 and np.max(np.abs(out_k - ref_k)) < 8e-2, (
            f"depth=kv EdgeEngine vs Pi05Torch rel_l2={rel_k:.4f}, max_abs={np.max(np.abs(out_k - ref_k)):.4f}"
        )

    # 4. CUDA TreeWY64 + Hadamard prefold + QAT refresh/backward/export (regression test for cuda/cpu signs mismatch)
    import types
    from pi05_train.train_distill import Distilled

    teacher_gpu = Pi05Torch(ckpt, device=dev, dtype=torch.bfloat16)
    args_gpu = types.SimpleNamespace(
        mode="student", model=str(ckpt), keep_text="all", keep_vit="all", init_weights=None,
        qat_recipe="q1v_p2", ffn_keep=0, ffn_ls=False, freeze_vision=False, treewy=True, seed=0,
        tokens="hier128", patches="all", merge_vit=2, prop="both", skip=1, kv_only="none",
        vit_drop="none", vit_par="none", tok_weight=0.1, kv_weight=0.1,
    )
    d_gpu = Distilled(args_gpu, teacher_gpu)
    d_gpu.refresh()
    kv_g, valid_g, pos0_g, _ = d_gpu.prefix(imgs_t, [ids], checkpoint=False)
    v_g = d_gpu.model.velocity(kv_g, valid_g, pos0_g, noise_t, torch.ones((1, 1), device=dev), bias=d_gpu.exp_bias)
    v_g.float().pow(2).mean().backward()
    assert d_gpu.rotator is not None and d_gpu.rotator.v_pre.grad is not None
    d_gpu.export(str(tmp_path / "treewy_gpu_export"), {"test": True})


def test_cacheset_final_and_whiten_weights(tmp_path: pathlib.Path):
    import json
    from pi05_train.distill import CacheSet
    from pi05_train.teacher_cache import sources_digest

    class _DummySet:
        def __init__(self, sources: list[str]):
            self.parts = [{"source": sources}]

        def __len__(self) -> int:
            return len(self.parts[0]["source"])

    class _DummyTrain:
        def __init__(self, sets: list[_DummySet]):
            self.sets = sets
            self.offsets = [0]
            for s in sets:
                self.offsets.append(self.offsets[-1] + len(s))

        def locate(self, n: int) -> tuple[int, int]:
            for k in range(len(self.sets)):
                if n < self.offsets[k + 1]:
                    return k, n - self.offsets[k]
            raise IndexError(n)

    s0, s1 = _DummySet(["ep0", "ep1", "ep2"]), _DummySet(["ep3", "ep4", "ep5", "ep6"])
    train = _DummyTrain([s0, s1])
    dirs = []
    times = [1.0 - k / 10.0 for k in range(10)]
    steps = [-0.1] * 10
    rng = np.random.default_rng(7)
    for idx, ds in enumerate((s0, s1)):
        d = tmp_path / f"cache_{idx}"
        d.mkdir()
        v = rng.standard_normal((len(ds), 4, 10, 15, 32)).astype(np.float16) * 0.2
        np.save(d / "v.npy", v)
        meta = {
            "complete": True,
            "frames": len(ds),
            "samples": 4,
            "horizon": 15,
            "action_dim": 32,
            "seed": 0,
            "times": times,
            "steps": steps,
            "sources_digest": sources_digest(ds),
        }
        (d / "meta.json").write_text(json.dumps(meta))
        dirs.append(str(d))

    cs = CacheSet(dirs, train)
    u_ns = cs.usable_indices()
    assert u_ns == list(range(7))
    fin = cs.final(u_ns)
    assert fin.shape == (7, 4, 15, 32) and torch.isfinite(fin).all()
    sigma_w = fin[:, :, :8, :8].float().var(dim=1).mean(dim=(0, 1)).sqrt().clamp(min=1e-3)
    dim_w = 1.0 / sigma_w.pow(2)
    dim_w = dim_w / dim_w.mean()
    assert dim_w.shape == (8,) and torch.isfinite(dim_w).all() and (dim_w > 0).all()
    assert abs(float(dim_w.mean()) - 1.0) < 1e-5
