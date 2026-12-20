"""GPU tests for the standalone zero-vLLM edge runtime, W4A8/W4A16 kernels, GPU resize, and parity."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEV = torch.device("cuda")
CC = torch.cuda.get_device_capability()


@pytest.mark.skipif(CC < (8, 9), reason="lin4 W4A8 needs FP8 tensor cores (SM89+)")
@pytest.mark.parametrize("shape", [(576, 1152, 4352), (576, 4352, 1152), (576, 2048, 4096)])
@pytest.mark.parametrize("split", [1, 2])
def test_lin4_w4a8_epilogues_match_reference(shape, split):
    from pi05_vllm.ops.vit_kernels import token_quant
    from pi05_vllm.ops.w4a8 import W4Config, lin4_dequantize, lin4_gemm, lin4_pack, lin4_quantize

    m, k, n = shape
    if k % (64 * split):
        pytest.skip("k not divisible by block_k * split")
    torch.manual_seed(m + k + n + split)
    x = (torch.randn(m, k, device=DEV) * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device=DEV) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(n, device=DEV) * 0.05).to(torch.bfloat16)
    res = (torch.randn(m, n, device=DEV) * 0.5).to(torch.bfloat16)

    nib, base, ws = lin4_quantize(w)
    words = lin4_pack(nib)
    xq, xs = token_quant(x)
    w_ref = lin4_dequantize(nib, base, ws)
    x_ref = xq.float() * xs[:, None]
    cfg = W4Config(64, 64, 64, split, 4, 3)

    out_gelu = lin4_gemm(xq, xs, words, base, ws, cfg, bias=bias, gelu=True)
    ref_gelu = torch.nn.functional.gelu((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float(),
                                        approximate="tanh").to(torch.bfloat16)
    torch.testing.assert_close(out_gelu.float(), ref_gelu.float(), atol=3e-2, rtol=2e-2)

    out_res = res.clone()
    lin4_gemm(xq, xs, words, base, ws, cfg, bias=bias, residual=out_res, out=out_res)
    ref_res = ((x_ref @ w_ref.T + bias.float()).to(torch.bfloat16).float() + res.float()).to(torch.bfloat16)
    torch.testing.assert_close(out_res.float(), ref_res.float(), atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("shape", [(512, 1152, 4352), (576, 2048, 4096), (576, 4096, 2048)])
@pytest.mark.parametrize("split", [1, 2])
def test_int4_w4a16_epilogues_match_reference(shape, split):
    from pi05_vllm.ops.quant_linear import pack_int4
    from pi05_vllm.ops.w4a8 import W4Config, int4_w4a16_gemm
    from pi05_vllm.quant_formats import decode, encode

    m, k, n = shape
    torch.manual_seed(m + k + n + split)
    x = (torch.randn(m, k, device=DEV) * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device=DEV) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(n, device=DEV) * 0.05).to(torch.bfloat16)
    res = (torch.randn(m, n, device=DEV) * 0.5).to(torch.bfloat16)

    codes, scales = encode(w, "int4_g128")
    packed = pack_int4(codes).contiguous()
    w_ref = decode(codes, scales, "int4_g128", torch.bfloat16)
    cfg = W4Config(64, 64, 64, split, 4, 3)

    out_gelu = int4_w4a16_gemm(x, packed, scales, cfg, bias=bias, gelu=True)
    ref_gelu = torch.nn.functional.gelu((x.float() @ w_ref.float().T + bias.float()).to(torch.bfloat16).float(),
                                        approximate="tanh").to(torch.bfloat16)
    torch.testing.assert_close(out_gelu.float(), ref_gelu.float(), atol=3e-2, rtol=2e-2)

    out_res = res.clone()
    int4_w4a16_gemm(x, packed, scales, cfg, bias=bias, residual=out_res, out=out_res)
    ref_res = ((x.float() @ w_ref.float().T + bias.float()).to(torch.bfloat16).float() + res.float()).to(torch.bfloat16)
    torch.testing.assert_close(out_res.float(), ref_res.float(), atol=3e-2, rtol=2e-2)


def test_rope_stash_kv_only_matches_full():
    from pi05_vllm.ops.rope_stash import rope_cos_sin, rope_stash_direct, rope_stash_kv_only

    torch.manual_seed(42)
    n, hq, d, slots = 576, 8, 256, 1040
    qkv = torch.randn(n, (hq + 2) * d, dtype=torch.bfloat16, device=DEV)
    pos = torch.arange(n, dtype=torch.int64, device=DEV)
    cos, sin = (t.to(DEV) for t in rope_cos_sin(slots, d))
    st_full = torch.zeros(slots, 2 * d, dtype=torch.bfloat16, device=DEV)
    st_kv = torch.zeros(slots, 2 * d, dtype=torch.bfloat16, device=DEV)
    rope_stash_direct(qkv, pos, cos, sin, st_full, hq, d)
    rope_stash_kv_only(qkv[:, hq * d :].contiguous(), pos, cos, sin, st_kv, d)
    assert torch.equal(st_full, st_kv)


@pytest.mark.parametrize("hw", [(180, 320), (480, 640), (224, 224)])
def test_resize_with_pad_gpu_matches_pil(hw):
    from pi05_vllm.edge.preprocess import resize_with_pad_gpu
    from pi05_vllm.openpi_compat import resize_with_pad

    h, w = hw
    yy = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    img = np.stack([np.broadcast_to(yy, (h, w)), np.broadcast_to(xx, (h, w)),
                    0.5 * (yy + xx)], axis=-1).round().astype(np.uint8)
    ref = resize_with_pad(img, 224, 224)
    got = resize_with_pad_gpu(img, 224, 224, device=DEV).cpu().numpy()
    assert got.shape == (224, 224, 3) and got.dtype == np.uint8
    if hw == (224, 224):
        assert np.array_equal(got, ref)
    else:
        diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        assert float(diff.mean()) < 1.0 and int(diff.max()) <= 3


@pytest.mark.skipif(not (ROOT / "checkpoints/pi05_droid_vllm/config.json").exists(), reason="checkpoint missing")
def test_edge_engine_parity_and_event_wait():
    """Verify standalone EdgeEngine matches golden reference, event==spin wait bitwise, and infer_many==infer."""
    from pi05_vllm.edge import EdgePolicy
    from pi05_vllm.openpi_compat import image_to_uint8
    from pi05_vllm.samples import droid_observation

    pol_ev = EdgePolicy(str(ROOT / "checkpoints/pi05_droid_vllm"), wait_mode="event", capture_all=False)
    pol_ev.engine.capture([64, 80])
    obs = droid_observation(0)
    nz = np.random.default_rng(123).standard_normal((15, 32)).astype(np.float32)
    out_ev = pol_ev.infer({**obs, "noise": nz})["actions"]
    pol_ev.engine.wait_mode = "spin"
    out_sp = pol_ev.infer({**obs, "noise": nz})["actions"]
    assert np.array_equal(out_ev, out_sp)

    parsed = pol_ev.codec.observation(obs)
    ids = pol_ev.codec.prompt_ids_only(parsed)
    imgs_u8 = [image_to_uint8(im, 224) for im in (parsed.exterior_image, parsed.wrist_image)]
    noises = np.random.default_rng(7).standard_normal((4, 15, 32)).astype(np.float32)
    many = pol_ev.engine.infer_many(imgs_u8, ids, noises)
    for k in range(4):
        one = pol_ev.engine.infer(imgs_u8, ids, noise=noises[k])
        assert np.array_equal(many[k], one)

    golden_p = ROOT / "golden/pi05_droid_golden.npz"
    if golden_p.exists():
        g = np.load(golden_p)
        for i in (0, 1):
            # Normalized-action parity on exact golden images & tokens (matches baseline_pt_parity norm_rel_l2 < 0.015).
            imgs_g = [g[f"images_{i}"][k] for k in range(2)]
            toks_g = g[f"tokens_{i}"].tolist()
            out_norm = pol_ev.engine.infer(imgs_g, toks_g, noise=g["noise"][i])
            ref_norm = g["actions_norm"][i]
            rel_norm = float(np.linalg.norm(out_norm - ref_norm) / np.linalg.norm(ref_norm))
            assert rel_norm < 0.015, f"sample {i}: EdgeEngine vs openpi golden norm_rel_l2 {rel_norm}"
            # End-to-end EdgePolicy (with GPU resize) vs golden robot actions (parity_tuned.json per-sample up to 0.089).
            out_rob = pol_ev.infer({**droid_observation(i), "noise": g["noise"][i]})["actions"]
            ref_rob = g["actions"][i]
            rel_rob = float(np.linalg.norm(out_rob - ref_rob) / np.linalg.norm(ref_rob))
            assert rel_rob < 0.08, f"sample {i}: EdgePolicy vs openpi golden robot_rel_l2 {rel_rob}"
