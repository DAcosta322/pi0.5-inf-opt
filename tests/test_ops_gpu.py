"""GPU tests for the custom ops: fp32 RoPE + stash, and the expert attention reformulation."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from pi05_vllm.ops.expert_attn import ExpertAttention, TritonExpertAttention, expert_attention_reference  # noqa: E402
from pi05_vllm.ops.rope_stash import STASH_BLOCK, register_stash, rope_cos_sin, rope_reference, rope_stash  # noqa: E402

DEV = torch.device("cuda")
HAS_PDL = torch.cuda.get_device_capability() >= (9, 0)
PDL_OPTS = (False, True) if HAS_PDL else (False,)
NQ, D = 8, 256


def _stash(layers: int, slots: int, key: str) -> torch.Tensor:
    s = torch.full((layers, slots, 2 * D), float("nan"), dtype=torch.bfloat16, device=DEV)
    register_stash(key, s)
    return s


@pytest.mark.parametrize("num_tokens", [1, 15, 577])
def test_rope_stash_prefix(num_tokens):
    torch.manual_seed(num_tokens)
    slots = 1040
    stash = _stash(2, slots, "t-prefix")
    cos, sin = (t.to(DEV) for t in rope_cos_sin(slots, D))
    qkv = torch.randn(num_tokens, (NQ + 2) * D, device=DEV).to(torch.bfloat16)
    pos = torch.arange(num_tokens, device=DEV)
    q, k = rope_stash(qkv, pos, cos, sin, "t-prefix", 1, NQ, D)
    q_ref = rope_reference(qkv[:, : NQ * D], pos, D)
    k_ref = rope_reference(qkv[:, NQ * D : (NQ + 1) * D], pos, D)
    # Same fp32 formula and one bf16 rounding; FMA contraction / trig ulps may flip a rare bf16 rounding.
    torch.testing.assert_close(q, q_ref, atol=1e-5, rtol=2**-7)
    torch.testing.assert_close(k, k_ref, atol=1e-5, rtol=2**-7)
    assert (q != q_ref).float().mean() < 1e-3
    torch.testing.assert_close(stash[1, :num_tokens, :D], k, atol=0, rtol=0)
    torch.testing.assert_close(stash[1, :num_tokens, D:], qkv[:, (NQ + 1) * D :], atol=0, rtol=0)
    assert torch.isnan(stash[0]).all() and torch.isnan(stash[1, num_tokens:].float()).all()


def test_rope_stash_suffix_offset():
    slots, p, h = 1040, 571, 15
    stash = _stash(1, slots, "t-suffix")
    cos, sin = (t.to(DEV) for t in rope_cos_sin(slots, D))
    qkv = torch.randn(h, (NQ + 2) * D, device=DEV).to(torch.bfloat16)
    pos = p + torch.arange(h, device=DEV)
    off = torch.tensor([p], dtype=torch.int32, device=DEV)
    q, k = rope_stash(qkv, pos, cos, sin, "t-suffix", 0, NQ, D, slot_offset=off)
    torch.testing.assert_close(q, rope_reference(qkv[:, : NQ * D], pos, D), atol=1e-5, rtol=2**-7)
    torch.testing.assert_close(stash[0, p : p + h, :D], k, atol=0, rtol=0)
    assert torch.isnan(stash[0, :p].float()).all() and torch.isnan(stash[0, p + h :].float()).all()


def test_rope_matches_jax_formula_float64():
    """fp32 tables vs a float64 evaluation of the same formula."""
    cos, sin = rope_cos_sin(1040, D)
    fe = (2.0 / D) * torch.arange(D // 2, dtype=torch.float64)
    rad = torch.arange(1040, dtype=torch.float64)[:, None] / (10_000.0**fe)[None, :]
    assert (cos.double() - torch.cos(rad)).abs().max() < 2e-4  # fp32 radians at pos ~1000
    assert (sin.double() - torch.sin(rad)).abs().max() < 2e-4


@pytest.mark.parametrize("prefix_len", [1, 200, 571, 1025])
@pytest.mark.parametrize("impl", [ExpertAttention, TritonExpertAttention])
def test_expert_attention_matches_reference(prefix_len, impl):
    torch.manual_seed(prefix_len)
    slots, h = 1040, 15
    attn = impl(num_slots=slots, horizon=h, num_heads=NQ, head_dim=D, device=DEV)
    kv = torch.randn(slots, 2 * D, device=DEV).to(torch.bfloat16)
    kv[prefix_len + h :] = float("nan")  # must never be read
    q = torch.randn(h, NQ * D, device=DEV).to(torch.bfloat16)
    attn.set_prefix_len(torch.tensor([prefix_len], dtype=torch.int32, device=DEV))
    out = attn(q, kv)
    ref = expert_attention_reference(q, kv, prefix_len + h, NQ, D)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("impl", [ExpertAttention, TritonExpertAttention])
def test_expert_attention_graph_replay_any_length(impl):
    """One captured graph serves different prefix lengths (P only via device tensors)."""
    slots, h = 1040, 15
    attn = impl(num_slots=slots, horizon=h, num_heads=NQ, head_dim=D, device=DEV)
    kv = torch.randn(slots, 2 * D, device=DEV).to(torch.bfloat16)
    q = torch.randn(h, NQ * D, device=DEV).to(torch.bfloat16)
    p_dev = torch.tensor([300], dtype=torch.int32, device=DEV)
    out = torch.empty(h, NQ * D, dtype=torch.bfloat16, device=DEV)

    def run():
        attn.set_prefix_len(p_dev)
        out.copy_(attn(q, kv))

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for p in (300, 17, 900):
        p_dev.fill_(p)
        g.replay()
        torch.cuda.synchronize()
        ref = expert_attention_reference(q, kv, p + h, NQ, D)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert STASH_BLOCK == 16


@pytest.mark.parametrize("has_res,in_fp32", [(True, False), (False, True), (False, False)])
def test_fused_gated_res_adarms(has_res, in_fp32):
    from pi05_vllm.ops.fused_adarms import gated_res_adarms, gated_res_adarms_reference

    torch.manual_seed(7)
    m, n, eps = 15, 1024, 1e-6
    h = (torch.randn(m, n, device=DEV) * 3).to(torch.float32 if in_fp32 else torch.bfloat16)
    y = torch.randn(m, n, device=DEV).to(torch.bfloat16) if has_res else None
    gate, scale, shift = (torch.randn(n, device=DEV).to(torch.bfloat16) for _ in range(3))
    h_out, x = gated_res_adarms(h, y, gate if has_res else None, scale, shift, eps)
    h_ref, x_ref = gated_res_adarms_reference(h, y, gate if has_res else None, scale, shift, eps)
    torch.testing.assert_close(h_out, h_ref, atol=0, rtol=2**-8)  # a rare FMA-induced rounding flip at most
    assert (h_out != h_ref).float().mean() < 1e-3
    torch.testing.assert_close(x, x_ref, atol=1e-2, rtol=2**-7)
    assert (x != x_ref).float().mean() < 2e-3
    _, x2 = gated_res_adarms(h, y, gate if has_res else None, scale, shift, eps, store_h=False)
    assert torch.equal(x, x2)


@pytest.mark.parametrize("m", [1, 15, 16])
@pytest.mark.parametrize("nk", [(2560, 1024), (1024, 2048), (8192, 1024), (1024, 4096)])
def test_skinny_gemm_matches_cublas(m, nk):
    from pi05_vllm.ops.skinny_gemm import SkinnyConfig, linear_m16, skinny_gemm

    n, k = nk
    torch.manual_seed(m + n)
    x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
    w = (torch.randn(n, k, device=DEV) * 0.02).to(torch.bfloat16)
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(linear_m16(x, w), ref, atol=2e-3, rtol=2**-7)
    # split-K with the in-kernel last-arrival reduction: correct, deterministic, and graph-replay safe
    cfg = SkinnyConfig(32, 64, 4, 4, 3)
    out1 = skinny_gemm(x, w, cfg)
    torch.testing.assert_close(out1, ref, atol=2e-3, rtol=2**-7)
    g = torch.cuda.CUDAGraph()
    static = torch.empty_like(out1)
    with torch.cuda.graph(g):
        skinny_gemm(x, w, cfg, out=static)
    for _ in range(3):
        static.zero_()
        g.replay()
        assert torch.equal(static, out1)


@pytest.mark.parametrize("m", [1, 15])
def test_fused_gelu_and_mul_matches_vllm(m):
    """gate_up GEMM + GeluAndMul in one kernel == skinny GEMM followed by vLLM's gelu_tanh_and_mul kernel."""
    import vllm._custom_ops  # noqa: F401
    from pi05_vllm.ops.skinny_gemm import gelu_and_mul_m16, linear_m16

    torch.manual_seed(m)
    x = torch.randn(m, 1024, device=DEV).to(torch.bfloat16)
    w = (torch.randn(8192, 1024, device=DEV) * 0.05).to(torch.bfloat16)
    gu = linear_m16(x, w)
    ref = torch.empty(m, 4096, dtype=torch.bfloat16, device=DEV)
    torch.ops._C.gelu_tanh_and_mul(ref, gu)
    out = gelu_and_mul_m16(x, w)
    # the GEMM tiling differs (32- vs 16-column tiles) but the K-loop order is the same: expect equality,
    # allow one bf16 ulp in case tanh rounding differs between libdevice and the CUDA kernel
    torch.testing.assert_close(out, ref, atol=0, rtol=2**-7)
    assert (out == ref).float().mean() > 0.999


def test_pdl_kernels_bitexact_in_graph():
    """Programmatic dependent launch (+ L2 prefetch) changes timing only: a PDL chain of the step's kernels,
    captured in a CUDA graph and replayed, gives bit-identical results to the plain launches."""
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("PDL needs SM90+")
    from pi05_vllm.ops.fused_adarms import gated_res_adarms
    from pi05_vllm.ops.skinny_gemm import gelu_and_mul_m16, linear_m16

    torch.manual_seed(0)
    slots, horizon, p = 1040, 15, 571
    stash = _stash(2, slots, "pdl_test")
    stash[:, :p] = torch.randn(2, p, 2 * D, device=DEV).to(torch.bfloat16)
    cos, sin = (t.to(DEV) for t in rope_cos_sin(slots, D))
    weights = [(torch.randn(n, k, device=DEV) * 0.03).to(torch.bfloat16)
               for n, k in [(2560, 1024), (1024, 2048), (8192, 1024), (1024, 4096)]]
    vec = (torch.randn(3, 1024, device=DEV) * 0.1).to(torch.bfloat16)
    x0 = torch.randn(horizon, 1024, device=DEV).to(torch.bfloat16)
    pos = (torch.arange(horizon, device=DEV) + p).long()
    off = torch.tensor([p], dtype=torch.int32, device=DEV)
    attn = {}
    for pdl in (False, True):
        attn[pdl] = TritonExpertAttention(num_slots=slots, horizon=horizon, num_heads=NQ, head_dim=D, device=DEV, pdl=pdl)
        attn[pdl].set_prefix_len(off)

    def chain(pdl):
        kw = dict(pdl=pdl, prefetch=pdl)
        h, x = gated_res_adarms(x0, None, None, vec[0], vec[1], 1e-6, pdl=pdl)
        for layer in range(2):
            qkv = linear_m16(x, weights[0], **kw)
            q, _ = rope_stash(qkv, pos, cos, sin, "pdl_test", layer, NQ, D, slot_offset=off, pdl=pdl)
            o = linear_m16(attn[pdl](q, stash[layer]), weights[1], **kw)
            h, x = gated_res_adarms(h, o, vec[2], vec[0], vec[1], 1e-6, pdl=pdl)
            y = linear_m16(gelu_and_mul_m16(x, weights[2], **kw), weights[3], **kw)
            h, x = gated_res_adarms(h, y, vec[2], vec[0], vec[1], 1e-6, pdl=pdl)
        return x

    ref = chain(False).clone()
    for pdl in (False, True):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            chain(pdl)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = chain(pdl)
        for _ in range(5):
            out.zero_()
            g.replay()
            assert torch.equal(out, ref), pdl


# ------------------------------------------------------------------------------- several timesteps in one launch
@pytest.mark.parametrize("nodes", [1, 5, 8, 10])
@pytest.mark.parametrize("prefix_len", [1, 200, 571])
def test_nodes_attention_matches_reference(nodes, prefix_len):
    """Each timestep's rows attend to the prefix and to their own suffix only."""
    from pi05_vllm.ops.expert_attn import NodesAttention

    torch.manual_seed(nodes * 1000 + prefix_len)
    slots, h = 1040, 15
    seqused = torch.tensor([prefix_len + h], dtype=torch.int32, device=DEV)
    attn = NodesAttention(max_nodes=10, horizon=h, num_heads=NQ, head_dim=D, seqused_k=seqused)
    kv = torch.randn(slots, 2 * D, device=DEV).to(torch.bfloat16)
    kv[prefix_len:] = float("nan")  # must never be read
    skv = torch.randn(160, 2 * D, device=DEV).to(torch.bfloat16)
    skv[nodes * h :] = float("nan")
    q = torch.randn(nodes * h, NQ * D, device=DEV).to(torch.bfloat16)
    for _ in range(2):  # the arrival counters are back at zero for the second call
        out = attn(q, kv, skv)
        assert torch.isfinite(out).all() and not attn.locks.any()
        for r in range(nodes):
            own = torch.cat([kv[:prefix_len], skv[r * h : (r + 1) * h]])
            ref = expert_attention_reference(q[r * h : (r + 1) * h], own, prefix_len + h, NQ, D)
            torch.testing.assert_close(out[r * h : (r + 1) * h].float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m", [30, 120, 128, 135, 150])
@pytest.mark.parametrize("nk", [(2560, 1024), (1024, 2048), (4096, 1024), (1024, 4096)])
def test_linear_rows_matches_reference(m, nk):
    """The Triton tiles against products accumulated in float64 and rounded once to bf16, which is what the kernel does
    in fp32. Not against cuBLAS: PyTorch lets its bf16 GEMMs reduce split-K partial sums in bf16
    (allow_bf16_reduced_precision_reduction), and through GeGLU that put 20 of 500k cuBLAS values 0.05 off at 120 and
    128 rows (job 1347); cuBLAS's own count against float64 is in the failure message. Shapes that TUNED_ROWS leaves to
    cuBLAS are compared with cuBLAS."""
    from pi05_vllm.ops.prefix_kernels import gelu_mul_reference
    from pi05_vllm.ops.skinny_gemm import TUNED_ROWS, linear_rows

    n, k = nk
    torch.manual_seed(m + n)
    geglu = nk == (4096, 1024)
    w = (torch.randn(n * (2 if geglu else 1), k, device=DEV) * 0.05).to(torch.bfloat16)
    x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
    finish = gelu_mul_reference if geglu else (lambda y: y)
    exact = finish((x.double() @ w.double().T).to(torch.bfloat16)).float()
    cublas = finish(torch.nn.functional.linear(x, w)).float()
    on_triton = TUNED_ROWS[128 if m <= 128 else 256].get((n, k, geglu)) is not None
    ref = exact if on_triton else cublas
    off = lambda y: int((~torch.isclose(y.float(), ref, atol=2e-2, rtol=2e-2)).sum())  # noqa: E731
    blas = int((~torch.isclose(cublas, exact, atol=2e-2, rtol=2e-2)).sum())
    for pdl in PDL_OPTS:
        out = linear_rows(x, w, gelu_mul=geglu, pdl=pdl, prefetch=pdl)
        assert out.shape == (m, n)
        bad = off(out)
        assert bad == 0, (f"pdl={pdl}: {bad} of {out.numel()} values off the {'float64' if on_triton else 'cuBLAS'} "
                          f"reference, max abs "
                          f"{float((out.float() - ref).abs().max()):.4f} (cuBLAS: {blas} off)")


def test_adarms_rows_per_cond():
    """Groups of 15 rows with their own (scale, shift, gate) equal one call per group."""
    from pi05_vllm.ops.fused_adarms import gated_res_adarms

    torch.manual_seed(3)
    r, t, n = 8, 15, 1024
    table = torch.randn(r, 5, 3, n, device=DEV).to(torch.bfloat16)
    h, y = (torch.randn(r * t, n, device=DEV).to(torch.bfloat16) for _ in range(2))
    g, s, b = table[:, 1, 2], table[:, 2, 0], table[:, 2, 1]
    h_all, x_all = gated_res_adarms(h, y, g, s, b, 1e-6, rows_per_cond=t)
    for i in range(r):
        rows = slice(i * t, (i + 1) * t)
        h1, x1 = gated_res_adarms(h[rows], y[rows], g[i], s[i], b[i], 1e-6)
        assert torch.equal(h_all[rows], h1) and torch.equal(x_all[rows], x1)


def _packed_weight(w: torch.Tensor, wfmt: int):
    """(packed SkinnyWeight or the bf16 tensor, the decoded bf16 weight the kernel must reproduce)."""
    from pi05_vllm.ops.quant_linear import SkinnyWeight

    if wfmt == 0:
        return w, w
    wf = w.float()
    if wfmt == 1:
        sc = wf.abs().amax(1).clamp_min(1e-8) / 448.0
        codes = (wf / sc[:, None]).to(torch.float8_e4m3fn)
        dec = (codes.float() * sc[:, None]).to(torch.bfloat16)
        return SkinnyWeight.from_codes(codes.view(torch.uint8), sc, "fp8_channel", DEV), dec
    g = wf.view(w.shape[0], -1, 128)
    sc = g.abs().amax(2).clamp_min(1e-8) / 7.0
    codes = torch.round(g / sc[..., None]).clamp(-8, 7).to(torch.int8).view(w.shape)
    dec = (codes.float() * sc.repeat_interleave(128, dim=1)).to(torch.bfloat16)
    return SkinnyWeight.from_codes(codes, sc, "int4_g128", DEV), dec


@pytest.mark.parametrize("wfmt", [0, 1, 2])
@pytest.mark.parametrize("shape", [(2560, 1024, False), (1024, 2048, False), (4096, 1024, True), (1024, 4096, False)])
def test_skinny_splitk_matches_reference(wfmt, shape):
    """Split-K skinny GEMM (weights preloaded before the PDL wait) against a float64 reference on the decoded weights,
    for its default config and two sweep candidates; deterministic and graph-replay safe, PDL bit-identical."""
    from pi05_vllm.ops.skinny_gemm import _gelu_tanh_ref, skinny_splitk, splitk_config, splitk_configs

    n, k, gelu = shape
    torch.manual_seed(n + k + wfmt)
    rows = 2 * n if gelu else n
    w = (torch.randn(rows, k, device=DEV) * 0.03).to(torch.bfloat16)
    packed, dec = _packed_weight(w, wfmt)
    cands = splitk_configs(n, k, wfmt, gelu)
    cfgs = [splitk_config(n, k, wfmt, gelu), cands[0], cands[-1]]
    for m in (1, 15):
        x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
        acc = x.double() @ dec.double().T
        if gelu:
            g, u = acc[:, :n].to(torch.bfloat16).double(), acc[:, n:].to(torch.bfloat16).double()
            ref = (_gelu_tanh_ref(g).to(torch.bfloat16).double() * u).to(torch.bfloat16)
        else:
            ref = acc.to(torch.bfloat16)
        for cfg in cfgs:
            out = skinny_splitk(x, packed, cfg, gelu_mul=gelu)
            torch.testing.assert_close(out, ref, atol=2e-3, rtol=2**-7, msg=lambda s, cfg=cfg, m=m: f"{cfg} m={m}: {s}")
            assert torch.equal(skinny_splitk(x, packed, cfg, gelu_mul=gelu), out), f"{cfg}: not deterministic"
            static = torch.empty_like(out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                skinny_splitk(x, packed, cfg, gelu_mul=gelu, pdl=HAS_PDL, out=static)
            for _ in range(3):
                static.zero_()
                graph.replay()
                assert torch.equal(static, out), f"{cfg} m={m}: graph replay differs"


@pytest.mark.parametrize("wfmt", [0, 1, 2])
@pytest.mark.parametrize("shape", [(2560, 1024, False), (1024, 2048, False), (4096, 1024, True), (1024, 4096, False)])
def test_skinny_splitk_rows_bitexact(wfmt, shape):
    """The split-K kernel in row tiles (a parallel-in-time pass, 135-150 rows) gives every 15-row block the bits of
    the 16-row kernel run on that block alone with the same tiles, split and weights; close to float64 on the decoded
    weights (GeGLU: within one bf16 step of the gate or up rounding, as 10x the 16-row test's elements make such flips
    likely); deterministic and graph-replay safe with PDL. The default, the coarse sweep's first and last and the fine
    sweep's last candidates."""
    from pi05_vllm.ops.skinny_gemm import _gelu_tanh_ref, rows_splitk_config, rows_splitk_configs, skinny_splitk

    n, k, gelu = shape
    torch.manual_seed(n + k + wfmt + 1)
    rows = 2 * n if gelu else n
    w = (torch.randn(rows, k, device=DEV) * 0.03).to(torch.bfloat16)
    packed, dec = _packed_weight(w, wfmt)
    for m in (150, 135):
        d = rows_splitk_config(n, k, wfmt, gelu, m)
        coarse = rows_splitk_configs(n, k, wfmt, gelu, m)
        cands = [d, coarse[0], coarse[-1], rows_splitk_configs(n, k, wfmt, gelu, m, around=d)[-1]]
        x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
        acc = x.double() @ dec.double().T
        if gelu:
            g, u = acc[:, :n].to(torch.bfloat16).double(), acc[:, n:].to(torch.bfloat16).double()
            ref = (_gelu_tanh_ref(g).to(torch.bfloat16).double() * u).to(torch.bfloat16)
        else:
            ref = acc.to(torch.bfloat16)
        for bm, cfg in cands:
            tag = f"m={m} block_m={bm} {tuple(cfg)}"
            out = skinny_splitk(x, packed, cfg, gelu_mul=gelu, block_m=bm)
            blocks = torch.cat([skinny_splitk(x[i : i + 15], packed, cfg, gelu_mul=gelu) for i in range(0, m, 15)])
            assert torch.equal(out, blocks), f"{tag}: row tiles differ from 16-row blocks"
            torch.testing.assert_close(out, ref, atol=4e-3 if gelu else 2e-3, rtol=2**-6 if gelu else 2**-7,
                                       msg=lambda s, tag=tag: f"{tag}: {s}")
            static = torch.empty_like(out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                skinny_splitk(x, packed, cfg, gelu_mul=gelu, pdl=HAS_PDL, out=static, block_m=bm)
            for _ in range(3):
                static.zero_()
                graph.replay()
                assert torch.equal(static, out), f"{tag}: graph replay differs"


def _bf16_ulps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in bf16 steps between same-shape bf16 tensors (int, elementwise; sign changes count as large)."""
    ia, ib = a.contiguous().view(torch.int16).int(), b.contiguous().view(torch.int16).int()
    return torch.where((ia < 0) == (ib < 0), (ia - ib).abs(), torch.full_like(ia, 1 << 16))


@pytest.mark.parametrize("wfmt", [0, 1])
def test_skinny_splitk_rope_rows(wfmt):
    """The RoPE epilogue in row tiles, as a parallel-in-time pass uses it (10 timesteps x 15 rows, positions repeated,
    the nodes' stash from row 0), against the row-tiled GEMM unpermuted followed by rope_stash: v (no arithmetic after
    the GEMM) bit-identical, rotated q and k within one bf16 step in at most 0.1% of elements (the compiler may contract
    the fp32 rotation into FMAs differently per tile shape); the 16-row epilogue on each block gives the same bits as
    the row tiles. Rows past the pass stay NaN; PDL graph replays repeat it."""
    from pi05_vllm.ops.skinny_gemm import (SkinnyConfig, qkv_rope_permutation, rows_splitk_config, rows_splitk_configs,
                                           skinny_splitk)

    torch.manual_seed(11 + wfmt)
    m, k, slots, p = 150, 1024, 160, 571
    n = (NQ + 2) * D
    w, _ = _packed_weight((torch.randn(n, k, device=DEV) / k**0.5).to(torch.bfloat16), wfmt)
    perm = qkv_rope_permutation(NQ, D).to(DEV)
    w_perm = w.index_select(0, perm) if wfmt == 0 else w.permuted(perm)
    cos, sin = (t.to(DEV) for t in rope_cos_sin(p + 64, D))
    pos = (p + torch.arange(15, device=DEV)).repeat(10)
    x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
    cands = [rows_splitk_config(n, k, wfmt, False, m), (32, SkinnyConfig(64, 128, 2, 4, 3))]
    cands += [c for c in rows_splitk_configs(n, k, wfmt, False, m) if 256 % c[1].block_n == 0][-1:]
    report = []
    for bm, cfg in cands:
        ref_stash = _stash(1, slots, "t-rope-rows-ref")
        q_ref, _ = rope_stash(skinny_splitk(x, w, cfg, block_m=bm), pos, cos, sin, "t-rope-rows-ref", 0, NQ, D)
        torch.cuda.synchronize()
        for pdl in PDL_OPTS:
            st = torch.full((slots, 2 * D), float("nan"), dtype=torch.bfloat16, device=DEV)
            rope = dict(positions=pos, cos=cos, sin=sin, slot_offset=None, kv=st, num_q_heads=NQ, head_dim=D)
            q = skinny_splitk(x, w_perm, cfg, pdl=pdl, rope=rope, block_m=bm)
            torch.cuda.synchronize()
            dq, dk = _bf16_ulps(q, q_ref), _bf16_ulps(st[:m, :D], ref_stash[0, :m, :D])
            report.append(f"block_m={bm} {tuple(cfg)} pdl={pdl}: q {int((dq > 0).sum())}/{dq.numel()} differ "
                          f"(max {int(dq.max())} steps), k {int((dk > 0).sum())}/{dk.numel()} (max {int(dk.max())})")
            assert torch.equal(st[:m, D:], ref_stash[0, :m, D:]), f"{report[-1]}: v differs"
            assert int(dq.max()) <= 1 and int(dk.max()) <= 1, report[-1]
            assert (dq > 0).float().mean() <= 1e-3 and (dk > 0).float().mean() <= 1e-3, report[-1]
            assert torch.isnan(st[m:].float()).all()
            st16 = torch.full_like(st, float("nan"))
            rope16 = dict(rope, kv=st16)
            q16 = torch.cat([skinny_splitk(x[i : i + 15], w_perm, cfg, rope=dict(
                rope16, positions=pos[i : i + 15], slot_offset=torch.tensor([i], dtype=torch.int32, device=DEV)))
                for i in range(0, m, 15)])
            torch.cuda.synchronize()
            report[-1] += f"; 16-row blocks equal: q {torch.equal(q16, q)}, stash {torch.equal(st16[:m], st[:m])}"
            if pdl == HAS_PDL:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    q_g = skinny_splitk(x, w_perm, cfg, pdl=HAS_PDL, rope=rope, block_m=bm)
                for _ in range(2):
                    st[:m] = 0
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(q_g, q) and torch.equal(st[:m, D:], ref_stash[0, :m, D:]), (bm, cfg)
    print("\n".join(report))


@pytest.mark.parametrize("prefix_len", [1, 20, 200, 571, 1025])
def test_expert_attention_preload_bitexact(prefix_len):
    """PRELOAD (first key block read before griddepcontrol.wait) and the unrolled combine give the same bits as the
    production kernel, for every sweep candidate shape class; PDL launches inside a graph give the same bits too."""
    from pi05_vllm.ops.expert_attn import AttnConfig

    torch.manual_seed(prefix_len)
    slots, h = 1040, 15
    kv = torch.randn(slots, 2 * D, device=DEV).to(torch.bfloat16)
    kv[prefix_len + h :] = float("nan")  # must never be read
    q = torch.randn(h, NQ * D, device=DEV).to(torch.bfloat16)
    p_dev = torch.tensor([prefix_len], dtype=torch.int32, device=DEV)
    ref = expert_attention_reference(q, kv, prefix_len + h, NQ, D)
    for cfg in (AttnConfig(16, 32, 4, 4, 3), AttnConfig(16, 32, 20, 4, 1), AttnConfig(32, 64, 12, 8, 2),
                AttnConfig(16, 64, 8, 8, 1)):
        base = TritonExpertAttention(num_slots=slots, horizon=h, num_heads=NQ, head_dim=D, device=DEV, config=cfg)
        base.set_prefix_len(p_dev)
        expect = base(q, kv).clone()
        torch.testing.assert_close(expect.float(), ref.float(), atol=2e-2, rtol=2e-2)
        for pdl in PDL_OPTS:
            pre = TritonExpertAttention(num_slots=slots, horizon=h, num_heads=NQ, head_dim=D, device=DEV, config=cfg,
                                        pdl=pdl, preload=True)
            pre.set_prefix_len(p_dev)
            assert torch.equal(pre(q, kv), expect), f"{cfg} pdl={pdl}: eager preload differs"
            out = torch.empty_like(expect)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out.copy_(pre(q, kv))
            for _ in range(2):
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out, expect), f"{cfg} pdl={pdl}: graph replay differs"


@pytest.mark.parametrize("prefix_len", [57, 570])
def test_expert_attention_variants_bitexact(prefix_len):
    """BALANCED changes which split reads which key blocks (close to the reference, not bit-equal to the default split);
    for either split, PRELOAD of 1-3 blocks and the cooperative combine give the plain kernel's bits, eager and in PDL
    graphs of three calls replayed three times (the cooperative barrier's phase alternates across calls and replays)."""
    from pi05_vllm.ops.expert_attn import AttnConfig

    torch.manual_seed(prefix_len + 1)
    slots, h = 1040, 15
    kv = torch.randn(slots, 2 * D, device=DEV).to(torch.bfloat16)
    kv[prefix_len + h :] = float("nan")  # must never be read
    q = torch.randn(h, NQ * D, device=DEV).to(torch.bfloat16)
    p_dev = torch.tensor([prefix_len], dtype=torch.int32, device=DEV)
    ref = expert_attention_reference(q, kv, prefix_len + h, NQ, D)
    variants = ((False, True, 2, False), (True, True, 2, False), (True, True, 3, False), (True, False, 1, True),
                (True, True, 2, True), (False, False, 1, True))  # pdl, preload, pre_blocks, coop
    if not HAS_PDL:
        variants = tuple(v for v in variants if not v[0])
    for cfg in (AttnConfig(16, 64, 8, 8, 2), AttnConfig(16, 32, 4, 4, 3), AttnConfig(32, 64, 16, 8, 1),
                AttnConfig(16, 32, 20, 4, 1)):
        for balanced in (False, True):
            def make(cfg=cfg, balanced=balanced, **kw):
                a = TritonExpertAttention(num_slots=slots, horizon=h, num_heads=NQ, head_dim=D, device=DEV,
                                          config=cfg, balanced=balanced, **kw)
                a.set_prefix_len(p_dev)
                return a

            expect = make()(q, kv).clone()
            torch.testing.assert_close(expect.float(), ref.float(), atol=2e-2, rtol=2e-2)
            for pdl, pre, nb, coop in variants:
                v = make(pdl=pdl, preload=pre, pre_blocks=nb, coop=coop)
                if coop and not v.coop_ok():
                    continue
                tag = f"{tuple(cfg)} balanced={balanced} pdl={pdl} preload={pre}x{nb} coop={coop}"
                for _ in range(3):
                    assert torch.equal(v(q, kv), expect), f"{tag}: eager differs"
                outs = [torch.empty_like(expect) for _ in range(3)]
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for o in outs:
                        o.copy_(v(q, kv))
                for _ in range(3):
                    for o in outs:
                        o.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    for o in outs:
                        assert torch.equal(o, expect), f"{tag}: graph replay differs"
                if coop:  # the barrier is idle between calls: count 0
                    assert int(v.coop_locks[0::2].abs().sum()) == 0, f"{tag}: barrier count not reset"


@pytest.mark.parametrize("prefix_len", [540, 560, 576])
def test_prefix_attention_triton_configs(prefix_len):
    """PI05_FAST_ATTN=triton with sweep candidates (split, balanced, large tiles): valid rows no further from the
    reference than FA2's (x1.1 + 1e-4), and CUDA-graph replays with PDL equal the eager output."""
    from pi05_vllm.ops.dense_attn import PrefixAttention, prefix_attention_reference
    from pi05_vllm.ops.expert_attn import AttnConfig

    torch.manual_seed(prefix_len)
    t, heads, d = 576, 8, 256
    q = (torch.randn(t, heads * d, device=DEV) * 2).to(torch.bfloat16)
    kv = (torch.randn(t, 2 * d, device=DEV) * 2).to(torch.bfloat16)
    seqlen = torch.tensor([prefix_len], dtype=torch.int32, device=DEV)
    ref = prefix_attention_reference(q, kv, prefix_len, heads, d).float()[:prefix_len]
    fa = PrefixAttention(max_tokens=t, num_heads=heads, head_dim=d, device=DEV, backend="fa2")
    fa.set_prefix_len(seqlen)
    e_fa = float((fa(q, kv, seqlen).float()[:prefix_len] - ref).norm() / ref.norm())
    for cfg, bal in ((AttnConfig(32, 32, 1, 4, 2), False), (AttnConfig(64, 32, 2, 4, 2), True),
                     (AttnConfig(64, 64, 3, 8, 1), True), (AttnConfig(128, 32, 4, 8, 1), False),
                     (AttnConfig(32, 64, 4, 4, 1), True)):
        att = PrefixAttention(max_tokens=t, num_heads=heads, head_dim=d, device=DEV, backend="triton", config=cfg,
                              pdl=HAS_PDL, balanced=bal)
        eager = att(q, kv, seqlen)
        e = float((eager.float()[:prefix_len] - ref).norm() / ref.norm())
        assert e <= 1.1 * e_fa + 1e-4, (cfg, bal, e, e_fa)
        out = torch.empty_like(eager)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            out.copy_(att(q, kv, seqlen))
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3):
                out.copy_(att(q, kv, seqlen))
        for _ in range(2):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:prefix_len], eager[:prefix_len]), (cfg, bal)


def test_vit_attention_matches_fa2():
    """PI05_VIT_ATTN: SigLIP attention (2 images x 256 patches, 16 heads of 72) against float64 and against the
    FlashAttention-2 call it replaces: no further from float64 than FA2 (both round P and the output to bf16), close to
    FA2, every config; CUDA-graph replays reproduce the eager output bit for bit."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    from pi05_vllm.ops import vit_kernels as vk

    torch.manual_seed(11)
    n_img, seq, heads, hd = 2, 256, 16, 72
    d, rows = heads * hd, n_img * seq
    qkv = (torch.randn(rows, 3 * d, device=DEV) * 1.5).to(torch.bfloat16)
    scale = hd**-0.5
    q, k, v = (qkv[:, i * d:(i + 1) * d].double().view(n_img, seq, heads, hd).transpose(1, 2) for i in range(3))
    ref = (torch.softmax(q @ k.transpose(-1, -2) * scale, -1) @ v).transpose(1, 2).reshape(rows, d)
    cu = torch.arange(0, (n_img + 1) * seq, seq, dtype=torch.int32, device=DEV)
    fa = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=DEV)
    qv, kv, vv = (qkv[:, i * d:(i + 1) * d].view(rows, heads, hd) for i in range(3))
    flash_attn_varlen_func(qv, kv, vv, max_seqlen_q=seq, cu_seqlens_q=cu, max_seqlen_k=seq, cu_seqlens_k=cu,
                           softmax_scale=scale, causal=False, out=fa, fa_version=2)
    fa = fa.view(rows, d)
    e_fa = float((fa.double() - ref).norm() / ref.norm())
    for cfg in vk.VIT_ATTN_CONFIGS:
        out = vk.vit_attention(qkv, n_img, seq, heads, hd, scale, cfg=cfg)
        e = float((out.double() - ref).norm() / ref.norm())
        d_fa = float((out.double() - fa.double()).norm() / fa.double().norm())
        print(f"{tuple(cfg)}: rel L2 to float64 {e:.3e} (FA2 {e_fa:.3e}), to FA2 {d_fa:.3e}, "
              f"max |diff| to FA2 {(out.float() - fa.float()).abs().max().item():.3e}")
        assert e <= 1.1 * e_fa + 1e-4, (cfg, e, e_fa)
        assert d_fa < 1e-2, (cfg, d_fa)
        g_out = torch.empty_like(out)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            vk.vit_attention(qkv, n_img, seq, heads, hd, scale, out=g_out, cfg=cfg)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            vk.vit_attention(qkv, n_img, seq, heads, hd, scale, out=g_out, cfg=cfg)
        for _ in range(3):
            g_out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(g_out, out), cfg


def test_vit_group_quant_mlp():
    """kernels=group on the SigLIP MLP: fc1's epilogue stores E4M3 codes with one scale per (token, 128 columns),
    bit-identical to quantising its bf16 output group by group as _fp8_token_store does per token; fc2 with those
    scales matches float64 on the dequantised operands; the MLP output is at least as close to unquantised fc2 inputs
    as with per-token quantisation (token_quant)."""
    from pi05_vllm.ops import vit_kernels as vk

    torch.manual_seed(5)
    m, d, f, g = 512, 1152, 4304, vk.GROUP

    def q_rows(w):
        sc = w.float().abs().amax(1).clamp_min(1e-8) / 448.0
        return (w.float() / sc[:, None]).to(torch.float8_e4m3fn), sc

    w1 = (torch.randn(f, d, device=DEV) * 0.03).to(torch.bfloat16)
    w2 = (torch.randn(d, f, device=DEV) * 0.015).to(torch.bfloat16)
    b1 = (torch.randn(f, device=DEV) * 0.1).to(torch.bfloat16)
    b2 = (torch.randn(d, device=DEV) * 0.1).to(torch.bfloat16)
    (w1q, w1s), (w2q, w2s) = q_rows(w1), q_rows(w2)
    x = torch.randn(m, d, device=DEV).to(torch.bfloat16)
    h = torch.randn(m, d, device=DEV).to(torch.bfloat16)
    xq, xs = vk.token_quant(x)  # what LN2 hands fc1
    cfg1 = vk.vit_config(f, d, True, quant_out=g)
    mid = vk.vit_gemm(xq, w1q, a_scale=xs, w_scale=w1s, bias=b1, gelu=True, cfg=cfg1)
    codes, gs = vk.vit_gemm(xq, w1q, a_scale=xs, w_scale=w1s, bias=b1, gelu=True, quant_out=g)
    mg = torch.nn.functional.pad(mid.float(), (0, (-f) % g)).view(m, -1, g)
    amax = mg.abs().amax(2)
    # a tensor divisor: PyTorch computes x / <python float> as x * (1 / 448), which can differ from the correctly
    # rounded quotient (div_rn, as _fp8_token_store) in the last bit
    s_ref = torch.clamp(amax / torch.full_like(amax, 448.0), min=4.359654017857143e-06)
    q_ref = torch.clamp(mg / s_ref[..., None], -448.0, 448.0).view(m, -1)[:, :f].to(torch.float8_e4m3fn)
    assert gs.shape == s_ref.shape, (gs.shape, s_ref.shape)
    n_diff = int((gs != s_ref).sum())
    print(f"group scales differing from the reference: {n_diff} of {gs.numel()}")
    assert n_diff == 0, "group scales differ"
    assert torch.equal(codes.view(torch.uint8), q_ref.view(torch.uint8)), "group codes differ"
    out_g = h.clone()
    vk.vit_gemm(codes, w2q, a_scale=gs, w_scale=w2s, bias=b2, residual=out_g, out=out_g, a_group=g)
    w2d = w2q.double() * w2s.double()[:, None]
    deq = codes.double() * gs.double().repeat_interleave(g, 1)[:, :f]
    ref = ((deq @ w2d.T + b2.double()).to(torch.bfloat16).double() + h.double()).to(torch.bfloat16)
    torch.testing.assert_close(out_g, ref, atol=2e-2, rtol=2**-7)
    mq, ms = vk.token_quant(mid)
    out_t = h.clone()
    vk.vit_gemm(mq, w2q, a_scale=ms, w_scale=w2s, bias=b2, residual=out_t, out=out_t)
    exact = ((mid.double() @ w2d.T + b2.double()).to(torch.bfloat16).double() + h.double())
    err_g = float((out_g.double() - exact).norm() / exact.norm())
    err_t = float((out_t.double() - exact).norm() / exact.norm())
    print(f"rel L2 to unquantised fc2 inputs: group {err_g:.5f}, per-token {err_t:.5f}")
    assert err_g <= err_t * 1.02, (err_g, err_t)


def _fp8_rows(x: torch.Tensor):
    """Per-row E4M3 quantisation as vLLM's scaled_fp8_quant: (codes, fp32 scales [rows])."""
    s = torch.clamp(x.float().abs().amax(1) / 448.0, min=1.0 / (448.0 * 512.0))
    q = torch.clamp(x.float() / s[:, None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, s


@pytest.mark.parametrize("shape", [(3456, 1152), (1152, 1152), (4304, 1152), (1152, 4304), (2048, 1152)])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("m", [512, 320])
def test_vit_gemm_matches_reference(shape, fp8, m):
    """ops/vit_kernels GEMM with bias, GELU and in-place residual epilogues against float64 on the same operands, at
    the default tile and at the first and last sweep candidates; m = 320: two letterbox images of 160 patches."""
    from pi05_vllm.ops.vit_kernels import vit_config, vit_configs, vit_gemm

    n, k = shape
    torch.manual_seed(n + k)
    x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
    w = (torch.randn(n, k, device=DEV) * k**-0.5).to(torch.bfloat16)
    bias = (torch.randn(n, device=DEV) * 0.1).to(torch.bfloat16)
    res = torch.randn(m, n, device=DEV).to(torch.bfloat16)
    if fp8:
        xq, xs = _fp8_rows(x)
        wq, ws = _fp8_rows(w)
        acc = (xq.double() * xs.double()[:, None]) @ (wq.double() * ws.double()[:, None]).T
        args = dict(a_scale=xs, w_scale=ws)
        a, b = xq, wq
    else:
        acc = x.double() @ w.double().T
        args = {}
        a, b = x, w
    lin = (acc + bias.double()).to(torch.bfloat16)
    gelu = torch.nn.functional.gelu(lin.float(), approximate="tanh").to(torch.bfloat16)
    with_res = (lin.float() + res.float()).to(torch.bfloat16)
    cands = vit_configs(n, k, fp8)
    for cfg in (vit_config(n, k, fp8), cands[0], cands[-1]):
        out = vit_gemm(a, b, bias=bias, cfg=cfg, **args)
        torch.testing.assert_close(out.float(), lin.float(), atol=2e-2, rtol=2**-7, msg=lambda s, cfg=cfg: f"{cfg}: {s}")
        out = vit_gemm(a, b, bias=bias, gelu=True, cfg=cfg, **args)
        torch.testing.assert_close(out.float(), gelu.float(), atol=2e-2, rtol=2**-7, msg=lambda s, cfg=cfg: f"gelu {cfg}: {s}")
        h = res.clone()
        vit_gemm(a, b, bias=bias, residual=h, out=h, cfg=cfg, **args)
        torch.testing.assert_close(h.float(), with_res.float(), atol=3e-2, rtol=2**-7, msg=lambda s, cfg=cfg: f"res {cfg}: {s}")


def test_vit_layer_norm_and_quant():
    """LayerNorm (two-pass fp32) against PyTorch's kernel: equal up to rare 1-ulp bf16 differences; the fp8 outputs are
    vLLM's per-token quantisation of those bf16 values; token_quant likewise."""
    from vllm import _custom_ops as ops

    from pi05_vllm.ops.vit_kernels import layer_norm, token_quant

    torch.manual_seed(0)
    x = (torch.randn(512, 1152, device=DEV) * 3 + 0.5).to(torch.bfloat16)
    w = (torch.randn(1152, device=DEV) * 0.2 + 1).to(torch.bfloat16)
    b = (torch.randn(1152, device=DEV) * 0.1).to(torch.bfloat16)
    ref = torch.nn.functional.layer_norm(x, (1152,), w, b, 1e-6)
    out = layer_norm(x, w, b, 1e-6)
    diff = (out.float() - ref.float()).abs()
    assert (out == ref).float().mean() > 0.995, (out != ref).float().mean()
    torch.testing.assert_close(out.float(), ref.float(), atol=0, rtol=2**-7)
    q, s = layer_norm(x, w, b, 1e-6, quant=True)
    rq, rs = ops.scaled_fp8_quant(out, use_per_token_if_dynamic=True)
    assert torch.equal(s, rs.view(-1)) and torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    mid = torch.randn(512, 4304, device=DEV).to(torch.bfloat16)
    q, s = token_quant(mid)
    rq, rs = ops.scaled_fp8_quant(mid, use_per_token_if_dynamic=True)
    assert torch.equal(s, rs.view(-1)) and torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert diff.max() < 0.1


@pytest.mark.parametrize("wfmt", [0, 1, 2])
def test_skinny_splitk_rope_bitexact(wfmt):
    """The split-K qkv GEMM with the RoPE epilogue (rows permuted by qkv_rope_permutation) against the same GEMM
    unpermuted followed by rope_stash: bit-identical q and stash rows, for several tiles and splits, with PDL in a
    replayed CUDA graph; untouched stash rows stay NaN."""
    from pi05_vllm.ops.skinny_gemm import SkinnyConfig, qkv_rope_permutation, skinny_splitk, splitk_config

    torch.manual_seed(7 + wfmt)
    m, k, slots, p = 15, 1024, 1040, 571
    n = (NQ + 2) * D
    w, _ = _packed_weight((torch.randn(n, k, device=DEV) / k**0.5).to(torch.bfloat16), wfmt)
    perm = qkv_rope_permutation(NQ, D).to(DEV)
    w_perm = w.index_select(0, perm) if wfmt == 0 else w.permuted(perm)
    cos, sin = (t.to(DEV) for t in rope_cos_sin(slots, D))
    pos = p + torch.arange(m, device=DEV)
    off = torch.tensor([p], dtype=torch.int32, device=DEV)
    x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
    cfgs = [splitk_config(n, k, wfmt, False), SkinnyConfig(32, 128, 8, 8, 1), SkinnyConfig(16, 256, 4, 4, 1),
            SkinnyConfig(64, 64, 16, 4, 1)]
    for cfg in cfgs:
        if wfmt == 2 and not ((cfg.block_k <= 128 and 128 % cfg.block_k == 0) or cfg.block_k % 128 == 0):
            continue
        ref_stash = _stash(1, slots, "t-rope-ref")
        qkv = skinny_splitk(x, w, cfg)
        q_ref, _ = rope_stash(qkv, pos, cos, sin, "t-rope-ref", 0, NQ, D, slot_offset=off)
        for pdl in PDL_OPTS:
            st = torch.full((slots, 2 * D), float("nan"), dtype=torch.bfloat16, device=DEV)
            rope = dict(positions=pos, cos=cos, sin=sin, slot_offset=off, kv=st, num_q_heads=NQ, head_dim=D)
            q = skinny_splitk(x, w_perm, cfg, pdl=pdl, rope=rope)
            torch.cuda.synchronize()
            assert torch.equal(q, q_ref), (cfg, pdl)
            assert torch.equal(st[p : p + m], ref_stash[0, p : p + m]), (cfg, pdl)
            assert torch.isnan(st[:p].float()).all() and torch.isnan(st[p + m :].float()).all()
            if pdl == HAS_PDL:  # captured and replayed twice: same results, locks reset
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    q_g = skinny_splitk(x, w_perm, cfg, pdl=HAS_PDL, rope=rope)
                for _ in range(2):
                    st[p : p + m] = 0
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(q_g, q_ref) and torch.equal(st[p : p + m], ref_stash[0, p : p + m]), cfg


@pytest.mark.parametrize("g", [2, 3])
@pytest.mark.parametrize("shape,kw", [((3456, 1152), {}), ((1152, 1152), {"res": "shared"}), ((1152, 1152), {"res": "own"}),
                                      ((4304, 1152), {"gelu": True}), ((1152, 4304), {"res": "own"})])
@pytest.mark.parametrize("fp8", [False, True])
def test_vit_gemm_par_is_the_layers_one_by_one(g, shape, kw, fp8):
    """ops/vit_kernels.vit_gemm_par (lever vitpar) gives bit for bit what vit_gemm gives for each layer alone."""
    from pi05_vllm.ops.vit_kernels import vit_gemm, vit_gemm_par

    n, k = shape
    m = 512
    torch.manual_seed(n + k + g)
    x = torch.randn(g * m, k, device=DEV).to(torch.bfloat16)
    w = (torch.randn(g, n, k, device=DEV) * k**-0.5).to(torch.bfloat16)
    bias = (torch.randn(g, n, device=DEV) * 0.1).to(torch.bfloat16)
    res = {None: None, "shared": torch.randn(m, n, device=DEV).to(torch.bfloat16),
           "own": torch.randn(g * m, n, device=DEV).to(torch.bfloat16)}[kw.get("res")]
    a, a_s, ws = x, None, None
    if fp8:
        a, a_s = _fp8_rows(x)
        a_s = a_s.view(-1)
        pairs = [_fp8_rows(w[i]) for i in range(g)]
        w, ws = torch.stack([p[0] for p in pairs]), torch.stack([p[1].view(-1) for p in pairs])
    got = vit_gemm_par(a, w, bias=bias, a_scale=a_s, w_scale=ws, gelu=kw.get("gelu", False), residual=res)
    for i in range(g):
        s = slice(i * m, (i + 1) * m)
        r = None if res is None else res if kw["res"] == "shared" else res[s]
        want = vit_gemm(a[s], w[i], bias=bias[i], a_scale=None if a_s is None else a_s[s],
                        w_scale=None if ws is None else ws[i], gelu=kw.get("gelu", False), residual=r)
        assert torch.equal(got[s], want), i


def test_vit_par_small_kernels():
    """layer_norm_par, par_sum_ and par_inputs against the one-layer kernels and the same arithmetic in PyTorch."""
    from pi05_vllm.ops import vit_kernels as vk

    g, m, n = 3, 512, 1152
    torch.manual_seed(0)
    x = torch.randn(m, n, device=DEV).to(torch.bfloat16)
    xs = torch.randn(g * m, n, device=DEV).to(torch.bfloat16)
    w, b = (torch.randn(g, n, device=DEV).to(torch.bfloat16) for _ in range(2))
    for src in (x, xs):
        for quant in (False, True):
            got = vk.layer_norm_par(src, w, b, 1e-6, m=m, quant=quant)
            for i in range(g):
                s = slice(i * m, (i + 1) * m)
                want = vk.layer_norm(src if src is x else src[s], w[i], b[i], 1e-6, quant=quant)
                for p, q in zip(got if quant else (got,), want if quant else (want,)):
                    assert torch.equal(p[s], q)
    ys = torch.randn(g * m, n, device=DEV).to(torch.bfloat16)
    for own in (None, xs):
        want = x.float()
        for i in range(g):
            s = slice(i * m, (i + 1) * m)
            want = want + (ys[s].float() - (x if own is None else own[s]).float())
        assert torch.equal(vk.par_sum_(x.clone(), ys, own), want.to(torch.bfloat16))
    prev = torch.randn(g * m, n, device=DEV).to(torch.bfloat16)
    got = vk.par_inputs(x, prev)
    for i in range(g):
        want = (x.float() + (prev[i * m:(i + 1) * m].float() - prev[:m].float())).to(torch.bfloat16)
        assert torch.equal(got[i * m:(i + 1) * m], want)


@pytest.mark.parametrize("n,k,cfg", [(256, 2048, (64, 128, 64, 1, 4, 3)), (200, 2048, (128, 64, 128, 2, 8, 3)),
                                     (128, 16384, (64, 64, 128, 4, 4, 3)), (96, 4096, (64, 32, 64, 4, 4, 3))])
@pytest.mark.parametrize("m", [17, 192])
def test_lin4_gemm_is_the_fp8_gemm_on_the_decoded_codes(n, k, cfg, m):
    """ops/w4a8.lin4_gemm decodes exactly lin4_codes: same result as vit_gemm on them up to the order of the fp32 sums,
    close to the fp32 product, repeatable, for rows and columns that do not fill the last tile."""
    from pi05_vllm.ops.vit_kernels import vit_gemm
    from pi05_vllm.ops.w4a8 import W4Config, fp8_gemm, lin4_codes, lin4_gemm, lin4_pack, lin4_quantize

    g = torch.Generator(device="cuda").manual_seed(n + m)
    nib, base, ws = lin4_quantize(torch.randn(n, k, device="cuda", generator=g) * 0.01)
    codes, words = lin4_codes(nib, base), lin4_pack(nib)
    x = torch.randn(m, k, device="cuda", generator=g)
    xs = (x.abs().amax(1) / 448.0).float()
    xq = (x / xs[:, None]).to(torch.float8_e4m3fn)
    got = lin4_gemm(xq, xs, words, base, ws, W4Config(*cfg))
    assert torch.equal(got, lin4_gemm(xq, xs, words, base, ws, W4Config(*cfg)))
    ref = (xq.float() * xs[:, None]) @ (codes.float() * ws[:, None]).t()
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())  # noqa: E731
    assert rel(got, ref) < 4e-3, rel(got, ref)
    assert rel(got, vit_gemm(xq, codes, a_scale=xs, w_scale=ws)) < 4e-3
    assert torch.equal(fp8_gemm(xq, xs, codes, ws, W4Config(*cfg)), got)  # plain E4M3 weights: the same sums
