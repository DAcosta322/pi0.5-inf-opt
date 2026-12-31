"""Triton kernels for the fast lane's SigLIP encoder (PI05_VIT_TRITON=1). Per layer:

    LN1 -> qkv GEMM (+bias) -> FlashAttention-2 -> o GEMM (+bias, +residual in place)
        -> LN2 (+fp8 token quantisation) -> fc1 GEMM (+bias, GELU) [-> fp8 token quantisation] -> fc2 GEMM (+bias, +res)

8 kernels per layer (7 with bf16 MLPs) instead of vLLM's 15: vLLM adds the bias of cuBLAS's fp8 GEMM, the residuals and
the GELU in their own kernels, zero-fills FlashAttention's output buffer while capturing, and quantises activations in
separate kernels. The GEMM tiles are chosen for 512 rows on 188 SMs (TUNED_VIT, bench/tune_vit.py); cuBLAS's bias
epilogue kernel for qkv ran at 136 TFLOPS in the graph (job 1350).

Rounding points are vLLM's: each module output is bf16; a bias is added to the fp32 accumulator before the linear's
rounding (cuBLAS and CUTLASS bias epilogues; for fp8, after the scales: a_scale * (w_scale * acc) + bias); a residual add
rounds once more; LayerNorm and GELU compute in fp32 (PyTorch's kernels) and round to bf16; fp8 activations are
quantised per token from those bf16 values exactly as vLLM's scaled_fp8_quant (act_quant._fp8_token_store). Only the
order of the fp32 sums differs (GEMM K order; LayerNorm's mean and variance are two-pass here, Welford in PyTorch).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from pi05_vllm.ops.act_quant import _fp8_token_store


class VitGemmConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int


# Defaults by (N, K, fp8); bench/tune_vit.py measures the alternatives (PI05_TUNED_VIT=<file> loads its winners).
TUNED_VIT: dict[tuple[int, int, bool], VitGemmConfig] = {
    (3456, 1152, False): VitGemmConfig(128, 128, 64, 8, 8, 3),  # qkv: 108 CTAs
    (1152, 1152, False): VitGemmConfig(64, 64, 64, 8, 4, 4),  # o: 144 CTAs
    (4304, 1152, False): VitGemmConfig(128, 128, 64, 8, 8, 3),  # fc1 bf16
    (1152, 4304, False): VitGemmConfig(64, 64, 64, 8, 4, 4),  # fc2 bf16
    (4304, 1152, True): VitGemmConfig(128, 128, 128, 8, 8, 3),  # fc1 fp8: 136 CTAs
    (1152, 4304, True): VitGemmConfig(64, 64, 128, 8, 4, 4),  # fc2 fp8: 144 CTAs
    (4352, 1152, True): VitGemmConfig(128, 128, 128, 8, 8, 3),  # fc1 fp8, N padded to 4352 (PI05_VIT_FC2_PAD)
    (1152, 4352, True): VitGemmConfig(64, 64, 128, 8, 4, 5),  # fc2 fp8, K padded: 15.4 us against 21.0 (job a16)
    (2048, 1152, False): VitGemmConfig(64, 128, 64, 8, 4, 4),  # projector
    # Gemma prefix, ~576 rows (fast lane, PI05_PREFIX_TRITON / PI05_PREFIX_TRITON_FP8)
    (2560, 2048, False): VitGemmConfig(128, 128, 64, 8, 8, 3),  # qkv
    (2048, 2048, False): VitGemmConfig(128, 128, 64, 8, 8, 3),  # o
    (32768, 2048, True): VitGemmConfig(128, 256, 64, 8, 8, 3),  # gate_up fp8
    (2048, 16384, True): VitGemmConfig(128, 128, 128, 8, 8, 3),  # down fp8
    (16384, 2048, True): VitGemmConfig(64, 128, 64, 8, 4, 3),  # pruned ffn=8192 gate_up fp8
    (2048, 8192, True): VitGemmConfig(64, 128, 128, 8, 4, 3),  # pruned ffn=8192 down fp8
    (12288, 2048, True): VitGemmConfig(64, 128, 64, 8, 4, 3),  # pruned ffn=6144 gate_up fp8
    (2048, 6144, True): VitGemmConfig(64, 128, 128, 8, 4, 3),  # pruned ffn=6144 down fp8
    (20480, 2048, True): VitGemmConfig(64, 128, 64, 8, 4, 3),  # pruned ffn=10240 gate_up fp8
    (2048, 10240, True): VitGemmConfig(64, 128, 128, 8, 4, 3),  # pruned ffn=10240 down fp8
}
TUNED_VIT_SMALL: dict[tuple[int, int, bool], VitGemmConfig] = {}


# PI05_VIT_FC2_PAD: SigLIP's fc1 N / fc2 K zero-padded 4304 -> 4352 (34 blocks of 128, no masked K tail). Bit-exact;
# fc2 15.4 us against 21.0 at 512 rows (job a16, bench/a16_probe.py), where split-K (vit_gemm split=2) reached 16.3.
FC2_PAD = 4352


# kernels=group: the producer's tile width is the group (TUNED_VIT_GROUP keys (N, K, "out"|"in"); defaults below).
GROUP = 128
TUNED_VIT_GROUP: dict[tuple[int, int, str], VitGemmConfig] = {}


def vit_config(n: int, k: int, fp8: bool, *, group: int = 0, quant_out: int = 0, m: int = 512) -> VitGemmConfig:
    """The tuned tile, else a default. quant_out=G: block_n G (the producer of group scales); group=G: block_k dividing
    G (their consumer). Both start from the per-token config's other dimensions."""
    if quant_out or group:
        t = TUNED_VIT_GROUP.get((n, k, "out" if quant_out else "in"))
        if t is not None:
            return t
        c = vit_config(n, k, fp8, m=m)
        if quant_out:
            return c._replace(block_n=quant_out)
        return c if group % c.block_k == 0 else c._replace(block_k=min(group, 128))
    cfg = TUNED_VIT_SMALL.get((n, k, fp8)) if m <= 256 else None
    if cfg is None:
        cfg = TUNED_VIT.get((n, k, fp8))
    if cfg is None:
        cfg = VitGemmConfig(64, 64, 128 if fp8 else 64, 8, 4, 3)
    if m <= 256 and cfg.block_m > 64 and triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n) < 128:
        nw = 4 if (64 * cfg.block_n // (4 * 32) <= 256 and cfg.num_warps > 4) else cfg.num_warps
        cfg = cfg._replace(block_m=64, num_warps=nw)
    return cfg


def vit_configs(n: int, k: int, fp8: bool, m: int = 512) -> list[VitGemmConfig]:
    """Sweep candidates (bench/tune_vit.py) for m rows: at least 16 CTAs, at most 512 or two tiles per 128 columns,
    shared memory within 96 KB, accumulator at most 256 fp32 registers per thread."""
    import itertools

    out = []
    elt = 1 if fp8 else 2
    bms = (32, 64, 128) if m <= 256 else (64, 128)
    for bm, bn, bk, nw, ns in itertools.product(bms, (64, 128, 256), (64, 128) if fp8 else (32, 64, 128),
                                                (4, 8), (2, 3, 4, 5)):
        ctas = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        smem = (bm + bn) * bk * elt * ns
        if not 16 <= ctas <= max(512, 2 * triton.cdiv(m, 128) * triton.cdiv(n, 128)):
            continue
        if smem > 96 * 1024 or bm * bn // (nw * 32) > 256:
            continue
        out.append(VitGemmConfig(bm, bn, bk, 8, nw, ns))
    return out


@triton.jit
def _gelu_tanh_torch(x):
    """PyTorch's GELU(approximate="tanh") CUDA formula in fp32 (kBeta = sqrt(2) * 2 / sqrt(pi) * 0.5)."""
    inner = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.tanh(inner))


@triton.jit
def _vit_gemm_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    as_ptr,
    ws_ptr,
    M,
    N,
    K,
    stride_am,
    stride_wn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    FP8: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,  # 0: none, 1: GELU (tanh) after the bias rounding
    HAS_RES: tl.constexpr,
    EVEN_K: tl.constexpr,
    QUANT_OUT: tl.constexpr = False,
    qs_ptr=None,
    stride_qs=0,
    A_GROUP: tl.constexpr = 0,
    stride_as=0,
    LAYERS: tl.constexpr = False,
    stride_gr=0,
    SPLIT: tl.constexpr = 1,
    part_ptr=None,
):
    """c[M, N] = epilogue(a[M, K] @ w[N, K]^T); a, w bf16, or E4M3 codes with per-row scales as_ptr [M], ws_ptr [N].
    res_ptr may alias c_ptr (in-place residual: each element is read and written by the same program).
    QUANT_OUT (kernels=group): the bf16 result is stored as E4M3 codes with one scale per row and BLOCK_N columns at
    qs_ptr [M, cdiv(N, BLOCK_N)], each from the group's bf16 values exactly as _fp8_token_store does for a whole row.
    A_GROUP > 0: a's scales are per row and A_GROUP columns of K, as_ptr [M, cdiv(K, A_GROUP)] (A_GROUP a multiple of
    BLOCK_K): each K block's product is scaled by its group's scale before it is added.
    LAYERS (vitpar): program_id(1) is a layer g of a side-by-side group: a and c hold M rows per layer, w, bias and ws
    one matrix or row per layer (contiguous), res M rows per layer (stride_gr elements apart; 0: shared).
    SPLIT > 1 (vit_gemm split): program_id(1) is a piece s of K (K here is one piece's length, a multiple of BLOCK_K); the raw
    fp32 sums go to part_ptr [SPLIT, M, N] and _vit_split_epilogue_kernel adds them in order and applies the epilogue."""
    pid = tl.program_id(0)
    if LAYERS:
        g = tl.program_id(1).to(tl.int64)
        a_ptr += g * M * stride_am
        w_ptr += g * N * stride_wn
        c_ptr += g * M * stride_cm
        bias_ptr += g * N
        res_ptr += g * stride_gr
        if FP8:
            as_ptr += g * M
            ws_ptr += g * N
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_in_group = GROUP_M * num_pid_n
    group = pid // num_in_group
    first_m = group * GROUP_M
    size_m = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_in_group) % size_m
    pid_n = (pid % num_in_group) // size_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # Rows past M / N read row 0 instead (valid memory, no mask in the loop); their results are not stored.
    rows_a = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    rows_w = tl.where(offs_n < N, offs_n, 0).to(tl.int64)
    a_ptrs = a_ptr + rows_a[:, None] * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + rows_w[:, None] * stride_wn + offs_k[None, :]
    if SPLIT > 1:
        piece = tl.program_id(1).to(tl.int64)
        a_ptrs += piece * K
        w_ptrs += piece * K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            kmask = offs_k[None, :] < K - kk * BLOCK_K
            a = tl.load(a_ptrs, mask=kmask, other=0.0)
            w = tl.load(w_ptrs, mask=kmask, other=0.0)
        if A_GROUP > 0:
            a_gs = tl.load(as_ptr + rows_a * stride_as + (kk * BLOCK_K) // A_GROUP)
            acc += tl.dot(a, tl.trans(w)) * a_gs[:, None]
        else:
            acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    m_mask = offs_m < M
    n_mask = offs_n < N
    if SPLIT > 1:
        offs_p = piece * M * N + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
        tl.store(part_ptr + offs_p, acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        if FP8:
            w_s = tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
            if A_GROUP > 0:
                acc = w_s[None, :] * acc
            else:
                a_s = tl.load(as_ptr + offs_m, mask=m_mask, other=0.0)
                acc = a_s[:, None] * (w_s[None, :] * acc)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc.to(tl.bfloat16)
        if ACT == 1:
            y = _gelu_tanh_torch(y.to(tl.float32)).to(tl.bfloat16)
        mask = m_mask[:, None] & n_mask[None, :]
        offs_c = offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
        if HAS_RES:
            r = tl.load(res_ptr + offs_c, mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        if QUANT_OUT:  # _fp8_token_store over this tile's columns of each row
            yf = y.to(tl.float32)
            amax = tl.max(tl.where(mask, tl.abs(yf), 0.0), axis=1)
            sc = tl.maximum(tl.math.div_rn(amax, 448.0), 4.359654017857143e-06)  # MIN_SCALE
            q = tl.minimum(tl.maximum(tl.math.div_rn(yf, sc[:, None]), -448.0), 448.0)
            tl.store(c_ptr + offs_c, q.to(tl.float8e4nv), mask=mask)
            tl.store(qs_ptr + offs_m.to(tl.int64) * stride_qs + pid_n, sc, mask=m_mask)
        else:
            tl.store(c_ptr + offs_c, y, mask=mask)


@triton.jit
def _vit_split_epilogue_kernel(p_ptr, c_ptr, bias_ptr, res_ptr, as_ptr, ws_ptr, M, N, BLOCK: tl.constexpr,
                               SPLIT: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_RES: tl.constexpr):
    """One row of a split-K fp8 vit_gemm: acc = p[0] + p[1] + ... (fp32, in order), then _vit_gemm_kernel's epilogue:
    bf16(a_scale * (w_scale * acc) + bias), then bf16(y + residual). res_ptr may alias c_ptr."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    acc = tl.load(p_ptr + row * N + cols, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + (s * M + row) * N + cols, mask=mask, other=0.0)
    w_s = tl.load(ws_ptr + cols, mask=mask, other=0.0)
    acc = tl.load(as_ptr + row) * (w_s * acc)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = acc.to(tl.bfloat16)
    if HAS_RES:
        r = tl.load(res_ptr + row * N + cols, mask=mask, other=0.0)
        y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
    tl.store(c_ptr + row * N + cols, y, mask=mask)


@triton.jit
def _layer_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, q_ptr, s_ptr, N, eps, BLOCK: tl.constexpr, QUANT: tl.constexpr,
                       LAYERS: tl.constexpr = False, M=0, rows_gx=0):
    """One row: y = bf16((x - mean) * rstd * w + b) in fp32; QUANT: E4M3 codes and the per-token scale of y instead.
    LAYERS (vitpar): program_id(1) is a layer g with its own w and b row; M output rows per layer, and input rows
    rows_gx apart per layer (0: every layer reads the same rows)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    src = row
    if LAYERS:
        g = tl.program_id(1).to(tl.int64)
        src = row + g * rows_gx
        row = row + g * M
        w_ptr += g * N
        b_ptr += g * N
    x = tl.load(x_ptr + src * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / N
    rstd = tl.extra.cuda.libdevice.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (d * rstd * w + b).to(tl.bfloat16)
    if QUANT:
        _fp8_token_store(y.to(tl.float32), mask, q_ptr + row * N + cols, s_ptr + row)
    else:
        tl.store(out_ptr + row * N + cols, y, mask=mask)


@triton.jit
def _token_quant_kernel(x_ptr, q_ptr, s_ptr, N, BLOCK: tl.constexpr):
    """One row of bf16 values -> E4M3 codes and the per-token scale (vLLM's dynamic per-token quantisation)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    y = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    _fp8_token_store(y, mask, q_ptr + row * N + cols, s_ptr + row)


class VitAttnConfig(NamedTuple):
    block_m: int  # query rows per CTA (one image, one head)
    num_warps: int


DEFAULT_VIT_ATTN_CONFIG = VitAttnConfig(32, 4)  # untuned (bench/tune_vit.py sweeps VIT_ATTN_CONFIGS)
TUNED_VIT_ATTN: VitAttnConfig | None = None  # load_tuned_vit: {"attn": [block_m, num_warps]}
VIT_ATTN_CONFIGS = (VitAttnConfig(16, 4), VitAttnConfig(32, 4), VitAttnConfig(32, 8), VitAttnConfig(64, 4),
                    VitAttnConfig(64, 8))


@triton.jit
def _vit_attn_kernel(qkv_ptr, out_ptr, scale_log2, SEQ: tl.constexpr, D_MODEL: tl.constexpr, HD: tl.constexpr,
                     BLOCK_M: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr):
    """SigLIP self-attention (PI05_VIT_ATTN=1): BLOCK_M query rows of one image and one head over all SEQ keys of the
    image (no mask). qkv [rows, 3 * D_MODEL] as the qkv GEMM writes it (q, k, v; heads of HD columns), out [rows,
    D_MODEL]. One pass: fp32 logits and softmax, P rounded to bf16 for PV, fp32 accumulation, output rounded to bf16
    (FlashAttention-2's rounding points; it rescales block by block instead). HD = D0 + at most D1 columns: read as
    two power-of-two parts (72 = 64 + 8 of 16)."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    img = tl.program_id(2)
    rows = (img * SEQ + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    keys = (img * SEQ + tl.arange(0, SEQ)).to(tl.int64)
    d0 = tl.arange(0, D0)
    d1 = D0 + tl.arange(0, D1)
    m1 = d1 < HD
    stride = 3 * D_MODEL
    v_dtype = qkv_ptr.dtype.element_ty
    qb = qkv_ptr + head * HD
    kb = qb + D_MODEL
    vb = qb + 2 * D_MODEL
    q0 = tl.load(qb + rows[:, None] * stride + d0[None, :])
    q1 = tl.load(qb + rows[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)
    k0 = tl.load(kb + keys[:, None] * stride + d0[None, :])
    k1 = tl.load(kb + keys[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)
    s = tl.dot(q0, tl.trans(k0))
    s = tl.dot(q1, tl.trans(k1), s) * scale_log2
    mx = tl.max(s, 1)
    p = tl.exp2(s - mx[:, None])
    l = tl.sum(p, 1)
    pb = p.to(v_dtype)
    v0 = tl.load(vb + keys[:, None] * stride + d0[None, :])
    v1 = tl.load(vb + keys[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)
    o0 = tl.dot(pb, v0) / l[:, None]
    o1 = tl.dot(pb, v1) / l[:, None]
    ob = out_ptr + head * HD + rows[:, None] * D_MODEL
    tl.store(ob + d0[None, :], o0.to(out_ptr.dtype.element_ty))
    tl.store(ob + d1[None, :], o1.to(out_ptr.dtype.element_ty), mask=m1[None, :])


@triton.jit
def _patch_embed_kernel(
    pix_ptr,
    w_ptr,
    b_ptr,
    pos_ptr,
    out_ptr,
    M,
    N,
    stride_wn,
    stride_pos,
    stride_cm,
    GRID: tl.constexpr,
    PATCH: tl.constexpr,
    K_REAL: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROW_START: tl.constexpr = 0,
    ROWS_KEPT: tl.constexpr = 16,
):
    """Fused uint8 NHWC patch embedding: `[n_img, H, W, 3]` u8 -> `(u8 * 2/255 - 1) @ W^T + bias + pos_emb` bf16.

    Replaces 7 PyTorch/cuDNN fp32 conv2d + permute + normalize + pos_emb launches with a single Tensor-Core GEMM.
    `w_ptr` is `[N, K_PAD]` bf16 in `(dy, dx, ch)` order (zero-padded from `K_REAL = PATCH * PATCH * 3` to `K_PAD`).
    Supports optional vertical row cropping (`[ROW_START, ROW_START + ROWS_KEPT)`) for `patches=letterbox`.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_m
    pid_n = pid // num_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_m = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    rows_n = tl.where(offs_n < N, offs_n, 0).to(tl.int64)

    patches_per_img: tl.constexpr = ROWS_KEPT * GRID
    img_stride: tl.constexpr = GRID * PATCH * GRID * PATCH * 3
    row_stride: tl.constexpr = GRID * PATCH * 3
    patch_row_bytes: tl.constexpr = PATCH * 3

    c = rows_m // patches_per_img
    p_local = rows_m % patches_per_img
    py = ROW_START + p_local // GRID
    px = p_local % GRID
    p = py * GRID + px
    base_pix = c * img_stride + (py * PATCH) * row_stride + px * patch_row_bytes

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K)
    for k0 in range(0, K_PAD, BLOCK_K):
        k_idx = k0 + offs_k_base
        k_mask = k_idx < K_REAL
        dy = k_idx // patch_row_bytes
        rem = k_idx % patch_row_bytes
        pix_offs = base_pix[:, None] + dy[None, :].to(tl.int64) * row_stride + rem[None, :].to(tl.int64)
        u8 = tl.load(pix_ptr + pix_offs, mask=k_mask[None, :], other=0)
        a_f = tl.where(k_mask[None, :], u8.to(tl.float32) * (2.0 / 255.0) - 1.0, 0.0).to(tl.bfloat16)
        w_tile = tl.load(w_ptr + rows_n[:, None] * stride_wn + k_idx[None, :])
        acc = tl.dot(a_f, tl.trans(w_tile), acc)

    m_mask = offs_m < M
    n_mask = offs_n < N
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    pos = tl.load(pos_ptr + p[:, None] * stride_pos + offs_n[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    y = (acc + bias[None, :] + pos).to(tl.bfloat16)
    tl.store(out_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], y, mask=m_mask[:, None] & n_mask[None, :])


def patch_embed(
    pixels_u8: torch.Tensor,
    patch_w_nhwc_bf16: torch.Tensor,
    patch_b32: torch.Tensor,
    pos_emb32: torch.Tensor,
    *,
    patch_size: int = 14,
    row_start: int = 0,
    row_end: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel Triton SigLIP patch embedding from `[n_img, H, W, 3]` uint8 to `[n_img * rows_kept * grid, D]` bf16."""
    n_img, h, w_im, ch = pixels_u8.shape
    assert h == w_im and ch == 3 and h % patch_size == 0 and pixels_u8.is_contiguous()
    grid = h // patch_size
    r0 = int(row_start)
    r1 = grid if row_end is None else int(row_end)
    assert 0 <= r0 < r1 <= grid, (r0, r1, grid)
    rows_kept = r1 - r0
    m = n_img * rows_kept * grid
    n, k_pad = patch_w_nhwc_bf16.shape
    k_real = patch_size * patch_size * 3
    assert k_pad >= k_real and k_pad % 64 == 0 and patch_w_nhwc_bf16.dtype == torch.bfloat16
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=pixels_u8.device)
    bm, bn, bk = 64, 64, 64
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    _patch_embed_kernel[(tiles,)](
        pixels_u8,
        patch_w_nhwc_bf16,
        patch_b32,
        pos_emb32,
        out,
        m,
        n,
        patch_w_nhwc_bf16.stride(0),
        pos_emb32.stride(0),
        out.stride(0),
        GRID=grid,
        PATCH=patch_size,
        K_REAL=k_real,
        K_PAD=k_pad,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        ROW_START=r0,
        ROWS_KEPT=rows_kept,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _vit_attn_2cam_kernel(
    qkv_ptr,
    out_ptr,
    scale_log2,
    S0: tl.constexpr,
    S1: tl.constexpr,
    D_MODEL: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
):
    """Single-launch tiled online-softmax SigLIP attention for 2 cameras with equal or unequal sequence lengths."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    t0: tl.constexpr = S0 // BLOCK_M
    is_c0 = pid_m < t0
    base = tl.where(is_c0, 0, S0)
    seq = tl.where(is_c0, S0, S1)
    tile = tl.where(is_c0, pid_m, pid_m - t0)

    rows = (base + tile * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    d0 = tl.arange(0, D0)
    d1 = D0 + tl.arange(0, D1)
    m1 = d1 < HD
    stride = 3 * D_MODEL
    v_dtype = qkv_ptr.dtype.element_ty
    qb = qkv_ptr + head * HD
    kb = qb + D_MODEL
    vb = qb + 2 * D_MODEL

    q0 = tl.load(qb + rows[:, None] * stride + d0[None, :])
    q1 = tl.load(qb + rows[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)

    n_blocks = seq // BLOCK_N
    for nb in range(0, n_blocks):
        keys = (base + nb * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        k0 = tl.load(kb + keys[:, None] * stride + d0[None, :])
        k1 = tl.load(kb + keys[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s) * scale_log2
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_ij)
        p = tl.exp2(s - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        pb = p.to(v_dtype)
        v0 = tl.load(vb + keys[:, None] * stride + d0[None, :])
        v1 = tl.load(vb + keys[:, None] * stride + d1[None, :], mask=m1[None, :], other=0.0)
        acc0 = tl.dot(pb, v0, acc0)
        acc1 = tl.dot(pb, v1, acc1)
        m_i = m_ij

    o0 = acc0 / l_i[:, None]
    o1 = acc1 / l_i[:, None]
    ob = out_ptr + head * HD + rows[:, None] * D_MODEL
    tl.store(ob + d0[None, :], o0.to(out_ptr.dtype.element_ty))
    tl.store(ob + d1[None, :], o1.to(out_ptr.dtype.element_ty), mask=m1[None, :])


def vit_attention_varlen(
    qkv: torch.Tensor,
    cam_seqs: tuple[int, ...],
    heads: int,
    hd: int,
    scale: float,
    *,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
) -> torch.Tensor:
    """Single-launch SigLIP attention supporting 2 cameras with equal or unequal seq lengths (multiples of 32)."""
    assert len(cam_seqs) == 2
    s0, s1 = int(cam_seqs[0]), int(cam_seqs[1])
    d = heads * hd
    rows = s0 + s1
    bn = 64 if (s0 % 64 == 0 and s1 % 64 == 0) else 32
    bm = block_m if block_m is not None else (16 if rows <= 256 else 32)
    assert s0 % bn == 0 and s1 % bn == 0 and s0 % bm == 0 and s1 % bm == 0, (cam_seqs, bm, bn)
    assert qkv.shape == (rows, 3 * d) and qkv.is_contiguous()
    d0 = 1 << (hd.bit_length() - 1)
    d1 = 0 if d0 == hd else max(16, triton.next_power_of_2(hd - d0))
    if out is None:
        out = torch.empty(rows, d, dtype=qkv.dtype, device=qkv.device)
    assert out.shape == (rows, d) and out.is_contiguous()
    grid = (s0 // bm + s1 // bm, heads)
    _vit_attn_2cam_kernel[grid](
        qkv,
        out,
        scale * 1.4426950408889634,
        S0=s0,
        S1=s1,
        D_MODEL=d,
        HD=hd,
        BLOCK_M=bm,
        BLOCK_N=bn,
        D0=d0,
        D1=max(d1, 16),
        num_warps=4,
        num_stages=1,
    )
    return out


def vit_attention(qkv: torch.Tensor, n_img: int, seq: int, heads: int, hd: int, scale: float, *,
                  out: torch.Tensor | None = None, cfg: VitAttnConfig | None = None) -> torch.Tensor:
    """qkv [n_img * seq, 3 * heads * hd] bf16 -> attention output [n_img * seq, heads * hd] bf16 (see _vit_attn_kernel).
    seq: a power of two (256 patches per image), divisible by cfg.block_m."""
    cfg = cfg or TUNED_VIT_ATTN or DEFAULT_VIT_ATTN_CONFIG
    d = heads * hd
    rows = n_img * seq
    assert qkv.shape == (rows, 3 * d) and qkv.is_contiguous()
    assert seq & (seq - 1) == 0 and seq % cfg.block_m == 0, (seq, cfg)
    d0 = 1 << (hd.bit_length() - 1)
    d1 = 0 if d0 == hd else max(16, triton.next_power_of_2(hd - d0))
    if out is None:
        out = torch.empty(rows, d, dtype=qkv.dtype, device=qkv.device)
    assert out.shape == (rows, d) and out.is_contiguous()
    _vit_attn_kernel[(seq // cfg.block_m, heads, n_img)](qkv, out, scale * 1.4426950408889634, SEQ=seq, D_MODEL=d,
                                                          HD=hd, BLOCK_M=cfg.block_m, D0=d0, D1=max(d1, 16),
                                                          num_warps=cfg.num_warps, num_stages=1)
    return out


def vit_gemm(a: torch.Tensor, w: torch.Tensor, *, bias: torch.Tensor | None = None, a_scale: torch.Tensor | None = None,
             w_scale: torch.Tensor | None = None, gelu: bool = False, residual: torch.Tensor | None = None,
             out: torch.Tensor | None = None, cfg: VitGemmConfig | None = None, quant_out: int = 0,
             a_group: int = 0, split: int = 1):
    """a [M, K] @ w[N, K]^T -> bf16 [M, N]. fp8: a and w are E4M3 codes with fp32 scales a_scale [M], w_scale [N].
    residual: added after the linear's rounding (out may be the residual itself: in place).
    quant_out=G (kernels=group): returns (E4M3 codes [M, N], fp32 scales [M, cdiv(N, G)]), one scale per row and G
    columns (the tile width: cfg.block_n must be G). a_group=G: a_scale is [M, cdiv(K, G)], one scale per row and G
    columns of K (G a multiple of cfg.block_k), as quant_out of the producing GEMM writes them.
    split=S > 1 (fp8 per-token only, no GELU): K in S pieces, each its own CTA, whose fp32 sums a second kernel adds in a
    fixed order before the epilogue (K must be a multiple of S * cfg.block_k; pad K with zero columns otherwise)."""
    m, k = a.shape
    n = w.shape[0]
    fp8 = a.dtype == torch.float8_e4m3fn
    assert w.shape[1] == k and a.stride(1) == 1 and w.stride(1) == 1 and (w.dtype == a.dtype)
    if fp8:
        assert a_scale is not None and w_scale is not None
        assert a_scale.dtype == torch.float32 and w_scale.dtype == torch.float32
    cfg = cfg or vit_config(n, k, fp8, group=a_group, quant_out=quant_out, m=m)
    if a_group:
        assert fp8 and a_group % cfg.block_k == 0, (a_group, cfg)
        assert a_scale.shape == (m, triton.cdiv(k, a_group)) and a_scale.stride(1) == 1, a_scale.shape
    qs = None
    if quant_out:
        assert cfg.block_n == quant_out and residual is None and out is None, (quant_out, cfg)
        out = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=a.device)
        qs = torch.empty(m, triton.cdiv(n, quant_out), dtype=torch.float32, device=a.device)
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    if residual is not None:
        assert residual.shape == out.shape and residual.stride() == out.stride()
    if split > 1:
        assert fp8 and not (gelu or quant_out or a_group) and k % (split * cfg.block_k) == 0, (k, split, cfg)
        assert a_scale.shape == (m,) and w_scale.shape == (n,), (a_scale.shape, w_scale.shape)
        part = torch.empty(split, m, n, dtype=torch.float32, device=a.device)
        _vit_gemm_kernel[(triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n), split)](
            a, w, part, out, out, a_scale, w_scale, m, n, k // split, a.stride(0), w.stride(0), n,
            BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, GROUP_M=cfg.group_m, FP8=True,
            HAS_BIAS=False, ACT=0, HAS_RES=False, EVEN_K=True, SPLIT=split, part_ptr=part,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages)
        assert out.is_contiguous()
        _vit_split_epilogue_kernel[(m,)](
            part, out, bias if bias is not None else out, residual if residual is not None else out, a_scale, w_scale,
            m, n, BLOCK=triton.next_power_of_2(n), SPLIT=split, HAS_BIAS=bias is not None,
            HAS_RES=residual is not None, num_warps=4)
        return out
    grid = (triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n),)
    _vit_gemm_kernel[grid](
        a,
        w,
        out,
        bias if bias is not None else out,
        residual if residual is not None else out,
        a_scale if fp8 else out,
        w_scale if fp8 else out,
        m,
        n,
        k,
        a.stride(0),
        w.stride(0),
        out.stride(0),
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        GROUP_M=cfg.group_m,
        FP8=fp8,
        HAS_BIAS=bias is not None,
        ACT=1 if gelu else 0,
        HAS_RES=residual is not None,
        EVEN_K=k % cfg.block_k == 0,
        QUANT_OUT=bool(quant_out),
        qs_ptr=qs,
        stride_qs=qs.stride(0) if qs is not None else 0,
        A_GROUP=a_group,
        stride_as=a_scale.stride(0) if a_group else 0,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return (out, qs) if quant_out else out


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, *, quant: bool = False,
               out: torch.Tensor | None = None):
    """x [M, N] bf16 -> bf16 [M, N], or (E4M3 codes [M, N], fp32 scales [M]) with quant."""
    m, n = x.shape
    assert x.is_contiguous()
    block = triton.next_power_of_2(n)
    nw = 4 if block <= 2048 else 8
    if quant:
        q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty(m, dtype=torch.float32, device=x.device)
        _layer_norm_kernel[(m,)](x, weight, bias, x, q, s, n, eps, BLOCK=block, QUANT=True, num_warps=nw)
        return q, s
    out = torch.empty_like(x) if out is None else out
    _layer_norm_kernel[(m,)](x, weight, bias, out, x, x, n, eps, BLOCK=block, QUANT=False, num_warps=nw)
    return out


# ---------------------------------------------------------------- side-by-side layers (lever vitpar=A:K)


@triton.jit
def _par_sum_kernel(x_ptr, xs_ptr, ys_ptr, M, N, BLOCK: tl.constexpr, G: tl.constexpr, SHARED: tl.constexpr):
    """One row: x = bf16(x + sum_g (y_g - x_g)) in fp32, in place; x_g is x itself (SHARED) or the layer's own input."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    acc = x
    for g in tl.static_range(0, G):
        y = tl.load(ys_ptr + (g * M + row) * N + cols, mask=mask, other=0.0).to(tl.float32)
        if SHARED:
            acc += y - x
        else:
            acc += y - tl.load(xs_ptr + (g * M + row) * N + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + row * N + cols, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _par_inputs_kernel(x_ptr, p_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    """Layer g's input of a side-by-side group from an earlier frame's layer inputs p [G, M, N]: bf16(x + (p_g - p_0))."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    p0 = tl.load(p_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    pg = tl.load(p_ptr + (g * M + row) * N + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + (g * M + row) * N + cols, (x + (pg - p0)).to(tl.bfloat16), mask=mask)


# Tiles for a group of G layers by (N, K, fp8, G); the single-layer tile otherwise (PI05_TUNED_VIT "par" loads winners).
TUNED_VIT_PAR: dict[tuple[int, int, bool, int], VitGemmConfig] = {}


def vit_gemm_par(a: torch.Tensor, w: torch.Tensor, *, bias: torch.Tensor | None = None,
                 a_scale: torch.Tensor | None = None, w_scale: torch.Tensor | None = None, gelu: bool = False,
                 residual: torch.Tensor | None = None, cfg: VitGemmConfig | None = None) -> torch.Tensor:
    """G layers' vit_gemm in one kernel: a [G * M, K] @ w [G, N, K]^T per layer -> bf16 [G * M, N]. bias, w_scale [G, N],
    a_scale [G * M]; residual [G * M, N], or [M, N] added to every layer's rows. Same epilogues and rounding as vit_gemm."""
    g, n, k = w.shape
    m = a.shape[0] // g
    fp8 = a.dtype == torch.float8_e4m3fn
    assert a.shape == (g * m, k) and a.is_contiguous() and w.is_contiguous() and w.dtype == a.dtype
    assert bias is None or (bias.shape == (g, n) and bias.is_contiguous())
    if fp8:
        assert a_scale.shape == (g * m,) and w_scale.shape == (g, n) and w_scale.is_contiguous()
        assert a_scale.dtype == torch.float32 and w_scale.dtype == torch.float32
    out = torch.empty(g * m, n, dtype=torch.bfloat16, device=a.device)
    stride_gr = 0
    if residual is not None:
        assert residual.shape in ((g * m, n), (m, n)) and residual.is_contiguous(), residual.shape
        stride_gr = m * n if residual.shape[0] == g * m and g > 1 else 0
    cfg = cfg or TUNED_VIT_PAR.get((n, k, fp8, g)) or vit_config(n, k, fp8)
    _vit_gemm_kernel[(triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n), g)](
        a, w, out, bias if bias is not None else out, residual if residual is not None else out,
        a_scale if fp8 else out, w_scale if fp8 else out, m, n, k, k, k, n, BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k, GROUP_M=cfg.group_m, FP8=fp8, HAS_BIAS=bias is not None, ACT=1 if gelu else 0,
        HAS_RES=residual is not None, EVEN_K=k % cfg.block_k == 0, LAYERS=True, stride_gr=stride_gr,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return out


def layer_norm_par(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, *, m: int, quant: bool = False):
    """G layers' layer_norm in one kernel: x [m, N] (read by every layer) or [G * m, N], weight and bias [G, N] -> bf16
    [G * m, N], or (E4M3 codes [G * m, N], fp32 scales [G * m]) with quant."""
    g, n = weight.shape
    assert x.is_contiguous() and weight.is_contiguous() and bias.is_contiguous()
    assert bias.shape == (g, n) and x.shape in ((m, n), (g * m, n)), (x.shape, m, g)
    kw = dict(BLOCK=triton.next_power_of_2(n), QUANT=quant, LAYERS=True, M=m, rows_gx=0 if x.shape[0] == m else m,
              num_warps=4 if n <= 2048 else 8)
    if quant:
        q = torch.empty(g * m, n, dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty(g * m, dtype=torch.float32, device=x.device)
        _layer_norm_kernel[(m, g)](x, weight, bias, x, q, s, n, eps, **kw)
        return q, s
    out = torch.empty(g * m, n, dtype=x.dtype, device=x.device)
    _layer_norm_kernel[(m, g)](x, weight, bias, out, x, x, n, eps, **kw)
    return out


def par_sum_(x: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor | None = None) -> torch.Tensor:
    """x [M, N] <- bf16(x + sum_g (ys_g - xs_g)), in place; ys [G * M, N] the layers' outputs, xs their inputs (None: x)."""
    m, n = x.shape
    g = ys.shape[0] // m
    assert ys.shape == (g * m, n) and (xs is None or xs.shape == ys.shape)
    assert x.is_contiguous() and ys.is_contiguous() and (xs is None or xs.is_contiguous())
    _par_sum_kernel[(m,)](x, ys if xs is None else xs, ys, m, n, BLOCK=triton.next_power_of_2(n), G=g, SHARED=xs is None,
                          num_warps=4)
    return x


def par_inputs(x: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """The inputs [G * M, N] of a side-by-side group's layers: x [M, N] plus how much each layer's input differed from
    the group's on an earlier frame (prev [G * M, N])."""
    m, n = x.shape
    g = prev.shape[0] // m
    assert prev.shape == (g * m, n) and x.is_contiguous() and prev.is_contiguous()
    out = torch.empty_like(prev)
    _par_inputs_kernel[(m, g)](x, prev, out, m, n, BLOCK=triton.next_power_of_2(n), num_warps=4)
    return out


def token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, N] -> (E4M3 codes [M, N], fp32 per-token scales [M])."""
    m, n = x.shape
    assert x.is_contiguous()
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(m, dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(n)
    _token_quant_kernel[(m,)](x, q, s, n, BLOCK=block, num_warps=8 if block >= 4096 else 4)
    return q, s


def vit_attention_sdpa(qkv: torch.Tensor, n_img: int, seq: int, heads: int, hd: int, scale: float, *,
                       out: torch.Tensor | None = None) -> torch.Tensor:
    """Pure-PyTorch SDPA fallback for SigLIP attention (zero vLLM dependency, any seq length)."""
    import torch.nn.functional as F

    d = heads * hd
    q = qkv[:, :d].view(n_img, seq, heads, hd).transpose(1, 2)
    k = qkv[:, d : 2 * d].view(n_img, seq, heads, hd).transpose(1, 2)
    v = qkv[:, 2 * d :].view(n_img, seq, heads, hd).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2).contiguous().view(n_img * seq, d)
    if out is not None:
        out.copy_(y)
        return out
    return y


def load_tuned_vit(path: str) -> None:
    """Winners of bench/tune_vit.py: {"gemm": {"N,K,FP8": cfg}, "group": {"N,K,out|in": cfg}, "attn": [bm, nw]}."""
    import json
    import pathlib

    global TUNED_VIT_ATTN
    t = json.loads(pathlib.Path(path).read_text())
    for key, cfg in t.get("gemm", {}).items():
        n, k, fp8 = (int(v) for v in key.split(","))
        TUNED_VIT[(n, k, bool(fp8))] = VitGemmConfig(*cfg)
    for key, cfg in t.get("group", {}).items():
        n, k, mode = key.split(",")
        TUNED_VIT_GROUP[(int(n), int(k), mode)] = VitGemmConfig(*cfg)
    for key, cfg in t.get("par", {}).items():
        n, k, fp8, g = (int(v) for v in key.split(","))
        TUNED_VIT_PAR[(n, k, bool(fp8), g)] = VitGemmConfig(*cfg)
    if t.get("attn"):
        TUNED_VIT_ATTN = VitAttnConfig(*t["attn"])
