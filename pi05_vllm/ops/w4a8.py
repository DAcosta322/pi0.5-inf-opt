"""4-bit weight GEMMs for bandwidth-limited GPUs (Jetson AGX Thor SM110, Orin SM87, L4/L40S SM89) and RTX PRO 6000:

  1. W4A8 (`lin4_gemm`): 4.5-bit `lin4` E4M3-subgrid weights + per-token E4M3 activations (SM89 / SM110 / SM120),
     with fused bias, tanh-GELU, and residual epilogues (matching ops/vit_kernels.py).
  2. W4A16 (`int4_w4a16_gemm`): 4.25-bit `int4_g128` symmetric signed-int4 weights + bf16/fp16 activations
     (runs on SM87 Orin where FP8 does not exist, and on every newer architecture as a universal fallback).
  3. Plain FP8 (`fp8_gemm`): same kernel with E4M3 weights, for flexible 64-row / split-K tiles on SM89/SM110/SM120.

Format "lin4" (4.5 bits per weight, as NVFP4): weights in blocks of 16 along K. A block stores one base byte B (0..98)
and 16 nibbles n = s m (sign bit 3, m = 0..7). The weight is the E4M3 number with sign s and magnitude code B + 4 m,
times the row's fp32 scale. Decoding is two masks, a shift and an add on four weights at a time inside a 32-bit word,
then an ordinary E4M3 x E4M3 tensor-core product.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

BLOCK = 16
TOP = 0x7E  # E4M3 code of 448, the largest finite value
BASE_MAX = TOP - 28


def _e4m3_values() -> torch.Tensor:
    return torch.arange(TOP + 1, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


def lin4_quantize(w: torch.Tensor, tries: int = 10, rows: int = 4096) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [N, K] (K a multiple of 16) -> (nibbles uint8 [N, K], bases uint8 [N, K / 16], row scales fp32 [N]): per block
    the base with the least squared error among the first one that does not clip and `tries` - 1 smaller ones."""
    n, k = w.shape
    assert k % BLOCK == 0, w.shape
    vals = _e4m3_values().to(w.device)
    ws = (w.float().abs().amax(1) / 448.0).clamp(min=1e-12)
    nib = torch.empty(n, k, dtype=torch.uint8, device=w.device)
    base = torch.empty(n, k // BLOCK, dtype=torch.uint8, device=w.device)
    table = vals[torch.arange(BASE_MAX + 1, device=w.device)[:, None] + 4 * torch.arange(8, device=w.device)]  # [99, 8]
    mids = (table[:, 1:] + table[:, :-1]) / 2
    for r in range(0, n, rows):
        x = (w[r:r + rows].float() / ws[r:r + rows, None]).view(-1, k // BLOCK, BLOCK)
        a = x.abs()
        first = torch.searchsorted(table[:, 7].contiguous(), a.amax(-1).contiguous()).clamp(max=BASE_MAX)
        best_e, best_b, best_m = None, None, None
        for t in range(tries):
            b = (first - t).clamp(min=0)
            m = (a[..., None] > mids[b][..., None, :]).sum(-1)
            e = (table[b].gather(-1, m) - a).pow(2).sum(-1)
            if best_e is None:
                best_e, best_b, best_m = e, b, m
            else:
                better = e < best_e
                best_e = torch.where(better, e, best_e)
                best_b = torch.where(better, b, best_b)
                best_m = torch.where(better[..., None], m, best_m)
        base[r:r + rows] = best_b.to(torch.uint8)
        nib[r:r + rows] = (best_m + 8 * (x < 0)).to(torch.uint8).view(-1, k)
    return nib, base, ws


def lin4_codes(nib: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """The E4M3 codes [N, K] (float8_e4m3fn) the kernel decodes."""
    b = base.repeat_interleave(BLOCK, dim=1).int()
    n = nib.int()
    return (((n & 8) << 4) | (b + 4 * (n & 7))).to(torch.uint8).view(torch.float8_e4m3fn)


def lin4_dequantize(nib: torch.Tensor, base: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    return lin4_codes(nib, base).float() * ws[:, None]


def lin4_pack(nib: torch.Tensor) -> torch.Tensor:
    """Nibbles [N, K] -> words int32 [N, K / 8]."""
    n, k = nib.shape
    x = nib.view(n, k // 8, 2, 4).long()  # [.., word, h, b]
    shift = (4 * torch.arange(2, device=nib.device)[:, None] + 8 * torch.arange(4, device=nib.device)).long()
    u = (x << shift).sum(dim=(2, 3))
    return torch.where(u >= 2**31, u - 2**32, u).to(torch.int32)


class W4Config(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    split: int  # pieces of K, each its own CTA; their fp32 sums are added in a fixed order by the split epilogue
    num_warps: int
    num_stages: int


# (N, K) -> tiles; updated per architecture by arch_profiles.load_profile_tiles()
TUNED_W4: dict[tuple[int, int], W4Config] = {
    (32768, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 16384): W4Config(64, 64, 128, 4, 4, 3),
    (20480, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 10240): W4Config(64, 64, 128, 4, 4, 3),
    (16384, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 8192): W4Config(64, 64, 128, 4, 4, 3),
    (12288, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 6144): W4Config(64, 64, 128, 4, 4, 3),
    (4352, 1152): W4Config(64, 128, 64, 1, 4, 3),
    (1152, 4352): W4Config(64, 64, 64, 2, 4, 3),
}
TUNED_W4_SMALL: dict[tuple[int, int], W4Config] = {}
TUNED_W4A16: dict[tuple[int, int], W4Config] = {
    (32768, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 16384): W4Config(64, 64, 64, 4, 4, 3),
    (20480, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 10240): W4Config(64, 64, 64, 4, 4, 3),
    (16384, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 8192): W4Config(64, 64, 64, 4, 4, 3),
    (12288, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 6144): W4Config(64, 64, 64, 4, 4, 3),
    (4352, 1152): W4Config(64, 128, 64, 1, 4, 3),
    (1152, 4352): W4Config(64, 64, 64, 2, 4, 3),
    (3456, 1152): W4Config(64, 128, 64, 1, 4, 3),
}
DEFAULT_W4 = W4Config(64, 64, 64, 1, 4, 3)


def w4_configs(n: int, k: int, m: int = 576, *, w4a16: bool = False) -> list[W4Config]:
    """Candidate tile configs for sweeping W4A8 or W4A16 on a given GPU architecture."""
    out = []
    bks = (64, 128) if not w4a16 else (64, 128)
    for bm, bn, bk, sp, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), bks, (1, 2, 4), (4, 8), (2, 3, 4)):
        if k % (bk * sp):
            continue
        if w4a16 and 128 % bk != 0:
            continue
        ctas = triton.cdiv(m, bm) * triton.cdiv(n, bn) * sp
        smem = (bm * (2 if w4a16 else 1) + bn * 0.5) * bk * ns
        if not 16 <= ctas <= 2048 or smem > 96 * 1024 or bm * bn // (nw * 32) > 256:
            continue
        out.append(W4Config(bm, bn, bk, sp, nw, ns))
    return out


@triton.jit
def _gelu_tanh_fp32(x):
    """PyTorch GELU(approximate='tanh') in fp32."""
    inner = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.tanh(inner))


@triton.jit
def _lin4_gemm_kernel(
    a_ptr, w_ptr, b_ptr, c_ptr, bias_ptr, res_ptr, as_ptr, ws_ptr,
    M, N, KS, stride_am, stride_wn, stride_bn, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr, LIN4: tl.constexpr = True,
    HAS_BIAS: tl.constexpr = False, ACT: tl.constexpr = 0, HAS_RES: tl.constexpr = False,
):
    """c[M, N] = epilogue(a[M, K] @ w[N, K]^T) with a in E4M3 (scale per row) and w in lin4 (words [N, K / 8],
    bases [N, K / 16], scale per row) or, LIN4=False, plain E4M3 codes [N, K] at w_ptr.
    SPLIT: c is fp32 [SPLIT, M, N], piece s over K columns [s KS, (s + 1) KS); otherwise bf16 [M, N]."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    offs_m = (pid % num_m) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid // num_m) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_a = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    rows_w = tl.where(offs_n < N, offs_n, 0).to(tl.int64)
    if SPLIT:
        s = tl.program_id(1).to(tl.int64)
        a_ptr += s * KS
        w_ptr += s * (KS // 8 if LIN4 else KS)
        b_ptr += s * (KS // 16)
        c_ptr += s * M * N
    a_ptrs = a_ptr + rows_a[:, None] * stride_am + tl.arange(0, BLOCK_K)[None, :]
    w_ptrs = w_ptr + rows_w[:, None] * stride_wn + tl.arange(0, BLOCK_K // 8 if LIN4 else BLOCK_K)[None, :]
    b_ptrs = b_ptr + rows_w[:, None] * stride_bn + tl.arange(0, BLOCK_K // 16)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(KS, BLOCK_K)):
        a = tl.load(a_ptrs)
        if LIN4:
            u = tl.reshape(tl.load(w_ptrs), (BLOCK_N, BLOCK_K // 16, 2))
            base = (tl.load(b_ptrs).to(tl.int32) * 0x01010101)[:, :, None]
            lo, hi = u & 0x0F0F0F0F, (u >> 4) & 0x0F0F0F0F
            lo = ((lo & 0x08080808) << 4) | (base + ((lo & 0x07070707) << 2))
            hi = ((hi & 0x08080808) << 4) | (base + ((hi & 0x07070707) << 2))
            b0 = tl.join(lo.to(tl.uint8), hi.to(tl.uint8))
            b1 = tl.join((lo >> 8).to(tl.uint8), (hi >> 8).to(tl.uint8))
            b2 = tl.join((lo >> 16).to(tl.uint8), (hi >> 16).to(tl.uint8))
            b3 = tl.join((lo >> 24).to(tl.uint8), (hi >> 24).to(tl.uint8))
            w = tl.join(tl.join(b0, b2), tl.join(b1, b3))
            w = tl.reshape(w, (BLOCK_N, BLOCK_K)).to(tl.float8e4nv, bitcast=True)
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K // 8 if LIN4 else BLOCK_K
        b_ptrs += BLOCK_K // 16
    m_mask, n_mask = offs_m < M, offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    c_ptrs = c_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
    if SPLIT:
        tl.store(c_ptrs, acc, mask=mask)
    else:
        w_s = tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
        a_s = tl.load(as_ptr + offs_m, mask=m_mask, other=0.0)
        acc = a_s[:, None] * (w_s[None, :] * acc)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc.to(tl.bfloat16)
        if ACT == 1:
            y = _gelu_tanh_fp32(y.to(tl.float32)).to(tl.bfloat16)
        if HAS_RES:
            r = tl.load(res_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        tl.store(c_ptrs, y, mask=mask)


@triton.jit
def _split_sum_kernel(
    p_ptr, c_ptr, bias_ptr, res_ptr, as_ptr, ws_ptr, M, N,
    BLOCK: tl.constexpr, SPLIT: tl.constexpr,
    SCALE: tl.constexpr = True, HAS_BIAS: tl.constexpr = False,
    ACT: tl.constexpr = 0, HAS_RES: tl.constexpr = False,
    A_ONLY_SCALE: tl.constexpr = False,
):
    """bf16 c[m, n] = epilogue([a_scale[m] * [w_scale[n] *]] sum_s p[s, m, n]), one program per BLOCK columns."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.load(p_ptr + row * N + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + (s * M + row) * N + offs, mask=mask, other=0.0)
    if SCALE:
        if A_ONLY_SCALE:
            acc = tl.load(as_ptr + row) * acc
        else:
            w_s = tl.load(ws_ptr + offs, mask=mask, other=0.0)
            acc = tl.load(as_ptr + row) * (w_s * acc)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = acc.to(c_ptr.dtype.element_ty)
    if ACT == 1:
        y = _gelu_tanh_fp32(y.to(tl.float32)).to(c_ptr.dtype.element_ty)
    if HAS_RES:
        r = tl.load(res_ptr + row * N + offs, mask=mask, other=0.0)
        y = (y.to(tl.float32) + r.to(tl.float32)).to(c_ptr.dtype.element_ty)
    tl.store(c_ptr + row * N + offs, y, mask=mask)


@triton.jit
def _w4a16_gemm_kernel(
    a_ptr, w_ptr, ws_ptr, c_ptr, bias_ptr, res_ptr,
    M, N, KS, stride_am, stride_wn, stride_ws, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr, HAS_BIAS: tl.constexpr = False,
    ACT: tl.constexpr = 0, HAS_RES: tl.constexpr = False,
):
    """W4A16 GEMM (SM87 Orin + universal fallback): a [M, K] bf16/fp16 @ int4_g128 w [N, K/2] uint8 with fp32
    scales [N, K/128]. Every BLOCK_K divides 128 so one scale tile applies per K step."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    offs_m = (pid % num_m) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid // num_m) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_a = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    rows_w = tl.where(offs_n < N, offs_n, 0).to(tl.int64)
    k0 = 0
    if SPLIT:
        s = tl.program_id(1).to(tl.int64)
        k0 = s * KS
        a_ptr += k0
        w_ptr += k0 // 2
        c_ptr += s * M * N
    a_ptrs = a_ptr + rows_a[:, None] * stride_am + tl.arange(0, BLOCK_K)[None, :]
    w_ptrs = w_ptr + rows_w[:, None] * stride_wn + tl.arange(0, BLOCK_K // 2)[None, :]
    out_dt = a_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in range(0, tl.cdiv(KS, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.int8, bitcast=True)
        q = tl.reshape(tl.join((b << 4) >> 4, b >> 4), (BLOCK_N, BLOCK_K)).to(tl.float32)
        g_idx = (k0 + step * BLOCK_K) // 128
        sc = tl.load(ws_ptr + rows_w * stride_ws + g_idx)
        w = (q * sc[:, None]).to(out_dt)
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K // 2
    m_mask, n_mask = offs_m < M, offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    c_ptrs = c_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
    if SPLIT:
        tl.store(c_ptrs, acc, mask=mask)
    else:
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc.to(out_dt)
        if ACT == 1:
            y = _gelu_tanh_fp32(y.to(tl.float32)).to(out_dt)
        if HAS_RES:
            r = tl.load(res_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(out_dt)
        tl.store(c_ptrs, y, mask=mask)


def lin4_gemm(
    a: torch.Tensor, a_scale: torch.Tensor, words: torch.Tensor, base: torch.Tensor, w_scale: torch.Tensor,
    cfg: W4Config | None = None, *, bias: torch.Tensor | None = None, gelu: bool = False,
    residual: torch.Tensor | None = None, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """a [M, K] E4M3 codes with fp32 scales [M]; words int32 [N, K / 8], base uint8 [N, K / 16], w_scale fp32 [N]
    -> bf16 [M, N], with optional fused bias, tanh-GELU, and residual epilogues."""
    m, k = a.shape
    n = words.shape[0]
    assert words.shape == (n, k // 8) and base.shape == (n, k // 16)
    if cfg is None:
        c = TUNED_W4_SMALL.get((n, k)) if m <= 256 else None
        if c is None:
            c = TUNED_W4.get((n, k), DEFAULT_W4)
            # Small-M merged-token grids (M <= 256) need split-K on wide-K GEMMs to keep 142-188 SM GPUs saturated.
            if m <= 256 and c.split == 1:
                if k >= 8192 and k % (c.block_k * 4) == 0:
                    c = c._replace(split=4)
                elif k >= 4096 and k % (64 * 2) == 0:
                    c = c._replace(block_k=64, split=2)
    else:
        c = cfg
    return _gemm(a, a_scale, words, base, w_scale, c, bias=bias, gelu=gelu, residual=residual, out=out)


def fp8_gemm(
    a: torch.Tensor, a_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, cfg: W4Config, *,
    bias: torch.Tensor | None = None, gelu: bool = False, residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The same with w [N, K] E4M3 codes: CUTLASS's operands and scales, other tiles and summation order."""
    assert w.dtype == torch.float8_e4m3fn and w.shape[1] == a.shape[1] and w.stride(1) == 1
    return _gemm(a, a_scale, w, None, w_scale, cfg, bias=bias, gelu=gelu, residual=residual, out=out)


def _gemm(a, a_scale, w, base, w_scale, cfg: W4Config, *, bias=None, gelu: bool = False, residual=None, out=None) -> torch.Tensor:
    (m, k), n = a.shape, w.shape[0]
    assert a.dtype == torch.float8_e4m3fn and a.stride(1) == 1 and k % (cfg.block_k * cfg.split) == 0, (a.dtype, k, cfg)
    assert a_scale.shape == (m,) and w_scale.shape == (n,) and a_scale.dtype == w_scale.dtype == torch.float32
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    if residual is not None:
        assert residual.shape == out.shape and residual.stride() == out.stride()
    split = cfg.split > 1
    part = torch.empty(cfg.split, m, n, dtype=torch.float32, device=a.device) if split else out
    tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    _lin4_gemm_kernel[(tiles, cfg.split)](
        a, w, base if base is not None else w, part,
        bias if bias is not None else out, residual if residual is not None else out,
        a_scale, w_scale, m, n, k // cfg.split, a.stride(0), w.stride(0),
        base.stride(0) if base is not None else 0, n if split else out.stride(0),
        BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k,
        SPLIT=split, LIN4=base is not None,
        HAS_BIAS=(bias is not None) and not split, ACT=(1 if gelu else 0) if not split else 0,
        HAS_RES=(residual is not None) and not split,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )
    if split:
        assert out.is_contiguous()
        _split_sum_kernel[(m, triton.cdiv(n, 1024))](
            part, out, bias if bias is not None else out, residual if residual is not None else out,
            a_scale, w_scale, m, n, BLOCK=1024, SPLIT=cfg.split, SCALE=True,
            HAS_BIAS=bias is not None, ACT=1 if gelu else 0, HAS_RES=residual is not None, num_warps=4,
        )
    return out


def int4_w4a16_gemm(
    a: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, cfg: W4Config | None = None, *,
    bias: torch.Tensor | None = None, gelu: bool = False, residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """a [M, K] bf16/fp16 @ int4_g128 packed uint8 [N, K/2] with fp32 scales [N, K/128] -> a.dtype [M, N]."""
    (m, k), n = a.shape, packed.shape[0]
    cfg = cfg or TUNED_W4A16.get((n, k), DEFAULT_W4)
    assert a.dtype in (torch.bfloat16, torch.float16) and a.stride(1) == 1
    assert packed.dtype == torch.uint8 and packed.shape == (n, k // 2) and packed.stride(1) == 1
    assert scales.dtype == torch.float32 and scales.shape == (n, k // 128) and scales.stride(1) == 1
    assert k % (cfg.block_k * cfg.split) == 0 and 128 % cfg.block_k == 0, (k, cfg)
    if out is None:
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    if residual is not None:
        assert residual.shape == out.shape and residual.stride() == out.stride()
    split = cfg.split > 1
    part = torch.empty(cfg.split, m, n, dtype=torch.float32, device=a.device) if split else out
    tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    _w4a16_gemm_kernel[(tiles, cfg.split)](
        a, packed, scales, part,
        bias if bias is not None else out, residual if residual is not None else out,
        m, n, k // cfg.split, a.stride(0), packed.stride(0), scales.stride(0), n if split else out.stride(0),
        BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k,
        SPLIT=split,
        HAS_BIAS=(bias is not None) and not split, ACT=(1 if gelu else 0) if not split else 0,
        HAS_RES=(residual is not None) and not split,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )
    if split:
        assert out.is_contiguous()
        _split_sum_kernel[(m, triton.cdiv(n, 1024))](
            part, out, bias if bias is not None else out, residual if residual is not None else out,
            scales, scales, m, n, BLOCK=1024, SPLIT=cfg.split, SCALE=False,
            HAS_BIAS=bias is not None, ACT=1 if gelu else 0, HAS_RES=residual is not None, num_warps=4,
        )
    return out
