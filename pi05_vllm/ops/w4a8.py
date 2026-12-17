"""4-bit weights with 8-bit activations for the prefix MLPs (2026-12-16): a weight format made for fast decoding, and its
Triton GEMM.

Why: 4-bit weights passed gate R1 (q2r) and 4-bit activations failed it (q2ra), and the NVFP4 kernels need both. Outcome
(results/w4a8_bench.json, results/prefix_prefetch.json): correct but no faster than FP8, 60 against 58 us for `gate_up` and
47 against 36 for `down` at 192 rows. The GEMMs take the same time with their weights already in L2, so they are limited by
arithmetic, which is FP8 either way; NVFP4 wins through its 4-bit arithmetic, not its smaller weights. Not used by any lane.
The same kernel takes plain E4M3 weights (fp8_gemm): 64-row tiles and a repeatable split-K for about 180 rows, where
CUTLASS's 128-row tiles do the work of 256.

Format "lin4" (4.5 bits per weight, as NVFP4): weights in blocks of 16 along K. A block stores one base byte B (0..98) and
16 nibbles n = s m (sign bit 3, m = 0..7). The weight is the E4M3 number with sign s and magnitude code B + 4 m, times the
row's fp32 scale. B + 4 m steps through magnitudes about 1, 1.5, 2, 3, 4, 6, 8, 12 times the first one, and B shifts all
of them in steps of about 2^(1/8). There is no zero code (the smallest magnitude is 1/12 of the largest). Decoding is two
masks, a shift and an add on four weights at a time inside a 32-bit word, then an ordinary E4M3 x E4M3 product.

Words: a block's nibbles fill two uint32, element 8 j + 4 h + b in word j at bit 8 b + 4 h.
"""

from __future__ import annotations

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
    """w [N, K] (K a multiple of 16) -> (nibbles uint8 [N, K], bases uint8 [N, K / 16], row scales fp32 [N]): per block the
    base with the least squared error among the first one that does not clip and `tries` - 1 smaller ones (clipping the
    block's largest weights), nearest magnitude per weight."""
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
    split: int  # pieces of K, each its own CTA; their fp32 sums are added in a fixed order by _split_sum_kernel
    num_warps: int
    num_stages: int


# (N, K) -> tiles for about 190 rows; bench/w4a8_bench.py measures the alternatives
TUNED_W4: dict[tuple[int, int], W4Config] = {
    (32768, 2048): W4Config(64, 128, 64, 1, 4, 3),
    (2048, 16384): W4Config(64, 64, 128, 4, 4, 3),
}
DEFAULT_W4 = W4Config(64, 64, 64, 1, 4, 3)


@triton.jit
def _lin4_gemm_kernel(a_ptr, w_ptr, b_ptr, c_ptr, as_ptr, ws_ptr, M, N, KS, stride_am, stride_wn, stride_bn, stride_cm,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr,
                      LIN4: tl.constexpr = True):
    """c[M, N] = a[M, K] @ w[N, K]^T with a in E4M3 (scale per row) and w in lin4 (words [N, K / 8], bases [N, K / 16],
    scale per row) or, LIN4=False, plain E4M3 codes [N, K] at w_ptr. SPLIT: c is fp32 [SPLIT, M, N], piece s over K columns [s KS, (s + 1) KS); otherwise bf16 [M, N]."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    offs_m = (pid % num_m) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid // num_m) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_a = tl.where(offs_m < M, offs_m, 0).to(tl.int64)  # rows past the end read row 0 and are not stored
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
            lo, hi = u & 0x0F0F0F0F, (u >> 4) & 0x0F0F0F0F  # four nibbles each, one per byte
            lo = ((lo & 0x08080808) << 4) | (base + ((lo & 0x07070707) << 2))  # four E4M3 codes
            hi = ((hi & 0x08080808) << 4) | (base + ((hi & 0x07070707) << 2))
            # bytes by tl.join, not by a broadcast shift: joined values stay in one thread, so a word is decoded once
            b0 = tl.join(lo.to(tl.uint8), hi.to(tl.uint8))
            b1 = tl.join((lo >> 8).to(tl.uint8), (hi >> 8).to(tl.uint8))
            b2 = tl.join((lo >> 16).to(tl.uint8), (hi >> 16).to(tl.uint8))
            b3 = tl.join((lo >> 24).to(tl.uint8), (hi >> 24).to(tl.uint8))
            w = tl.join(tl.join(b0, b2), tl.join(b1, b3))  # [N, K / 16, word, half, 2, 2]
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
        tl.store(c_ptrs, (a_s[:, None] * (w_s[None, :] * acc)).to(tl.bfloat16), mask=mask)


@triton.jit
def _split_sum_kernel(p_ptr, c_ptr, as_ptr, ws_ptr, M, N, BLOCK: tl.constexpr, SPLIT: tl.constexpr):
    """bf16 c[m, n] = a_scale[m] w_scale[n] (p[0, m, n] + p[1, m, n] + ...), one program per BLOCK columns of a row."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.load(p_ptr + row * N + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + (s * M + row) * N + offs, mask=mask, other=0.0)
    w_s = tl.load(ws_ptr + offs, mask=mask, other=0.0)
    tl.store(c_ptr + row * N + offs, (tl.load(as_ptr + row) * (w_s * acc)).to(tl.bfloat16), mask=mask)


def lin4_gemm(a: torch.Tensor, a_scale: torch.Tensor, words: torch.Tensor, base: torch.Tensor, w_scale: torch.Tensor,
              cfg: W4Config | None = None) -> torch.Tensor:
    """a [M, K] E4M3 codes with fp32 scales [M]; words int32 [N, K / 8], base uint8 [N, K / 16], w_scale fp32 [N]
    -> bf16 [M, N]."""
    n, k = words.shape[0], a.shape[1]
    assert words.shape == (n, k // 8) and base.shape == (n, k // 16)
    return _gemm(a, a_scale, words, base, w_scale, cfg or TUNED_W4.get((n, k), DEFAULT_W4))


def fp8_gemm(a: torch.Tensor, a_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, cfg: W4Config) -> torch.Tensor:
    """The same with w [N, K] E4M3 codes: CUTLASS's operands and scales, other tiles and summation order."""
    assert w.dtype == torch.float8_e4m3fn and w.shape[1] == a.shape[1] and w.stride(1) == 1
    return _gemm(a, a_scale, w, None, w_scale, cfg)


def _gemm(a, a_scale, w, base, w_scale, cfg: W4Config) -> torch.Tensor:
    (m, k), n = a.shape, w.shape[0]
    assert a.dtype == torch.float8_e4m3fn and a.stride(1) == 1 and k % (cfg.block_k * cfg.split) == 0, (a.dtype, k, cfg)
    assert a_scale.shape == (m,) and w_scale.shape == (n,) and a_scale.dtype == w_scale.dtype == torch.float32
    out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    split = cfg.split > 1
    part = torch.empty(cfg.split, m, n, dtype=torch.float32, device=a.device) if split else out
    tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    _lin4_gemm_kernel[(tiles, cfg.split)](
        a, w, base if base is not None else w, part, a_scale, w_scale, m, n, k // cfg.split, a.stride(0), w.stride(0),
        base.stride(0) if base is not None else 0, n, BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k,
        SPLIT=split, LIN4=base is not None, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    if split:
        _split_sum_kernel[(m, triton.cdiv(n, 1024))](part, out, a_scale, w_scale, m, n, BLOCK=1024, SPLIT=cfg.split,
                                                     num_warps=4)
    return out
