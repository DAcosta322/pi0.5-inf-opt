"""Native W8A8 INT8 Tensor-Core kernels for Ampere (`sm_86`/`sm_87` Jetson AGX Orin) and newer GPUs.

Jetson AGX Orin (`sm_87`) lacks native FP8 tensor cores (leaving W4A16 capped at 42.5 TFLOPS FP16), but its
3rd-generation Ampere Tensor Cores provide 85 dense TOPS of INT8 (`s8 x s8 -> s32`) — 2x its FP16 compute roof.

This module provides:
  - Fused activation quantizers (`int8_token_quant`, `add_rmsnorm_int8`, `gelu_mul_int8`, `layer_norm_int8`)
    matching `quant_formats.act_fake_quant(..., "int8_token")` (`s = max(|x|_inf / 127, 1e-8)`, round-to-nearest-even).
  - Split-K INT8 GEMM (`int8_gemm`) compiling directly to `mma.sync.aligned...s32.s8.s8.s32` with fused
    per-token/per-channel fp32 dequantization, optional bias, tanh-GELU, and in-place residual epilogues.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from pi05_vllm.ops.w4a8 import _gelu_tanh_fp32, _split_sum_kernel

INT8_MAX = 127.0
INT8_MIN_SCALE = 1e-8


class Int8GemmConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    split: int
    num_warps: int
    num_stages: int


# (N, K) -> tuned tiles; updated per architecture by arch_profiles.load_profile_tiles().
TUNED_INT8: dict[tuple[int, int], Int8GemmConfig] = {
    (32768, 2048): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (2048, 16384): Int8GemmConfig(64, 64, 64, 4, 4, 3),
    (16384, 2048): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (2048, 8192): Int8GemmConfig(64, 64, 64, 4, 4, 3),
    (4352, 1152): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (1152, 4352): Int8GemmConfig(64, 64, 64, 2, 4, 3),
    (3456, 1152): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (1152, 1152): Int8GemmConfig(32, 64, 64, 2, 4, 3),
    (2048, 1152): Int8GemmConfig(32, 64, 64, 2, 4, 3),
    (2560, 2048): Int8GemmConfig(64, 64, 64, 2, 4, 3),
    (2048, 2048): Int8GemmConfig(64, 64, 64, 2, 4, 3),
}
TUNED_INT8_SMALL: dict[tuple[int, int], Int8GemmConfig] = {}
TUNED_W4A8_INT8: dict[tuple[int, int], Int8GemmConfig] = {
    (32768, 2048): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (2048, 16384): Int8GemmConfig(64, 64, 128, 4, 4, 3),
    (16384, 2048): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (2048, 8192): Int8GemmConfig(64, 64, 128, 4, 4, 3),
    (4352, 1152): Int8GemmConfig(64, 128, 64, 1, 4, 3),
    (4304, 1152): Int8GemmConfig(64, 128, 64, 1, 4, 3),
}
TUNED_W4A8_INT8_SMALL: dict[tuple[int, int], Int8GemmConfig] = {}
DEFAULT_INT8 = Int8GemmConfig(64, 64, 64, 1, 4, 3)


def int8_configs(n: int, k: int, m: int = 192) -> list[Int8GemmConfig]:
    """Candidate split-K INT8 tile configurations for autotuning."""
    out: list[Int8GemmConfig] = []
    for bm, bn, bk, sp, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (64, 128), (1, 2, 4), (4, 8), (2, 3, 4)):
        if k % (bk * sp):
            continue
        ctas = triton.cdiv(m, bm) * triton.cdiv(n, bn) * sp
        smem = (bm + bn) * bk * ns
        if not 16 <= ctas <= 2048 or smem > 96 * 1024 or bm * bn // (nw * 32) > 256:
            continue
        out.append(Int8GemmConfig(bm, bn, bk, sp, nw, ns))
    return out


def w4a8_int8_configs(n: int, k: int, m: int = 192) -> list[Int8GemmConfig]:
    """Candidate split-K W4A8-INT8 (`int4_g128` x `int8_token`) tile configurations (BLOCK_K divides 128)."""
    out: list[Int8GemmConfig] = []
    for bm, bn, bk, sp, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (64, 128), (1, 2, 4), (4, 8), (2, 3, 4)):
        if k % (bk * sp) or 128 % bk != 0:
            continue
        ctas = triton.cdiv(m, bm) * triton.cdiv(n, bn) * sp
        smem = (bm + bn * 0.5) * bk * ns
        if not 16 <= ctas <= 2048 or smem > 96 * 1024 or bm * bn // (nw * 32) > 256:
            continue
        out.append(Int8GemmConfig(bm, bn, bk, sp, nw, ns))
    return out


# ============================================================================== Fused Per-Token INT8 Quantizers


@triton.jit
def _int8_token_store(y, mask, q_ptrs, s_ptr):
    """Quantize one fp32 row `y` symmetrically into int8 [-127, 127] with fp32 scale `max(|y|_inf / 127, 1e-8)`."""
    amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
    s = tl.maximum(tl.math.div_rn(amax, 127.0), 1e-8)
    q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(tl.math.div_rn(y, s), -127.0), 127.0))
    tl.store(q_ptrs, q.to(tl.int8), mask=mask)
    tl.store(s_ptr, s)


@triton.jit
def _int8_token_quant_kernel(x_ptr, q_ptr, s_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    y = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    _int8_token_store(y, mask, q_ptr + row * N + cols, s_ptr + row)


@triton.jit
def _add_rmsnorm_int8_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    N,
    eps,
    HAS_RES: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    if PDL:
        tl.extra.cuda.gdc_wait()
    s = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        s += tl.load(res_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(res_ptr + row * N + cols, s.to(tl.bfloat16), mask=mask)
    var = tl.sum(s * s, axis=0) / N
    y = (s * tl.extra.cuda.libdevice.rsqrt(var + eps) * w).to(tl.bfloat16).to(tl.float32)
    _int8_token_store(y, mask, q_ptr + row * N + cols, s_ptr + row)


@triton.jit
def _gelu_mul_int8_kernel(gu_ptr, q_ptr, s_ptr, D, BLOCK: tl.constexpr, PDL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    a = tl.load(gu_ptr + row * (2 * D) + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * (2 * D) + D + cols, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (a + 0.044715 * (a * a * a))
    g = 0.5 * a * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    y = (g * u).to(tl.bfloat16).to(tl.float32)
    _int8_token_store(y, mask, q_ptr + row * D + cols, s_ptr + row)


@triton.jit
def _layer_norm_int8_kernel(x_ptr, w_ptr, b_ptr, q_ptr, s_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    c = tl.where(mask, x - mean, 0.0)
    var = tl.sum(c * c, axis=0) / N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (c * tl.extra.cuda.libdevice.rsqrt(var + eps) * w + b).to(tl.bfloat16).to(tl.float32)
    _int8_token_store(y, mask, q_ptr + row * N + cols, s_ptr + row)


def int8_token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, N]` bf16/fp16 activations per token to `(int8 [M, N], fp32 [M])`."""
    assert x.is_contiguous()
    m, n = x.shape
    q = torch.empty(m, n, dtype=torch.int8, device=x.device)
    s = torch.empty(m, dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(n)
    _int8_token_quant_kernel[(m,)](x, q, s, n, BLOCK=block, num_warps=8 if block >= 4096 else 4)
    return q, s


def add_rmsnorm_int8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    w32: torch.Tensor,
    eps: float,
    *,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `add_rmsnorm` + per-token INT8 quantization (`residual`, if given, updated in place)."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and w32.dtype == torch.float32
    m, n = x.shape
    if residual is not None:
        assert residual.is_contiguous() and residual.shape == x.shape and residual.dtype == torch.bfloat16
    q = torch.empty(m, n, dtype=torch.int8, device=x.device)
    s = torch.empty(m, 1, dtype=torch.float32, device=x.device)
    _add_rmsnorm_int8_kernel[(m,)](
        x,
        residual if residual is not None else x,
        w32,
        q,
        s,
        n,
        eps,
        HAS_RES=residual is not None,
        BLOCK=triton.next_power_of_2(n),
        PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return q, s


def gelu_mul_int8(gate_up: torch.Tensor, *, pdl: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GeGLU (`[M, 2D] -> [M, D]`) + per-token INT8 quantization."""
    assert gate_up.is_contiguous() and gate_up.dtype == torch.bfloat16
    m, d2 = gate_up.shape
    d = d2 // 2
    q = torch.empty(m, d, dtype=torch.int8, device=gate_up.device)
    s = torch.empty(m, 1, dtype=torch.float32, device=gate_up.device)
    block = triton.next_power_of_2(d)
    _gelu_mul_int8_kernel[(m,)](
        gate_up,
        q,
        s,
        d,
        BLOCK=block,
        PDL=pdl,
        num_warps=16 if block >= 8192 else 8,
        launch_pdl=pdl,
    )
    return q, s


def layer_norm_int8(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SigLIP LayerNorm + per-token INT8 quantization: `[M, N]` bf16 -> `(int8 [M, N], fp32 [M])`."""
    assert x.is_contiguous()
    m, n = x.shape
    block = triton.next_power_of_2(n)
    q = torch.empty(m, n, dtype=torch.int8, device=x.device)
    s = torch.empty(m, dtype=torch.float32, device=x.device)
    _layer_norm_int8_kernel[(m,)](x, weight, bias, q, s, n, eps, BLOCK=block, num_warps=4 if block <= 2048 else 8)
    return q, s


# ============================================================================== Split-K INT8 Tensor-Core GEMM


@triton.jit
def _int8_gemm_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    as_ptr,
    ws_ptr,
    M,
    N,
    KS,
    stride_am,
    stride_wn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    EVEN_K: tl.constexpr = True,
    HAS_BIAS: tl.constexpr = False,
    ACT: tl.constexpr = 0,
    HAS_RES: tl.constexpr = False,
):
    """W8A8 INT8 Tensor-Core GEMM: `c[M, N] = epilogue(a_scale[m] * w_scale[n] * (a[M, K] @ w[N, K]^T))`."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    offs_m = (pid % num_m) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid // num_m) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    rows_a = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    rows_w = tl.where(offs_n < N, offs_n, 0).to(tl.int64)
    if SPLIT:
        s = tl.program_id(1).to(tl.int64)
        a_ptr += s * KS
        w_ptr += s * KS
        c_ptr += s * M * N
    a_ptrs = a_ptr + rows_a[:, None] * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + rows_w[:, None] * stride_wn + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for kk in range(0, tl.cdiv(KS, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            kmask = offs_k[None, :] < KS - kk * BLOCK_K
            a = tl.load(a_ptrs, mask=kmask, other=0)
            w = tl.load(w_ptrs, mask=kmask, other=0)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    m_mask, n_mask = offs_m < M, offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    c_ptrs = c_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
    acc_f = acc.to(tl.float32)
    if SPLIT:
        tl.store(c_ptrs, acc_f, mask=mask)
    else:
        w_s = tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
        a_s = tl.load(as_ptr + offs_m, mask=m_mask, other=0.0)
        acc_f = a_s[:, None] * (w_s[None, :] * acc_f)
        if HAS_BIAS:
            acc_f += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc_f.to(tl.bfloat16)
        if ACT == 1:
            y = _gelu_tanh_fp32(y.to(tl.float32)).to(tl.bfloat16)
        if HAS_RES:
            r = tl.load(res_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        tl.store(c_ptrs, y, mask=mask)


def int8_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    cfg: Int8GemmConfig | None = None,
    *,
    bias: torch.Tensor | None = None,
    gelu: bool = False,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`a [M, K]` int8 (scale `[M]` fp32) @ `w [N, K]^T` int8 (scale `[N]` fp32) -> `bf16 [M, N]`."""
    (m, k), n = a.shape, w.shape[0]
    if cfg is None:
        cfg = TUNED_INT8_SMALL.get((n, k)) if m <= 256 else None
        if cfg is None:
            cfg = TUNED_INT8.get((n, k), DEFAULT_INT8)
            if m <= 256 and cfg.split == 1:
                if k >= 8192 and k % (cfg.block_k * 4) == 0:
                    cfg = cfg._replace(split=4)
                elif k >= 2048 and k % (64 * 2) == 0:
                    cfg = cfg._replace(block_k=64, split=2)
    assert a.dtype == torch.int8 and w.dtype == torch.int8
    assert a.stride(1) == 1 and w.stride(1) == 1 and w.shape[1] == k
    a_s = a_scale.reshape(-1)
    w_s = w_scale.reshape(-1)
    assert a_s.shape == (m,) and w_s.shape == (n,) and a_s.dtype == w_s.dtype == torch.float32
    split = cfg.split > 1 and (k % (cfg.block_k * cfg.split) == 0)
    sp_n = cfg.split if split else 1
    ks = k // sp_n
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    if residual is not None:
        assert residual.shape == out.shape and residual.stride() == out.stride()
    part = torch.empty(sp_n, m, n, dtype=torch.float32, device=a.device) if split else out
    tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    _int8_gemm_kernel[(tiles, sp_n)](
        a,
        w,
        part,
        bias if bias is not None else out,
        residual if residual is not None else out,
        a_s,
        w_s,
        m,
        n,
        ks,
        a.stride(0),
        w.stride(0),
        n if split else out.stride(0),
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        SPLIT=split,
        EVEN_K=(ks % cfg.block_k == 0),
        HAS_BIAS=(bias is not None) and not split,
        ACT=(1 if gelu else 0) if not split else 0,
        HAS_RES=(residual is not None) and not split,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    if split:
        assert out.is_contiguous()
        _split_sum_kernel[(m, triton.cdiv(n, 1024))](
            part,
            out,
            bias if bias is not None else out,
            residual if residual is not None else out,
            a_s,
            w_s,
            m,
            n,
            BLOCK=1024,
            SPLIT=sp_n,
            SCALE=True,
            HAS_BIAS=bias is not None,
            ACT=1 if gelu else 0,
            HAS_RES=residual is not None,
            num_warps=4,
        )
    return out


# ============================================================================== Split-K W4A8-INT8 Tensor-Core GEMM


@triton.jit
def _w4a8_int8_gemm_kernel(
    a_ptr,
    w_ptr,
    ws_ptr,
    c_ptr,
    bias_ptr,
    res_ptr,
    as_ptr,
    M,
    N,
    KS,
    stride_am,
    stride_wn,
    stride_ws,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    HAS_BIAS: tl.constexpr = False,
    ACT: tl.constexpr = 0,
    HAS_RES: tl.constexpr = False,
):
    """W4A8-INT8 Tensor-Core GEMM (`int4_g128` packed uint8 weights unpacked to int8 x `int8_token` activations).

    Compiles directly to `mma.sync.aligned...s32.s8.s8.s32` across SM87 (Orin 85 TOPS), SM89 (L4/L40S),
    SM110 (Thor), and SM120 (RTX PRO 6000) while cutting DRAM weight traffic in half vs W8A8 INT8.
    Constraint: `128 % BLOCK_K == 0` so each K-step shares a single group-128 weight scale per output row.
    """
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
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in range(0, tl.cdiv(KS, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.int8, bitcast=True)
        w = tl.reshape(tl.join((b << 4) >> 4, b >> 4), (BLOCK_N, BLOCK_K))
        dot_i32 = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
        g_idx = (k0 + step * BLOCK_K) // 128
        sc = tl.load(ws_ptr + rows_w * stride_ws + g_idx)
        acc += dot_i32.to(tl.float32) * sc[None, :]
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K // 2
    m_mask, n_mask = offs_m < M, offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    c_ptrs = c_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
    if SPLIT:
        tl.store(c_ptrs, acc, mask=mask)
    else:
        a_s = tl.load(as_ptr + offs_m, mask=m_mask, other=0.0)
        acc = a_s[:, None] * acc
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc.to(tl.bfloat16)
        if ACT == 1:
            y = _gelu_tanh_fp32(y.to(tl.float32)).to(tl.bfloat16)
        if HAS_RES:
            r = tl.load(res_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        tl.store(c_ptrs, y, mask=mask)


def int4_w4a8_int8_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    packed: torch.Tensor,
    w_scales: torch.Tensor,
    cfg: Int8GemmConfig | None = None,
    *,
    bias: torch.Tensor | None = None,
    gelu: bool = False,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`a [M, K]` int8 (scale `[M]` fp32) @ `packed [N, K/2]` uint8 int4_g128 (scales `[N, K/128]` fp32) -> `bf16 [M, N]`."""
    (m, k), n = a.shape, packed.shape[0]
    if cfg is None:
        cfg = TUNED_W4A8_INT8_SMALL.get((n, k)) if m <= 256 else None
        if cfg is None:
            cfg = TUNED_W4A8_INT8.get((n, k), DEFAULT_INT8)
            if m <= 256 and cfg.split == 1:
                if k >= 8192 and k % (cfg.block_k * 4) == 0:
                    cfg = cfg._replace(split=4)
                elif k >= 2048 and k % (64 * 2) == 0:
                    cfg = cfg._replace(block_k=64, split=2)
    assert a.dtype == torch.int8 and a.stride(1) == 1
    assert packed.dtype == torch.uint8 and packed.shape == (n, k // 2) and packed.stride(1) == 1
    assert w_scales.dtype == torch.float32 and w_scales.shape == (n, k // 128) and w_scales.stride(1) == 1
    assert 128 % cfg.block_k == 0, cfg
    a_s = a_scale.reshape(-1)
    assert a_s.shape == (m,) and a_s.dtype == torch.float32
    split = cfg.split > 1 and (k % (cfg.block_k * cfg.split) == 0)
    sp_n = cfg.split if split else 1
    ks = k // sp_n
    assert ks % cfg.block_k == 0, (k, cfg)
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    if residual is not None:
        assert residual.shape == out.shape and residual.stride() == out.stride()
    part = torch.empty(sp_n, m, n, dtype=torch.float32, device=a.device) if split else out
    tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    _w4a8_int8_gemm_kernel[(tiles, sp_n)](
        a,
        packed,
        w_scales,
        part,
        bias if bias is not None else out,
        residual if residual is not None else out,
        a_s,
        m,
        n,
        ks,
        a.stride(0),
        packed.stride(0),
        w_scales.stride(0),
        n if split else out.stride(0),
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        SPLIT=split,
        HAS_BIAS=(bias is not None) and not split,
        ACT=(1 if gelu else 0) if not split else 0,
        HAS_RES=(residual is not None) and not split,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    if split:
        assert out.is_contiguous()
        _split_sum_kernel[(m, triton.cdiv(n, 1024))](
            part,
            out,
            bias if bias is not None else out,
            residual if residual is not None else out,
            a_s,
            a_s,
            m,
            n,
            BLOCK=1024,
            SPLIT=sp_n,
            SCALE=True,
            HAS_BIAS=bias is not None,
            ACT=1 if gelu else 0,
            HAS_RES=residual is not None,
            A_ONLY_SCALE=True,
            num_warps=4,
        )
    return out
