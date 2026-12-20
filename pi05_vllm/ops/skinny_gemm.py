"""Weight-streaming GEMM for the action expert: C[M, N] = A[M, K] @ W[N, K]^T with M <= 16.

At M = 15 the expert's linears are pure weight reads (34.6 MB per layer). The kernel tiles N into many
CTAs and optionally splits K; split-K partials are reduced inside the same kernel by the last CTA of each
N tile (a per-tile arrival counter, reset by that CTA, so it is CUDA-graph safe). The partial sums are
added in a fixed order: results are deterministic.

Options (constexpr):
  GELU_MUL  W = [gate; up] (2N rows): C = gelu_tanh(A @ gate^T) * (A @ up^T), rounded exactly like vLLM's
            GeluAndMul("tanh") applied to the bf16 GEMM output (one kernel and no [M, 2N] round trip).
  PDL       programmatic dependent launch: the kernel lets the next kernel launch at once and waits for
            the previous one (griddepcontrol) only before touching activations, so launch latency overlaps.
  PREFETCH  with PDL, before waiting: one bulk L2 prefetch of the CTA's (contiguous) weight rows, so the
            DRAM fetch overlaps the previous kernel too.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class SkinnyConfig(NamedTuple):
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int


@triton.jit
def _prefetch_l2(base_ptr, nbytes, NCHUNK: tl.constexpr):
    """Bulk-prefetch [base, base + nbytes) into L2 (nbytes a multiple of 16 * NCHUNK), one chunk per lane."""
    chunk = nbytes // NCHUNK
    addr = base_ptr.to(tl.pointer_type(tl.int8)) + tl.arange(0, NCHUNK).to(tl.int64) * chunk
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2; // dummy $0",
        "=r,l,r",
        [addr, tl.full([NCHUNK], 0, tl.int32) + chunk],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _gelu_tanh_bf16(g):
    """vLLM gelu_tanh_kernel on a bf16-valued fp32 tensor: fp32 math, result rounded to bf16."""
    inner = 0.7978845608028654 * (g + 0.044715 * (g * g * g))
    return (0.5 * g * (1.0 + tl.extra.cuda.libdevice.tanh(inner))).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _skinny_gemm_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    ws_ptr,
    lock_ptr,
    M,
    N,
    K,
    stride_am,
    stride_wn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GELU_MUL: tl.constexpr = False,
    PDL: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
    NCHUNK: tl.constexpr = 128,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    k_chunk = K // SPLIT_K
    k0 = pid_k * k_chunk
    if PREFETCH:  # SPLIT_K == 1 and contiguous W: this CTA's rows are one contiguous block
        _prefetch_l2(w_ptr + pid_n * BLOCK_N * stride_wn, BLOCK_N * K * 2, NCHUNK)
        if GELU_MUL:
            _prefetch_l2(w_ptr + (N + pid_n * BLOCK_N) * stride_wn, BLOCK_N * K * 2, NCHUNK)
    if PDL:
        tl.extra.cuda.gdc_wait()  # everything below may read the previous kernel's outputs
    m_mask = offs_m[:, None] < M
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if GELU_MUL:
        u_ptrs = w_ptrs + N * stride_wn
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, k_chunk, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc = tl.dot(a, tl.trans(w), acc)
        if GELU_MUL:
            u = tl.load(u_ptrs, eviction_policy="evict_first")
            acc_u = tl.dot(a, tl.trans(u), acc_u)
            u_ptrs += BLOCK_K
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    if GELU_MUL:  # out = bf16(bf16(gelu(bf16(gate))) * bf16(up)), as GeluAndMul on the bf16 GEMM output
        g = acc.to(tl.bfloat16).to(tl.float32)
        up = acc_u.to(tl.bfloat16).to(tl.float32)
        tl.store(c_ptrs, (_gelu_tanh_bf16(g) * up).to(c_ptr.dtype.element_ty), mask=m_mask)
    elif SPLIT_K == 1:
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = offs_m[:, None] * N + offs_n[None, :]
        tl.store(ws_ptr + pid_k * BLOCK_M * N + tile, acc)
        count = tl.atomic_add(lock_ptr + pid_n, 1, sem="acq_rel")
        if count == SPLIT_K - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in range(SPLIT_K):
                total += tl.load(ws_ptr + s * BLOCK_M * N + tile, cache_modifier=".cg")
            tl.store(c_ptrs, total.to(c_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(lock_ptr + pid_n, 0)


_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _workspace(device: torch.device, n: int, cfg: SkinnyConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Persistent (graph-safe) split-K workspace and arrival counters, shared by same-shape calls."""
    key = (device, n, cfg.block_n, cfg.split_k)
    if key not in _WORKSPACES:
        ws = torch.empty(cfg.split_k * 16 * n, dtype=torch.float32, device=device)
        locks = torch.zeros(triton.cdiv(n, cfg.block_n), dtype=torch.int32, device=device)
        _WORKSPACES[key] = (ws, locks)
    return _WORKSPACES[key]


def prepare_workspace(device: torch.device, n: int, cfg: SkinnyConfig) -> None:
    """Allocate the workspace before CUDA-graph capture (allocation inside capture is not allowed)."""
    if cfg.split_k > 1:
        _workspace(device, n, cfg)


def skinny_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    cfg: SkinnyConfig,
    out: torch.Tensor | None = None,
    *,
    gelu_mul: bool = False,
    pdl: bool = False,
    prefetch: bool = False,
    block_m: int = 16,
) -> torch.Tensor:
    """a [M <= block_m, K] @ w[N, K]^T; gelu_mul: w = [gate; up] (2N rows) -> gelu_tanh(gate) * up [M, N]. Every CTA
    reads all M rows, so the weights are streamed once whatever M (block_m: a power of two; split-K needs 16)."""
    m, k = a.shape
    n = w.shape[0] // 2 if gelu_mul else w.shape[0]
    assert m <= block_m and w.shape[1] == k and a.stride(1) == 1 and w.stride(1) == 1
    assert n % cfg.block_n == 0 and k % (cfg.split_k * cfg.block_k) == 0, (n, k, cfg)
    assert block_m == 16 or cfg.split_k == 1, "the split-K workspace holds 16 rows"
    assert not (gelu_mul and cfg.split_k > 1), "gelu_mul needs split_k == 1"
    prefetch = prefetch and pdl and cfg.split_k == 1 and w.is_contiguous() and (cfg.block_n * k * 2) % (16 * 128) == 0
    if out is None:
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    if cfg.split_k > 1:
        ws, locks = _workspace(a.device, n, cfg)
    else:
        ws, locks = out, out  # unused
    grid = (n // cfg.block_n, cfg.split_k)
    _skinny_gemm_kernel[grid](
        a,
        w,
        out,
        ws,
        locks,
        m,
        n,
        k,
        a.stride(0),
        w.stride(0),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        SPLIT_K=cfg.split_k,
        GELU_MUL=gelu_mul,
        PDL=pdl,
        PREFETCH=prefetch,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        launch_pdl=pdl,
    )
    return out


def skinny_gemm_configs(
    n: int, k: int, coarse: bool = False, around: SkinnyConfig | None = None
) -> list[SkinnyConfig]:
    """Candidate configs: coarse = tile/split sweep at (4 warps, 4 stages); around = warps/stages of one tile."""
    if around is not None:
        space = itertools.product(
            (around.block_n,), (around.block_k,), (around.split_k,), (2, 4, 8), (2, 3, 4, 5, 6, 8)
        )
    elif coarse:
        space = itertools.product((16, 32, 64, 128), (64, 128, 256, 512), (1, 2, 4, 8, 16), (4,), (4,))
    else:
        space = itertools.product((16, 32, 64, 128), (64, 128, 256), (1, 2, 4, 8), (4, 8), (3, 4, 6))
    out = []
    for bn, bk, sk, nw, ns in space:
        if n % bn or k % (sk * bk):
            continue
        ctas = (n // bn) * sk
        smem = ns * (bn + 16) * bk * 2
        if not 32 <= ctas <= 8192 or smem > 96 * 1024:
            continue
        out.append(SkinnyConfig(bn, bk, sk, nw, ns))
    return out


# Best configs on RTX PRO 6000 Blackwell (SM120) at M = 15 from bench/microbench_gemm.py (L2-busting weights):
# all 16-column tiles without split-K (many small CTAs keep enough weight bytes in flight).
TUNED: dict[tuple[int, int], SkinnyConfig] = {
    (2560, 1024): SkinnyConfig(16, 128, 1, 4, 5),  # expert qkv_proj      5.1 us vs cuBLAS 7.9 us
    (1024, 2048): SkinnyConfig(16, 256, 1, 4, 4),  # expert o_proj        5.1 us vs cuBLAS 13.6 us
    (8192, 1024): SkinnyConfig(16, 64, 1, 4, 4),  # expert gate_up_proj 12.4 us vs cuBLAS 13.2 us
    (1024, 4096): SkinnyConfig(16, 256, 1, 4, 5),  # expert down_proj     8.1 us vs cuBLAS 9.5 us
}


# Fused gate_up + GeluAndMul (out N = 4096 from 8192 weight rows, K = 1024), bench/microbench_step.py --tune-gelu:
# 12.7 us, vs 12.5 us for the unfused gate_up GEMM alone plus a separate GeluAndMul kernel.
TUNED_GELU: dict[tuple[int, int], SkinnyConfig] = {
    (4096, 1024): SkinnyConfig(32, 64, 1, 4, 5),
}


# 17-256 rows (a parallel-in-time expert pass: R timesteps x 15 rows), by the row tile BLOCK_M that holds them. The
# [BLOCK_M, block_k] activation tile bounds block_k * num_stages by shared memory. None: cuBLAS. Untuned starting
# points: bench/parallel_denoise.py sweeps ROWS_SWEEP inside the real pass.
TUNED_ROWS: dict[int, dict[tuple[int, int, bool], SkinnyConfig | None]] = {
    128: {
        (2560, 1024, False): SkinnyConfig(32, 64, 1, 4, 4),
        (1024, 2048, False): SkinnyConfig(16, 64, 1, 4, 4),
        (4096, 1024, True): SkinnyConfig(32, 64, 1, 4, 4),
        (1024, 4096, False): SkinnyConfig(16, 64, 1, 4, 4),
    },
    # 129-256 rows: cuBLAS. With the Triton tiles that were here (16, 32, 1, 4, 4), a 150-row expert pass took 2.28 ms
    # against 1.56 ms at 120 rows (job 1347, untuned); cuBLAS runs the four GEMMs in about 56 us per layer at 160 rows.
    256: {
        (2560, 1024, False): None,
        (1024, 2048, False): None,
        (4096, 1024, True): None,
        (1024, 4096, False): None,
    },
}
ROWS_SWEEP: dict[int, tuple[SkinnyConfig | None, ...]] = {
    128: (None, SkinnyConfig(16, 64, 1, 4, 4), SkinnyConfig(16, 128, 1, 4, 2), SkinnyConfig(32, 64, 1, 4, 4),
          SkinnyConfig(32, 128, 1, 4, 2), SkinnyConfig(32, 64, 1, 8, 4), SkinnyConfig(64, 64, 1, 8, 4),
          SkinnyConfig(16, 32, 1, 4, 5)),
    256: (None, SkinnyConfig(16, 32, 1, 4, 4), SkinnyConfig(16, 64, 1, 4, 2), SkinnyConfig(16, 32, 1, 8, 4),
          SkinnyConfig(32, 32, 1, 8, 4), SkinnyConfig(32, 64, 1, 8, 2)),
}


def linear_rows(x: torch.Tensor, w: torch.Tensor, *, gelu_mul: bool = False, pdl: bool = False,
                prefetch: bool = False) -> torch.Tensor:
    """x @ w.T (gelu_mul: GeluAndMul of it) for x with 17-256 bf16 rows, streaming w once."""
    n, k = w.shape[0] // 2 if gelu_mul else w.shape[0], w.shape[1]
    block_m = 128 if x.shape[0] <= 128 else 256
    cfg = TUNED_ROWS[block_m].get((n, k, gelu_mul))
    if cfg is None:
        from pi05_vllm.ops.prefix_kernels import gelu_mul as geglu

        y = torch.nn.functional.linear(x, w)
        return geglu(y, pdl=pdl) if gelu_mul else y
    return skinny_gemm(x, w, cfg, gelu_mul=gelu_mul, pdl=pdl, prefetch=prefetch, block_m=block_m)


def config_for(n: int, k: int) -> SkinnyConfig | None:
    if (n, k) in TUNED:
        return TUNED[(n, k)]
    for bk in (256, 128, 64):
        if n % 16 == 0 and k % bk == 0:
            return SkinnyConfig(16, bk, 1, 4, 4)
    return None


def linear_m16(x: torch.Tensor, w: torch.Tensor, *, pdl: bool = False, prefetch: bool = False) -> torch.Tensor:
    """x @ w.T for x with <= 16 rows (bf16), via the tuned skinny kernel; F.linear otherwise."""
    cfg = config_for(w.shape[0], w.shape[1]) if x.shape[0] <= 16 and x.dtype == w.dtype == torch.bfloat16 else None
    if cfg is None:
        return torch.nn.functional.linear(x, w)
    return skinny_gemm(x, w, cfg, pdl=pdl, prefetch=prefetch)


def gelu_and_mul_m16(x: torch.Tensor, w_gate_up: torch.Tensor, *, pdl: bool = False, prefetch: bool = False):
    """GeluAndMul("tanh")(x @ w_gate_up.T) in one skinny kernel (x: <= 16 bf16 rows), or None if unsupported."""
    n, k = w_gate_up.shape[0] // 2, w_gate_up.shape[1]
    if x.shape[0] > 16 or x.dtype != torch.bfloat16 or w_gate_up.dtype != torch.bfloat16:
        return None
    cfg = TUNED_GELU.get((n, k))
    if cfg is None:
        base = config_for(n, k)
        if base is None:
            return None
        cfg = base._replace(split_k=1)
    return skinny_gemm(x, w_gate_up, cfg, gelu_mul=True, pdl=pdl, prefetch=prefetch)


# ------------------------------------------------------------------------------------------------ fused variants
# The expert's adaRMS norms, gated residuals and RoPE moved into its GEMMs (Phase 2): 8 -> 5 kernels per layer, with
# the rounding points of the unfused path (ops/fused_adarms.py, ops/rope_stash.py):
#   NORM_IN    the input is the residual stream h (bf16); a pre-pass sums h^2 over K, then each A tile becomes
#              x = bf16((h * rsqrt(mean(h^2) + eps)) * (1 + scale) + shift) before the dot (scale, shift: [K]).
#              Only the order of the h^2 sum differs from gated_res_adarms (ulp-level changes of the rsqrt).
#   GATED_RES  out = bf16(res + fp32(bf16(acc)) * gate) (gate: [N]); out may alias res (tile-local).
#   QKV_ROPE   the qkv projection with rows permuted by qkv_rope_permutation(): each 16-row tile of a q or k head
#              holds 8 rotate-half pairs, so the epilogue applies fp32 RoPE (as rope_stash) and writes rotated q to
#              q_out [M, Hq * D] and rotated k and raw v to the layer's stash rows slot_offset + m.
#   WFMT       weight storage (Phase 5): 0 bf16; 1 E4M3 with one fp32 scale per row; 2 int4 two per byte (element 2i
#              in the low nibble) with one fp32 scale per 128 inputs. Tiles are decoded as bf16(fp32(code) * scale),
#              the value quant_formats.decode gives the fake-quantised weights, so with the same tiles the output is
#              bit-identical to the bf16 kernel on those weights.
# SPLIT_K is 1 (the norm needs all of K in one CTA; split-K partial sums would round before the epilogue).


@triton.jit
def _wload(ptrs, ws_ptr, rows, k0, stride_ws, ws_row, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
           WFMT: tl.constexpr, OUT_DT: tl.constexpr):
    """One [BLOCK_N, BLOCK_K] weight tile in the activations' dtype OUT_DT (bf16) from storage format WFMT."""
    if WFMT == 0:
        return tl.load(ptrs, eviction_policy="evict_first")
    elif WFMT == 1:
        w = tl.load(ptrs, eviction_policy="evict_first").to(tl.float32)
        return (w * ws_row[:, None]).to(OUT_DT)
    else:
        b = tl.load(ptrs, eviction_policy="evict_first").to(tl.int8, bitcast=True)
        q = tl.reshape(tl.join((b << 4) >> 4, b >> 4), (BLOCK_N, BLOCK_K)).to(tl.float32)
        if BLOCK_K <= 128:
            sc = tl.load(ws_ptr + rows * stride_ws + k0 // 128)
            return (q * sc[:, None]).to(OUT_DT)
        else:
            G: tl.constexpr = BLOCK_K // 128
            sc = tl.load(ws_ptr + rows[:, None] * stride_ws + k0 // 128 + tl.arange(0, G)[None, :])
            return tl.reshape(tl.reshape(q, (BLOCK_N, G, 128)) * sc[:, :, None], (BLOCK_N, BLOCK_K)).to(OUT_DT)


@triton.jit
def _skinny_fused_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    scale_ptr,
    shift_ptr,
    gate_ptr,
    res_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    slot_off_ptr,
    kv_ptr,
    ws_ptr,
    M,
    N,
    K,
    stride_am,
    stride_wn,
    stride_cm,
    stride_rm,
    kv_stride,
    max_pos,
    num_slots,
    stride_ws,
    w_row_bytes,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WFMT: tl.constexpr = 0,
    NORM_IN: tl.constexpr = False,
    GATED_RES: tl.constexpr = False,
    QKV_ROPE: tl.constexpr = False,
    NUM_Q_HEADS: tl.constexpr = 8,
    HEAD_DIM: tl.constexpr = 256,
    GELU_MUL: tl.constexpr = False,
    PDL: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
    NCHUNK: tl.constexpr = 128,
):
    pid_n = tl.program_id(0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if PREFETCH:
        _prefetch_l2(w_ptr + pid_n * BLOCK_N * stride_wn, BLOCK_N * w_row_bytes, NCHUNK)
        if GELU_MUL:
            _prefetch_l2(w_ptr + (N + pid_n * BLOCK_N) * stride_wn, BLOCK_N * w_row_bytes, NCHUNK)
    if GATED_RES:  # a row of the constant adaRMS table: safe to read before the previous kernel ends
        g = tl.load(gate_ptr + offs_n).to(tl.float32)
    ws_row = None
    ws_row_u = None
    if WFMT == 1:  # per-row weight scales: constant, read before the previous kernel ends
        ws_row = tl.load(ws_ptr + offs_n)
        if GELU_MUL:
            ws_row_u = tl.load(ws_ptr + N + offs_n)
    if PDL:
        tl.extra.cuda.gdc_wait()
    m_mask = offs_m[:, None] < M
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    if NORM_IN:
        ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            hf = tl.load(a_ptrs + k0, mask=m_mask, other=0.0).to(tl.float32)
            ss += tl.sum(hf * hf, axis=1)
        inv = 1.0 / tl.sqrt(ss / K + eps)
    KW: tl.constexpr = BLOCK_K // 2 if WFMT == 2 else BLOCK_K  # stored columns per K tile
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + tl.arange(0, KW)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if GELU_MUL:
        u_ptrs = w_ptrs + N * stride_wn
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        if NORM_IN:
            sc = tl.load(scale_ptr + k0 + offs_k).to(tl.float32)
            sh = tl.load(shift_ptr + k0 + offs_k).to(tl.float32)
            a = ((a.to(tl.float32) * inv[:, None]) * (1.0 + sc[None, :]) + sh[None, :]).to(a_ptr.dtype.element_ty)
        w = _wload(w_ptrs, ws_ptr, offs_n, k0, stride_ws, ws_row, BLOCK_N, BLOCK_K, WFMT, a_ptr.dtype.element_ty)
        acc = tl.dot(a, tl.trans(w), acc)
        if GELU_MUL:
            u = _wload(u_ptrs, ws_ptr, offs_n + N, k0, stride_ws, ws_row_u, BLOCK_N, BLOCK_K, WFMT,
                       a_ptr.dtype.element_ty)
            acc_u = tl.dot(a, tl.trans(u), acc_u)
            u_ptrs += KW
        a_ptrs += BLOCK_K
        w_ptrs += KW
    if GELU_MUL:  # as GeluAndMul on the bf16 GEMM outputs
        gg = acc.to(tl.bfloat16).to(tl.float32)
        up = acc_u.to(tl.bfloat16).to(tl.float32)
        out = (_gelu_tanh_bf16(gg) * up).to(c_ptr.dtype.element_ty)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], out, mask=m_mask)
    elif GATED_RES:
        y = acc.to(c_ptr.dtype.element_ty).to(tl.float32)  # the bf16 GEMM output
        r = tl.load(res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], mask=m_mask, other=0.0).to(tl.float32)
        r = r + y * g[None, :]
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], r.to(c_ptr.dtype.element_ty), mask=m_mask)
    elif QKV_ROPE:
        HALF: tl.constexpr = HEAD_DIM // 2
        PAIRS: tl.constexpr = BLOCK_N // 2
        TILES: tl.constexpr = HALF // PAIRS  # tiles per head
        xb = acc.to(c_ptr.dtype.element_ty)  # rope_stash reads the bf16 projection
        slot = offs_m
        if slot_off_ptr is not None:
            slot = offs_m + tl.load(slot_off_ptr).to(tl.int32)
        ok = (offs_m < M) & (slot < num_slots)
        kv_rows = kv_ptr + slot.to(tl.int64)[:, None] * kv_stride
        if pid_n < (NUM_Q_HEADS + 1) * TILES:
            pos = tl.load(pos_ptr + offs_m, mask=offs_m < M, other=0).to(tl.int32)
            pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
            d = (pid_n % TILES) * PAIRS + tl.arange(0, PAIRS)
            cs = tl.load(cos_ptr + pos[:, None] * HALF + d[None, :])
            sn = tl.load(sin_ptr + pos[:, None] * HALF + d[None, :])
            x1, x2 = tl.split(tl.reshape(xb.to(tl.float32), (BLOCK_M, PAIRS, 2)))
            o1 = (x1 * cs - x2 * sn).to(c_ptr.dtype.element_ty)
            o2 = (x2 * cs + x1 * sn).to(c_ptr.dtype.element_ty)
            if pid_n < NUM_Q_HEADS * TILES:
                q_rows = c_ptr + offs_m[:, None] * stride_cm + (pid_n // TILES) * HEAD_DIM
                tl.store(q_rows + d[None, :], o1, mask=m_mask)
                tl.store(q_rows + HALF + d[None, :], o2, mask=m_mask)
            else:
                tl.store(kv_rows + d[None, :], o1, mask=ok[:, None])
                tl.store(kv_rows + HALF + d[None, :], o2, mask=ok[:, None])
        else:
            c = offs_n - (NUM_Q_HEADS + 1) * HEAD_DIM
            tl.store(kv_rows + HEAD_DIM + c[None, :], xb, mask=ok[:, None])
    else:
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], acc.to(c_ptr.dtype.element_ty), mask=m_mask)


def qkv_rope_permutation(num_q_heads: int, head_dim: int, block_n: int = 16) -> torch.Tensor:
    """Row order for the QKV_ROPE weight copy: within each q head and the k head, tile j (block_n rows) interleaves
    rotate-half pairs (j * block_n / 2 + p, head_dim / 2 + j * block_n / 2 + p); v rows keep their order."""
    half, pairs = head_dim // 2, block_n // 2
    within = []
    for j in range(half // pairs):
        for p in range(pairs):
            within += [j * pairs + p, half + j * pairs + p]
    perm = [h * head_dim + i for h in range(num_q_heads + 1) for i in within]
    perm += list(range((num_q_heads + 1) * head_dim, (num_q_heads + 2) * head_dim))
    return torch.tensor(perm, dtype=torch.long)


def skinny_fused(
    a: torch.Tensor,
    w: torch.Tensor,
    cfg: SkinnyConfig,
    *,
    norm: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    gate: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    rope: dict | None = None,
    out: torch.Tensor | None = None,
    gelu_mul: bool = False,
    pdl: bool = False,
    prefetch: bool = False,
) -> torch.Tensor:
    """a [M <= 16, K] @ w[N, K]^T with the fused options above; w is a bf16 tensor or a packed weight with .data,
    .scales, .wfmt and .k (ops/quant_linear.SkinnyWeight: WFMT 1 or 2).

    norm = (scale [K], shift [K], eps): a is the residual stream; gate [N] + residual [M, N]: gated residual epilogue
    (out may be residual); rope = dict(positions, cos, sin, slot_offset, kv, num_q_heads, head_dim) with w permuted by
    qkv_rope_permutation: returns rotated q [M, Hq * D] and writes k/v rows of kv [num_slots, 2 * D]."""
    if isinstance(w, torch.Tensor):
        wdata, wscales, wfmt, k_w = w, None, 0, w.shape[1]
    else:
        wdata, wscales, wfmt, k_w = w.data, w.scales, w.wfmt, w.k
    m, k = a.shape
    n = wdata.shape[0] // 2 if gelu_mul else wdata.shape[0]
    assert m <= 16 and k_w == k and a.stride(1) == 1 and wdata.stride(1) == 1
    assert n % cfg.block_n == 0 and k % cfg.block_k == 0 and cfg.split_k == 1, (n, k, cfg)
    if wfmt == 2:
        assert (cfg.block_k <= 128 and 128 % cfg.block_k == 0) or cfg.block_k % 128 == 0, cfg
    if wfmt:
        assert wscales is not None and wscales.dtype == torch.float32 and wscales.stride(-1) == 1
    assert sum(x is not None for x in (gate, rope)) + gelu_mul <= 1
    assert (gate is None) == (residual is None)
    dummy = a
    scale, shift, eps = norm if norm is not None else (dummy, dummy, 0.0)
    if norm is not None:
        assert scale.shape == shift.shape == (k,) and scale.is_contiguous() and shift.is_contiguous()
    if residual is not None:
        assert residual.shape == (m, n) and residual.stride(1) == 1 and gate.shape == (n,) and gate.is_contiguous()
    nq = hd = 1
    pos = cos = sin = slot_off = kv = dummy
    if rope is not None:
        nq, hd = rope["num_q_heads"], rope["head_dim"]
        assert cfg.block_n == 16 and n == (nq + 2) * hd and (hd // 2) % (cfg.block_n // 2) == 0
        pos, cos, sin, kv = rope["positions"], rope["cos"], rope["sin"], rope["kv"]
        slot_off = rope.get("slot_offset")
        assert kv.shape[-1] == 2 * hd and kv.stride(-1) == 1 and kv.dtype == a.dtype
        assert cos.is_contiguous() and sin.is_contiguous() and cos.shape[1] == hd // 2
        if out is None:
            out = torch.empty(m, nq * hd, dtype=a.dtype, device=a.device)
    w_row_bytes = wdata.stride(0) * wdata.element_size()
    prefetch = prefetch and pdl and wdata.is_contiguous() and (cfg.block_n * w_row_bytes) % (16 * 128) == 0
    if out is None:
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    _skinny_fused_kernel[(n // cfg.block_n,)](
        a,
        wdata,
        out,
        scale,
        shift,
        gate if gate is not None else dummy,
        residual if residual is not None else dummy,
        pos,
        cos,
        sin,
        slot_off,
        kv,
        wscales if wscales is not None else dummy,
        m,
        n,
        k,
        a.stride(0),
        wdata.stride(0),
        out.stride(0),
        residual.stride(0) if residual is not None else 0,
        kv.stride(0) if rope is not None else 0,
        cos.shape[0] if rope is not None else 1,
        kv.shape[0] if rope is not None else 0,
        wscales.stride(0) if wfmt == 2 else 0,
        w_row_bytes,
        float(eps),
        BLOCK_M=16,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        WFMT=wfmt,
        NORM_IN=norm is not None,
        GATED_RES=gate is not None,
        QKV_ROPE=rope is not None,
        NUM_Q_HEADS=nq,
        HEAD_DIM=hd,
        GELU_MUL=gelu_mul,
        PDL=pdl,
        PREFETCH=prefetch,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        launch_pdl=pdl,
    )
    return out


def fused_config(n: int, k: int, gelu_mul: bool = False) -> SkinnyConfig:
    """The tuned config of the unfused kernel for the same weight (same tiles: same dot order), split-K off."""
    cfg = (TUNED_GELU.get((n, k)) if gelu_mul else None) or config_for(n, k)
    if cfg is None:
        raise ValueError(f"no skinny config for N={n} K={k}")
    return cfg._replace(split_k=1)


# ------------------------------------------------------------------------------------------ split-K, preloaded weights
# The expert step is bound by its chain of dependent kernels, not by DRAM: in job 1350 a layer took 41 us on the main
# stream while the side stream needed 20 us to prefetch its weights. Each skinny kernel above loops over K inside 64-256
# CTAs after waiting for the previous kernel. This one splits K so that every CTA reads one BLOCK_K tile (PRELOAD: the
# weight tile is loaded before griddepcontrol.wait, overlapping the previous kernel), then the last CTA of each N tile
# adds the fp32 partials in a fixed order (deterministic) and applies the GELU_MUL epilogue. Weights in any WFMT.


@triton.jit
def _rope_qkv_store(acc, offs_m, offs_n, pid_n, M, q_ptr, stride_qm, pos_ptr, cos_ptr, sin_ptr, slot_off_ptr, kv_ptr,
                    kv_stride, max_pos, num_slots, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    NUM_Q_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    """The QKV_ROPE epilogue of _skinny_fused_kernel for a [BLOCK_M, BLOCK_N] tile of the qkv projection with rows
    permuted by qkv_rope_permutation() (rotate-half pairs (d, D/2 + d) in adjacent columns, for any BLOCK_N dividing
    D): rope_stash's fp32 RoPE of the bf16 projection; rotated q to q_ptr [M, Hq * D], rotated k and raw v to the
    stash rows slot_offset + m (kv_ptr [num_slots, 2 * D])."""
    HALF: tl.constexpr = HEAD_DIM // 2
    PAIRS: tl.constexpr = BLOCK_N // 2
    TILES: tl.constexpr = HALF // PAIRS  # tiles per head
    m_mask = offs_m[:, None] < M
    xb = acc.to(q_ptr.dtype.element_ty)  # rope_stash reads the bf16 projection
    slot = offs_m
    if slot_off_ptr is not None:
        slot = offs_m + tl.load(slot_off_ptr).to(tl.int32)
    ok = (offs_m < M) & (slot < num_slots)
    kv_rows = kv_ptr + slot.to(tl.int64)[:, None] * kv_stride
    if pid_n < (NUM_Q_HEADS + 1) * TILES:
        pos = tl.load(pos_ptr + offs_m, mask=offs_m < M, other=0).to(tl.int32)
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
        d = (pid_n % TILES) * PAIRS + tl.arange(0, PAIRS)
        cs = tl.load(cos_ptr + pos[:, None] * HALF + d[None, :])
        sn = tl.load(sin_ptr + pos[:, None] * HALF + d[None, :])
        x1, x2 = tl.split(tl.reshape(xb.to(tl.float32), (BLOCK_M, PAIRS, 2)))
        o1 = (x1 * cs - x2 * sn).to(q_ptr.dtype.element_ty)
        o2 = (x2 * cs + x1 * sn).to(q_ptr.dtype.element_ty)
        if pid_n < NUM_Q_HEADS * TILES:
            q_rows = q_ptr + offs_m[:, None] * stride_qm + (pid_n // TILES) * HEAD_DIM
            tl.store(q_rows + d[None, :], o1, mask=m_mask)
            tl.store(q_rows + HALF + d[None, :], o2, mask=m_mask)
        else:
            tl.store(kv_rows + d[None, :], o1, mask=ok[:, None])
            tl.store(kv_rows + HALF + d[None, :], o2, mask=ok[:, None])
    else:
        c = offs_n - (NUM_Q_HEADS + 1) * HEAD_DIM
        tl.store(kv_rows + HEAD_DIM + c[None, :], xb, mask=ok[:, None])


@triton.jit
def _skinny_splitk_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    wsc_ptr,
    ws_ptr,
    lock_ptr,
    M,
    N,
    K,
    stride_am,
    stride_wn,
    stride_cm,
    stride_wsc,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    WFMT: tl.constexpr = 0,
    GELU_MUL: tl.constexpr = False,
    PDL: tl.constexpr = False,
    PRELOAD: tl.constexpr = False,
    pos_ptr=None,
    cos_ptr=None,
    sin_ptr=None,
    slot_off_ptr=None,
    kv_ptr=None,
    kv_stride=0,
    max_pos=1,
    num_slots=0,
    ROPE: tl.constexpr = False,
    NUM_Q_HEADS: tl.constexpr = 8,
    HEAD_DIM: tl.constexpr = 256,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)  # row tile: one in a decode step, several in a parallel-in-time pass
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    k_chunk = K // SPLIT_K
    k_begin = pid_k * k_chunk
    KW: tl.constexpr = BLOCK_K // 2 if WFMT == 2 else BLOCK_K  # stored columns per K tile
    kw_begin = k_begin // 2 if WFMT == 2 else k_begin
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (kw_begin + tl.arange(0, KW))[None, :]
    u_ptrs = w_ptrs + N * stride_wn
    ws_row = None
    ws_row_u = None
    if WFMT == 1:  # per-row weight scales: constant
        ws_row = tl.load(wsc_ptr + offs_n)
        if GELU_MUL:
            ws_row_u = tl.load(wsc_ptr + N + offs_n)
    dt = a_ptr.dtype.element_ty
    if PRELOAD:  # k_chunk == BLOCK_K: the CTA's whole weight slice, before waiting for the previous kernel
        w = _wload(w_ptrs, wsc_ptr, offs_n, k_begin, stride_wsc, ws_row, BLOCK_N, BLOCK_K, WFMT, dt)
        if GELU_MUL:
            u = _wload(u_ptrs, wsc_ptr, offs_n + N, k_begin, stride_wsc, ws_row_u, BLOCK_N, BLOCK_K, WFMT, dt)
    if PDL:
        tl.extra.cuda.gdc_wait()  # everything below may read the previous kernel's outputs
    m_mask = offs_m[:, None] < M
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_begin + offs_k)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if PRELOAD:
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
        if GELU_MUL:
            acc_u = tl.dot(a, tl.trans(u), acc_u)
    else:
        for kk in range(k_begin, k_begin + k_chunk, BLOCK_K):
            a = tl.load(a_ptrs, mask=m_mask, other=0.0)
            w = _wload(w_ptrs, wsc_ptr, offs_n, kk, stride_wsc, ws_row, BLOCK_N, BLOCK_K, WFMT, dt)
            acc = tl.dot(a, tl.trans(w), acc)
            if GELU_MUL:
                u = _wload(u_ptrs, wsc_ptr, offs_n + N, kk, stride_wsc, ws_row_u, BLOCK_N, BLOCK_K, WFMT, dt)
                acc_u = tl.dot(a, tl.trans(u), acc_u)
                u_ptrs += KW
            a_ptrs += BLOCK_K
            w_ptrs += KW
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    if SPLIT_K == 1:
        if GELU_MUL:  # as GeluAndMul on the bf16 GEMM outputs
            g = acc.to(tl.bfloat16).to(tl.float32)
            up = acc_u.to(tl.bfloat16).to(tl.float32)
            tl.store(c_ptrs, (_gelu_tanh_bf16(g) * up).to(c_ptr.dtype.element_ty), mask=m_mask)
        elif ROPE:
            _rope_qkv_store(acc, offs_m, offs_n, pid_n, M, c_ptr, stride_cm, pos_ptr, cos_ptr, sin_ptr, slot_off_ptr,
                            kv_ptr, kv_stride, max_pos, num_slots, BLOCK_M, BLOCK_N, NUM_Q_HEADS, HEAD_DIM)
        else:
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask)
    else:
        m_pad = tl.num_programs(2) * BLOCK_M  # the workspace holds every row tile of each split
        tile = offs_m[:, None] * N + offs_n[None, :]
        tl.store(ws_ptr + pid_k * m_pad * N + tile, acc)
        if GELU_MUL:
            tl.store(ws_ptr + (SPLIT_K + pid_k) * m_pad * N + tile, acc_u)
        lock = lock_ptr + pid_m * tl.num_programs(0) + pid_n
        count = tl.atomic_add(lock, 1, sem="acq_rel")
        if count == SPLIT_K - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            total_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):  # fixed order: deterministic
                total += tl.load(ws_ptr + s * m_pad * N + tile, cache_modifier=".cg")
                if GELU_MUL:
                    total_u += tl.load(ws_ptr + (SPLIT_K + s) * m_pad * N + tile, cache_modifier=".cg")
            if GELU_MUL:
                g = total.to(tl.bfloat16).to(tl.float32)
                up = total_u.to(tl.bfloat16).to(tl.float32)
                tl.store(c_ptrs, (_gelu_tanh_bf16(g) * up).to(c_ptr.dtype.element_ty), mask=m_mask)
            elif ROPE:
                _rope_qkv_store(total, offs_m, offs_n, pid_n, M, c_ptr, stride_cm, pos_ptr, cos_ptr, sin_ptr,
                                slot_off_ptr, kv_ptr, kv_stride, max_pos, num_slots, BLOCK_M, BLOCK_N, NUM_Q_HEADS,
                                HEAD_DIM)
            else:
                tl.store(c_ptrs, total.to(c_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(lock, 0)


_SPLITK_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _splitk_workspace(device: torch.device, n: int, cfg: SkinnyConfig, gelu_mul: bool, m_pad: int = 16):
    """Persistent (graph-safe) partial sums and arrival counters, shared by same-shape calls (they are ordered:
    every access happens after griddepcontrol.wait). Allocated by the warm-up runs before graph capture.
    m_pad: row tiles x BLOCK_M (16 in a decode step)."""
    key = (device, n, cfg.block_n, cfg.split_k, gelu_mul, m_pad)
    if key not in _SPLITK_WS:
        ws = torch.empty((2 if gelu_mul else 1) * cfg.split_k * m_pad * n, dtype=torch.float32, device=device)
        locks = torch.zeros((m_pad // 16) * triton.cdiv(n, cfg.block_n), dtype=torch.int32, device=device)
        _SPLITK_WS[key] = (ws, locks)
    return _SPLITK_WS[key]


def reset_splitk_locks() -> None:
    """Zero every split-K arrival counter (safe error-recovery hook if a kernel aborts mid-grid)."""
    for _, locks in _WORKSPACES.values():
        locks.zero_()
    for _, locks in _SPLITK_WS.values():
        locks.zero_()


def _unpack(w):
    """(data, scales or None, wfmt, k) of a bf16 weight or a packed SkinnyWeight."""
    if isinstance(w, torch.Tensor):
        return w, None, 0, w.shape[1]
    return w.data, w.scales, w.wfmt, w.k


def skinny_splitk(a: torch.Tensor, w, cfg: SkinnyConfig, *, gelu_mul: bool = False, pdl: bool = False,
                  out: torch.Tensor | None = None, rope: dict | None = None, block_m: int = 16) -> torch.Tensor:
    """a [M, K] @ w[N, K]^T (gelu_mul: w = [gate; up], GeluAndMul of the two halves) with K split into
    cfg.split_k chunks; w is a bf16 tensor or a packed weight (.data, .scales, .wfmt, .k: WFMT 1 or 2). Rows come in
    tiles of block_m (16, 32, 64 or 128): one tile in a decode step (M <= 16), several in a parallel-in-time pass;
    every row tile reads the weights (from L2 after the first), and each output element is computed as with one tile.

    rope = dict(positions, cos, sin, slot_offset, kv, num_q_heads, head_dim): w is a qkv projection with rows
    permuted by qkv_rope_permutation(); the result is rope_stash's: rotated q [M, Hq * D] is returned and rotated k
    and raw v go to rows slot_offset + m of kv [num_slots, 2 * D] (bit-identical to this GEMM unpermuted followed by
    rope_stash: the same bf16 projection, the same fp32 rotation)."""
    wdata, wscales, wfmt, k_w = _unpack(w)
    m, k = a.shape
    n = wdata.shape[0] // 2 if gelu_mul else wdata.shape[0]
    assert block_m in (16, 32, 64, 128) and k_w == k and a.stride(1) == 1 and wdata.stride(1) == 1
    m_tiles = triton.cdiv(m, block_m)
    assert n % cfg.block_n == 0 and k % (cfg.split_k * cfg.block_k) == 0, (n, k, cfg)
    if wfmt == 2:
        assert (cfg.block_k <= 128 and 128 % cfg.block_k == 0) or cfg.block_k % 128 == 0, cfg
    if wfmt:
        assert wscales is not None and wscales.dtype == torch.float32 and wscales.stride(-1) == 1
    extra = {}
    if rope is not None:
        hq, d = rope["num_q_heads"], rope["head_dim"]
        kv, cos = rope["kv"], rope["cos"]
        assert not gelu_mul and n == (hq + 2) * d and d % cfg.block_n == 0 and cfg.block_n % 2 == 0, (n, cfg)
        assert kv.dtype == a.dtype and kv.shape[-1] == 2 * d and kv.stride(-1) == 1 and cos.shape[-1] == d // 2
        if out is None:
            out = torch.empty(m, hq * d, dtype=a.dtype, device=a.device)
        extra = dict(pos_ptr=rope["positions"], cos_ptr=cos, sin_ptr=rope["sin"], slot_off_ptr=rope.get("slot_offset"),
                     kv_ptr=kv, kv_stride=kv.stride(0), max_pos=cos.shape[0], num_slots=kv.shape[0], ROPE=True,
                     NUM_Q_HEADS=hq, HEAD_DIM=d)
    if out is None:
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    ws, locks = _splitk_workspace(a.device, n, cfg, gelu_mul, m_tiles * block_m) if cfg.split_k > 1 else (out, out)
    _skinny_splitk_kernel[(n // cfg.block_n, cfg.split_k, m_tiles)](
        a,
        wdata,
        out,
        wscales if wscales is not None else a,
        ws,
        locks,
        m,
        n,
        k,
        a.stride(0),
        wdata.stride(0),
        out.stride(0),
        wscales.stride(0) if wfmt == 2 else 0,
        BLOCK_M=block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        SPLIT_K=cfg.split_k,
        WFMT=wfmt,
        GELU_MUL=gelu_mul,
        PDL=pdl,
        PRELOAD=k // cfg.split_k == cfg.block_k,
        **extra,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        launch_pdl=pdl,
    )
    return out


# Tuned in the real denoise graph (bench/tune_step.py); keys (N, K, WFMT, gelu_mul) with N the output columns.
TUNED_SPLITK: dict[tuple[int, int, int, bool], SkinnyConfig] = {}


def splitk_config(n: int, k: int, wfmt: int, gelu_mul: bool) -> SkinnyConfig:
    """The tuned config, else one weight tile of 256 columns (128 for int4) per CTA, 16 output columns per CTA."""
    cfg = TUNED_SPLITK.get((n, k, wfmt, gelu_mul))
    if cfg is not None:
        return cfg
    bk = 128 if wfmt == 2 else 256
    while k % bk:
        bk //= 2
    return SkinnyConfig(16, bk, k // bk, 4, 1)


# Parallel-in-time passes (R timesteps x 15 rows): (block_m, config) per (N, K, WFMT, gelu_mul), tuned in the real
# pass (bench/tune_step.py on a parallel schedule). The same weights as the decode step, read by every row tile.
TUNED_ROWS_SPLITK: dict[tuple[int, int, int, bool], tuple[int, SkinnyConfig]] = {}


def rows_splitk_config(n: int, k: int, wfmt: int, gelu_mul: bool, m: int) -> tuple[int, SkinnyConfig]:
    """The tuned (block_m, config), else row tiles of 64 (32 up to 32 rows) and 32 columns, K tiles of 128 (64 for
    int4's groups when K needs it), K split until there are 188 or more CTAs."""
    t = TUNED_ROWS_SPLITK.get((n, k, wfmt, gelu_mul))
    if t is not None:
        return t
    bm = 32 if m <= 32 else 64
    bk = 128
    while k % bk:
        bk //= 2
    tiles = triton.cdiv(m, bm) * (n // 32)
    sk = 1
    while tiles * sk < 188 and sk < 8 and k % (2 * sk * bk) == 0:
        sk *= 2
    return bm, SkinnyConfig(32, bk, sk, 4, 3)


def rows_splitk_configs(n: int, k: int, wfmt: int, gelu_mul: bool, m: int,
                        around: tuple[int, SkinnyConfig] | None = None) -> list[tuple[int, SkinnyConfig]]:
    """Sweep candidates. Coarse: row tiles 32-128, column tiles 16-128, K splits 1-8 at K tiles of 128, 4 warps,
    3 stages. around=(block_m, cfg): K tiles 64-256, 4 or 8 warps, 2-4 stages for that tiling. Kept: shared memory
    within 96 KB (num_stages - 1 buffers of the bf16 row tile and the stored weight tiles: what the sm_120 compiles in
    bench/aot_check.py allocate), accumulators within 64 registers per thread, 64-4096 CTAs."""
    g = 2 if gelu_mul else 1
    wbytes = {0: 2.0, 1: 1.0, 2: 0.5}[wfmt]
    if around is None:
        space = [(bm, bn, 128, sk, 4, 3) for bm in (32, 64, 128) for bn in (16, 32, 64, 128) for sk in (1, 2, 4, 8)]
    else:
        bm0, c = around
        space = [(bm0, c.block_n, bk, c.split_k, nw, ns) for bk in (64, 128, 256) for nw in (4, 8) for ns in (2, 3, 4)]
    out = []
    for bm, bn, bk, sk, nw, ns in space:
        if n % bn or k % (sk * bk) or (wfmt == 2 and not ((bk <= 128 and 128 % bk == 0) or bk % 128 == 0)):
            continue
        ctas = triton.cdiv(m, bm) * (n // bn) * sk
        smem = (ns - 1) * (bm * bk * 2 + g * bn * bk * wbytes)
        if not 64 <= ctas <= 4096 or smem > 96 * 1024 or bm * bn * g > 2048 * nw:
            continue
        out.append((bm, SkinnyConfig(bn, bk, sk, nw, ns)))
    return out


def splitk_configs(n: int, k: int, wfmt: int, gelu_mul: bool) -> list[SkinnyConfig]:
    """Candidates for the in-graph sweep (bench/tune_step.py): one weight tile per CTA, so all of it is loaded before
    griddepcontrol.wait. The decoded bf16 tile(s) stay in registers (at most 64 per thread) and the dot operands in
    shared memory (at most 64 KB); 48-2048 CTAs."""
    out = []
    for bn, bk, nw in itertools.product((16, 32, 64), (64, 128, 256, 512, 1024), (2, 4, 8)):
        if wfmt == 2 and not ((bk <= 128 and 128 % bk == 0) or bk % 128 == 0):
            continue
        if n % bn or k % bk:
            continue
        ctas = (n // bn) * (k // bk)
        tile_bytes = bn * bk * 2 * (2 if gelu_mul else 1)
        smem = (16 * bk + bn * bk * (2 if gelu_mul else 1)) * 2
        if not 48 <= ctas <= 2048 or tile_bytes > nw * 32 * 4 * 64 or smem > 64 * 1024:
            continue
        out.append(SkinnyConfig(bn, bk, k // bk, nw, 1))
    return out


def _gelu_tanh_ref(g: torch.Tensor) -> torch.Tensor:
    """GELU (tanh approximation) in the input's precision: the reference for tests."""
    return 0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
