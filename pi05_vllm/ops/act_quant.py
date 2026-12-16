"""Producer kernels that emit FP8 activations for the next GEMM (fast-lane prefix, kernels=vllm with an fp8_channel
weight / fp8_token activation recipe): one kernel instead of producer + vLLM's scaled_fp8_quant.

The producer's bf16 result is computed exactly as in ops/prefix_kernels.py (add_rmsnorm, gelu_mul), then quantised
per token the way vLLM's dynamic per-token FP8 quantisation and quant_formats.act_fake_quant("fp8_token") do:
    s = max(amax / 448, 1 / (448 * 512));   q = sat_e4m3(y / s)        (IEEE divisions, round to nearest even)
so the GEMM sees the codes and scales of the unfused lane and of the fake-quant lane R1 screens (the floor on s
only matters for all-zero rows, which quantise to zeros either way).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

E4M3_MAX = 448.0
MIN_SCALE = 1.0 / (448.0 * 512.0)  # vLLM's min_scaling_factor for E4M3


@triton.jit
def _fp8_token_store(y, mask, q_ptrs, s_ptr):
    """y: fp32 [BLOCK] (bf16 values) of one token -> E4M3 codes at q_ptrs, the fp32 scale at s_ptr."""
    amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
    s = tl.maximum(tl.math.div_rn(amax, 448.0), 4.359654017857143e-06)  # MIN_SCALE
    q = tl.minimum(tl.maximum(tl.math.div_rn(y, s), -448.0), 448.0)
    tl.store(q_ptrs, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr, s)


@triton.jit
def _add_rmsnorm_fp8_kernel(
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
    _fp8_token_store(y, mask, q_ptr + row * N + cols, s_ptr + row)


@triton.jit
def _gelu_mul_fp8_kernel(gu_ptr, q_ptr, s_ptr, D, BLOCK: tl.constexpr, PDL: tl.constexpr):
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
    _fp8_token_store(y, mask, q_ptr + row * D + cols, s_ptr + row)


def add_rmsnorm_fp8(x: torch.Tensor, residual: torch.Tensor | None, w32: torch.Tensor, eps: float, *,
                    pdl: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """prefix_kernels.add_rmsnorm, then per-token FP8: (codes [M, N] float8_e4m3fn, scales [M, 1] fp32); `residual`
    (if given) is updated in place to bf16(x + residual)."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and w32.dtype == torch.float32
    m, n = x.shape
    if residual is not None:
        assert residual.is_contiguous() and residual.shape == x.shape and residual.dtype == torch.bfloat16
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(m, 1, dtype=torch.float32, device=x.device)
    _add_rmsnorm_fp8_kernel[(m,)](x, residual if residual is not None else x, w32, q, s, n, eps,
                                  HAS_RES=residual is not None, BLOCK=triton.next_power_of_2(n), PDL=pdl,
                                  num_warps=8, launch_pdl=pdl)
    return q, s


def gelu_mul_fp8(gate_up: torch.Tensor, *, pdl: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """prefix_kernels.gelu_mul ([M, 2D] -> [M, D]), then per-token FP8 over the whole row (one program per row)."""
    assert gate_up.is_contiguous() and gate_up.dtype == torch.bfloat16
    m, d2 = gate_up.shape
    d = d2 // 2
    q = torch.empty(m, d, dtype=torch.float8_e4m3fn, device=gate_up.device)
    s = torch.empty(m, 1, dtype=torch.float32, device=gate_up.device)
    block = triton.next_power_of_2(d)
    _gelu_mul_fp8_kernel[(m,)](gate_up, q, s, d, BLOCK=block, PDL=pdl, num_warps=16 if block >= 8192 else 8,
                               launch_pdl=pdl)
    return q, s


def fp8_token_reference(y_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The quantisation step on bf16 producer outputs, in PyTorch (fp32 math)."""
    y = y_bf16.float()
    s = (y.abs().amax(-1, keepdim=True) / E4M3_MAX).clamp(min=MIN_SCALE)
    return (y / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), s
