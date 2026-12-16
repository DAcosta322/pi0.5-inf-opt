"""Fused elementwise kernels for the fast-path prefix (pi05_vllm/fastpath.py).

They reproduce what vLLM's compiled prefix computes (Inductor fuses vLLM's IR reference ops into one kernel
each), so the fast path stays lossless:

  add_rmsnorm   vllm.ir.ops.fused_add_rms_norm with GemmaRMSNorm's fp32 weight (1 + w):
                  s = f32(x) + f32(res);  res' = bf16(s);  y = bf16(s * rsqrt(mean(s^2) + eps) * w32)
                (the fp32 sum, not the rounded residual, is normalised, as in the IR op);
                without a residual: vllm.ir.ops.rms_norm.
  gelu_mul      GeluAndMul("tanh").forward_native under Inductor: torch's tanh-GELU decomposition in fp32
                times the up half, one rounding to bf16.

Both support programmatic dependent launch: constants are read before griddepcontrol.wait.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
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
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)  # fp32 (1 + weight): constant, safe before the wait
    if PDL:
        tl.extra.cuda.gdc_wait()
    s = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        s += tl.load(res_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(res_ptr + row * N + cols, s.to(tl.bfloat16), mask=mask)  # in place, like the IR op
    var = tl.sum(s * s, axis=0) / N
    y = s * tl.extra.cuda.libdevice.rsqrt(var + eps)
    tl.store(out_ptr + row * N + cols, (y * w).to(tl.bfloat16), mask=mask)


def add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor | None, w32: torch.Tensor, eps: float, *, out: torch.Tensor | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    """Returns the normalised rows; `residual` (if given) is updated in place to bf16(x + residual).
    w32: fp32 [N] = 1 + GemmaRMSNorm.weight."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and w32.dtype == torch.float32
    m, n = x.shape
    if residual is not None:
        assert residual.is_contiguous() and residual.shape == x.shape and residual.dtype == torch.bfloat16
    if out is None:
        out = torch.empty_like(x)
    _add_rmsnorm_kernel[(m,)](
        x,
        residual if residual is not None else x,
        w32,
        out,
        n,
        eps,
        HAS_RES=residual is not None,
        BLOCK=triton.next_power_of_2(n),
        PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out


@triton.jit
def _gelu_mul_kernel(gu_ptr, out_ptr, D, BLOCK: tl.constexpr, PDL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    a = tl.load(gu_ptr + row * (2 * D) + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * (2 * D) + D + cols, mask=mask, other=0.0).to(tl.float32)
    # torch._refs gelu(approximate="tanh"): kBeta * (a + kKappa * a^3), 0.5 * a * (1 + tanh(inner))
    inner = 0.7978845608028654 * (a + 0.044715 * (a * a * a))
    g = 0.5 * a * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    tl.store(out_ptr + row * D + cols, (g * u).to(tl.bfloat16), mask=mask)


def gelu_mul(gate_up: torch.Tensor, *, out: torch.Tensor | None = None, pdl: bool = False) -> torch.Tensor:
    """gate_up [M, 2D] bf16 ([gate | up]) -> gelu_tanh(gate) * up [M, D] bf16."""
    assert gate_up.is_contiguous() and gate_up.dtype == torch.bfloat16
    m, two_d = gate_up.shape
    d = two_d // 2
    if out is None:
        out = gate_up.new_empty(m, d)
    block = 1024
    _gelu_mul_kernel[(m, triton.cdiv(d, block))](gate_up, out, d, BLOCK=block, PDL=pdl, num_warps=4, launch_pdl=pdl)
    return out


# ----------------------------------------------------------------------------------------- references


def add_rmsnorm_reference(x, residual, w32, eps):
    """vllm.ir.ops (fused_add_)rms_norm, eager PyTorch."""
    s = x.float() if residual is None else x.float() + residual.float()
    new_res = None if residual is None else s.to(torch.bfloat16)
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w32).to(torch.bfloat16), new_res


def gelu_mul_reference(gate_up):
    d = gate_up.shape[-1] // 2
    a, u = gate_up[:, :d].float(), gate_up[:, d:].float()
    return (torch.nn.functional.gelu(a, approximate="tanh") * u).to(torch.bfloat16)
