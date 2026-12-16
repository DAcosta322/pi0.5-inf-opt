"""Fused gated residual + adaptive RMSNorm for the action expert (one kernel instead of ~14).

    h_new = bf16(h + y * gate)                     (openpi _gated_residual; bf16 residual stream)
    x     = bf16(h_new * rsqrt(mean(h_new^2) + eps) * (1 + scale) + shift)   (fp32 math, openpi RMSNorm)

rows_per_cond = T: row r uses conditioning r // T (the parallel-in-time pass runs several timesteps of T = 15 rows at
once); gate/scale/shift are then [R, N] views with one common row stride. 0: all rows share one [N] conditioning.

Without a residual (first norm of a step) h may be fp32 (the action_in_proj output); it is rounded to
bf16 first, as openpi casts the expert input to the bf16 embed dtype. The product y * gate and the sum are
done in fp32 with a single rounding (XLA fuses this elementwise chain with excess precision as well).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_res_adarms_kernel(
    h_ptr,
    y_ptr,
    gate_ptr,
    scale_ptr,
    shift_ptr,
    h_out_ptr,
    x_out_ptr,
    N,
    eps,
    cond_stride,
    HAS_RES: tl.constexpr,
    STORE_H: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
    ROWS_PER_COND: tl.constexpr = 0,
):
    row = tl.program_id(0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    if ROWS_PER_COND > 0:
        cond = (row // ROWS_PER_COND) * cond_stride
        scale_ptr += cond
        shift_ptr += cond
        gate_ptr += cond
    # gate/scale/shift are rows of the constant adaRMS table: safe to read before the previous kernel ends
    sc = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        g = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
    h = tl.load(h_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        y = tl.load(y_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        h = h + y * g
    hb = h.to(tl.bfloat16)
    if STORE_H:
        tl.store(h_out_ptr + row * N + cols, hb, mask=mask)
    hf = hb.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) / N
    inv = 1.0 / tl.sqrt(var + eps)
    x = (hf * inv) * (1.0 + sc) + sh
    tl.store(x_out_ptr + row * N + cols, x.to(tl.bfloat16), mask=mask)


def gated_res_adarms(
    h: torch.Tensor,
    y: torch.Tensor | None,
    gate: torch.Tensor | None,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    store_h: bool = True,
    pdl: bool = False,
    rows_per_cond: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """h, y: [M, N] contiguous; gate/scale/shift: [N], or [R, N] with rows_per_cond = M / R. Returns (h_new bf16 or
    None, normed bf16)."""
    assert h.is_contiguous() and h.dim() == 2
    m, n = h.shape
    cond_stride = 0
    if rows_per_cond:
        conds = [c for c in (scale, shift, gate) if c is not None]
        cond_stride = scale.stride(0)
        assert all(c.shape == (m // rows_per_cond, n) and c.stride() == (cond_stride, 1) for c in conds)
        assert m % rows_per_cond == 0
    x_out = torch.empty(m, n, dtype=torch.bfloat16, device=h.device)
    h_out = torch.empty(m, n, dtype=torch.bfloat16, device=h.device) if store_h else x_out
    has_res = y is not None
    if has_res:
        assert y.is_contiguous() and y.shape == h.shape and gate is not None
    _gated_res_adarms_kernel[(m,)](
        h,
        y if has_res else h,
        gate if has_res else scale,
        scale,
        shift,
        h_out,
        x_out,
        n,
        eps,
        cond_stride,
        HAS_RES=has_res,
        STORE_H=store_h,
        BLOCK=triton.next_power_of_2(n),
        PDL=pdl,
        ROWS_PER_COND=rows_per_cond,
        num_warps=4,
        launch_pdl=pdl,
    )
    return (h_out if store_h else None), x_out


def gated_res_adarms_reference(h, y, gate, scale, shift, eps):
    """fp32 reference with the same single rounding of the residual stream."""
    hf = h.float()
    if y is not None:
        hf = hf + y.float() * gate.float()
    hb = hf.to(torch.bfloat16)
    hf = hb.float()
    inv = 1.0 / torch.sqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    x = (hf * inv) * (1.0 + scale.float()) + shift.float()
    return hb, x.to(torch.bfloat16)
