"""Kernels of the derivative's backward pass (pi05_vllm/derivative_lane.py), 2026-12-17."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from pi05_vllm.ops.vit_kernels import _fp8_token_store


@triton.jit
def _mul_quant_kernel(x_ptr, y_ptr, q_ptr, s_ptr, N, ROWS, BLOCK: tl.constexpr):
    """Row i of x times row i % ROWS of y (bf16, the product in fp32) -> E4M3 codes and the row's scale."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + (row % ROWS) * N + cols, mask=mask, other=0.0).to(tl.float32)
    _fp8_token_store(x * y, mask, q_ptr + row * N + cols, s_ptr + row)


def mul_quant(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 x [R * M, N], y [M, N] -> token_quant(x * y repeated), without writing the product: (codes [R * M, N], fp32 scales [R * M])."""
    (rows, n), m = x.shape, y.shape[0]
    assert x.dtype == y.dtype == torch.bfloat16 and y.shape[1] == n and rows % m == 0 and x.is_contiguous() and y.is_contiguous()
    q = torch.empty(rows, n, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(rows, dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(n)
    _mul_quant_kernel[(rows,)](x, y, q, s, n, m, BLOCK=block, num_warps=8 if block >= 4096 else 4)
    return q, s
