"""The prepared track's K/V update (pi05_vllm/prepared.py), 2026-12-16: one kernel from the network's output to the stash."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kv_update_kernel(y_ptr, off_ptr, pos_ptr, cos_ptr, sin_ptr, old_ptr, out_ptr, old_l, old_r, out_l, out_r,
                      HD: tl.constexpr):
    """One (image row, layer): K = old K + rotated dK, V = old V + dV, rounded once each. y holds [dK | dV] per layer at
    off[row] + layer * 2 HD."""
    H: tl.constexpr = HD // 2
    r, l = tl.program_id(0), tl.program_id(1)
    y = y_ptr + tl.load(off_ptr + r) + l * 2 * HD
    p = tl.load(pos_ptr + r)
    j, jv = tl.arange(0, H), tl.arange(0, HD)
    cos, sin = tl.load(cos_ptr + p * H + j), tl.load(sin_ptr + p * H + j)
    a, b = tl.load(y + j).to(tl.float32), tl.load(y + H + j).to(tl.float32)
    ty = out_ptr.dtype.element_ty
    old = old_ptr + l.to(tl.int64) * old_l + r * old_r
    out = out_ptr + l.to(tl.int64) * out_l + r * out_r
    ka = (a * cos - b * sin).to(ty).to(tl.float32)
    kb = (b * cos + a * sin).to(ty).to(tl.float32)
    tl.store(out + j, (tl.load(old + j).to(tl.float32) + ka).to(ty))
    tl.store(out + H + j, (tl.load(old + H + j).to(tl.float32) + kb).to(ty))
    tl.store(out + HD + jv, (tl.load(old + HD + jv).to(tl.float32) + tl.load(y + HD + jv).to(tl.float32)).to(ty))


def kv_update(y: torch.Tensor, offsets: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
              old: torch.Tensor, out: torch.Tensor) -> None:
    """y [cells, 4 * layers * 512] bf16 (contiguous), offsets [rows] int64 (element offset of each image row in y), positions
    [rows] int64, old [layers, rows, 512] bf16 -> out [layers, slots, 512] (its first `rows` slots)."""
    layers, rows, d = old.shape
    assert y.is_contiguous() and d == out.shape[-1] and out.shape[0] == layers and out.shape[1] >= rows
    _kv_update_kernel[(rows, layers)](y, offsets, positions, cos, sin, old, out, old.stride(0), old.stride(1), out.stride(0),
                                      out.stride(1), HD=d // 2, num_warps=4)
