"""Low-bit weight quantization formats, storage codes, RTN, and blockwise GPTQ.

A quantized weight tensor is represented as `(codes, scales)`. `decode()` reconstructs float weights via
`fp32(value) * fp32(block_scale)`, rounded once to the target dtype. Quality gates can screen artifacts in dequantized
bf16 (`kernels=fake`) while hardware kernels (`pi05_vllm/ops/`) execute directly on the identical stored codes.

Supported weight formats (blocks run along the input dimension `K`):
  - `fp8_channel` (8.0 bpw):  E4M3 codes (`uint8`), one fp32 scale per output row.
  - `mxfp8`       (8.25 bpw): E4M3 codes, block size 32, E8M0 power-of-two shared exponent.
  - `nvfp4`       (4.5 bpw):  FP4 E2M1 codes (`int8` = `2 * value`), block size 16, E4M3 scale * tensor global scale.
  - `mxfp4`       (4.25 bpw): FP4 E2M1 codes, block size 32, E8M0 power-of-two shared exponent.
  - `int4_g128`   (4.25 bpw): Symmetric signed `int4` in `[-8, 7]`, block size 128, fp32 group scale (W4A16).
  - `lin4`        (4.5 bpw):  4-bit E4M3 sub-grid nibbles + 1 base byte per 16 weights + fp32 row scale (W4A8).

Also provides `rtn()` (round-to-nearest with optional mean-input bias correction), `gptq()` (Frantar et al. 2022
blockwise lazy updates), and `act_fake_quant()` (dynamic per-token FP8 or 16-block NVFP4 activation fake quantization).
"""

from __future__ import annotations

import torch

E4M3_MAX = 448.0
INT8_MAX = 127.0
FORMATS = {
    "fp8_channel": None,
    "int8_channel": None,
    "mxfp8": 32,
    "nvfp4": 16,
    "mxfp4": 32,
    "int4_g128": 128,
    "lin4": 16,
}
BITS = {
    "fp8_channel": 8.0,
    "int8_channel": 8.0,
    "mxfp8": 8.0 + 8 / 32,
    "nvfp4": 4.0 + 8 / 16,
    "mxfp4": 4.0 + 8 / 32,
    "int4_g128": 4.0 + 32 / 128,
    "lin4": 4.0 + 8 / 16,
}


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the FP4 E2M1 grid (+-{0, .5, 1, 1.5, 2, 3, 4, 6}), nearest with ties to even mantissa, saturating."""
    a = x.abs().clamp(max=6.0)
    # Grid spacing: 0.5 below 2, 1 in [2, 4), 2 in [4, 6]: scale to unit spacing and round half to even.
    step = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0)).to(a.dtype)
    q = torch.round(a / step) * step
    return torch.copysign(q.clamp(max=6.0), x)


def round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round to FP8 E4M3 (fn: max 448, no inf), nearest even, saturating."""
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(x.dtype)


def _pow2_scale(amax: torch.Tensor, elem_emax: int) -> torch.Tensor:
    """OCP MX shared exponent: 2^(floor(log2 amax) - emax of the element format); zero blocks get scale 1."""
    e = torch.floor(torch.log2(amax.clamp(min=torch.finfo(torch.float32).tiny))) - elem_emax
    return torch.where(amax > 0, torch.exp2(e), torch.ones_like(amax))


def nvfp4_global_scale(w: torch.Tensor) -> torch.Tensor:
    return (w.abs().amax().float() / (E4M3_MAX * 6.0)).clamp(min=1e-12)


def block_scales(w: torch.Tensor, fmt: str, global_scale: torch.Tensor | None = None) -> torch.Tensor:
    """fp32 per-block scales for w [..., K] with K a multiple of the block (shape [..., K / block]); fp8_channel:
    [..., 1]. nvfp4 scales are E4M3 values times the per-tensor global scale (computed in fp32)."""
    w = w.float()
    if fmt == "fp8_channel":
        return (w.abs().amax(-1, keepdim=True) / E4M3_MAX).clamp(min=1e-12)
    if fmt == "int8_channel":
        return (w.abs().amax(-1, keepdim=True) / INT8_MAX).clamp(min=1e-12)
    blk = FORMATS[fmt]
    amax = w.reshape(*w.shape[:-1], -1, blk).abs().amax(-1)
    if fmt == "mxfp8":
        return _pow2_scale(amax, 8)  # E4M3 max 448 = 1.75 x 2^8
    if fmt == "mxfp4":
        return _pow2_scale(amax, 2)  # E2M1 max 6 = 1.5 x 2^2
    if fmt == "nvfp4":
        g = (global_scale if global_scale is not None else nvfp4_global_scale(w)).float()
        return round_e4m3(amax / 6.0 / g).clamp(min=2.0**-9) * g
    if fmt == "int4_g128":
        return (amax / 7.0).clamp(min=1e-12)
    raise ValueError(f"unknown format {fmt!r} (one of {sorted(FORMATS)})")


def quantize_values(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round already-scaled fp32 values to the element grid of the format (fp32 result)."""
    if fmt in ("fp8_channel", "mxfp8"):
        return round_e4m3(x)
    if fmt == "int8_channel":
        return torch.round(x).clamp(-127, 127)
    if fmt in ("nvfp4", "mxfp4"):
        return round_e2m1(x)
    if fmt == "int4_g128":
        return torch.round(x).clamp(-8, 7)
    raise ValueError(f"unknown format {fmt!r}")


def values_to_codes(v: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt in ("fp8_channel", "mxfp8"):
        return v.to(torch.float8_e4m3fn).view(torch.uint8)
    if fmt in ("nvfp4", "mxfp4"):
        return (v * 2.0).to(torch.int8)
    return v.to(torch.int8)


def codes_to_values(c: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt in ("fp8_channel", "mxfp8"):
        return c.view(torch.float8_e4m3fn).float()
    if fmt in ("nvfp4", "mxfp4"):
        return c.float() * 0.5
    return c.float()


def _expand(scales: torch.Tensor, fmt: str) -> torch.Tensor:
    """Block scales [..., K / blk] -> per-element [..., K] (per-channel formats broadcast)."""
    if fmt in ("fp8_channel", "int8_channel"):
        return scales
    return _repeat_last(scales, FORMATS[fmt])


def _repeat_last(s: torch.Tensor, blk: int) -> torch.Tensor:
    """[..., n] -> [..., n * blk], each value repeated blk times (a view + reshape: no host sync in graphs)."""
    return s.unsqueeze(-1).expand(*s.shape, blk).reshape(*s.shape[:-1], s.shape[-1] * blk)


def encode(w: torch.Tensor, fmt: str, scales: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to nearest: (codes, fp32 scales)."""
    if fmt == "lin4":
        from pi05_vllm.ops.w4a8 import lin4_quantize

        nib, base, ws = lin4_quantize(w)
        # Keep codes.shape == w.shape ([N, K] uint8 nibbles); pack exact integer bases [N, K/16] + row scale [N, 1] in scales.
        return nib, torch.cat([base.float(), ws[:, None]], dim=1)
    x = w.float()
    s = block_scales(x, fmt) if scales is None else scales.float()
    return values_to_codes(quantize_values(x / _expand(s, fmt), fmt), fmt), s


def decode(codes: torch.Tensor, scales: torch.Tensor, fmt: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if fmt == "lin4":
        from pi05_vllm.ops.w4a8 import lin4_dequantize

        base = scales[:, :-1].round().to(torch.uint8)
        ws = scales[:, -1].float()
        return lin4_dequantize(codes, base, ws).to(dtype)
    v = codes_to_values(codes, fmt)
    return (v * _expand(scales.float(), fmt)).to(dtype)


def fake_quant(w: torch.Tensor, fmt: str, scales: torch.Tensor | None = None) -> torch.Tensor:
    """Round to nearest in the format; dequantised weights in w's dtype."""
    return decode(*encode(w, fmt, scales), fmt, dtype=w.dtype)


def rtn(w: torch.Tensor, fmt: str, mean_input: torch.Tensor | None = None,
        bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Round to nearest: (codes, scales, bias). With mean_input (E[x], [K]) and a bias, the bias absorbs the mean
    output error: b' = b + (W - Q) E[x] (the engine's bias-free linears cannot take one, so they get none)."""
    codes, scales = encode(w, fmt)
    if mean_input is None or bias is None:
        return codes, scales, bias
    q = decode(codes, scales, fmt, dtype=torch.float32)
    corr = (w.float() - q) @ mean_input.float().to(w.device)
    return codes, scales, (bias.float() + corr).to(bias.dtype)


@torch.no_grad()
def gptq(w: torch.Tensor, hessian: torch.Tensor, fmt: str, block: int = 128,
         damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ for w [N, K] with hessian = E[x x^T] [K, K] (any positive scale): (codes, fp32 scales). Runs in fp64 on
    w's device; each column's dequantised value is fp32(value) * fp32(scale), exactly what decode() reproduces.

    Columns are processed left to right in blocks of `block` (a multiple of the format's scale block); each scale
    block's scales come from the current, already compensated weights when its first column is reached."""
    n, k = w.shape
    dev = w.device
    sblk = FORMATS[fmt]
    if sblk is not None and block % sblk:
        raise ValueError(f"block {block} must be a multiple of the {fmt} scale block {sblk}")
    W = w.double().clone()
    H = hessian.to(device=dev, dtype=torch.float64).clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(k, dtype=H.dtype, device=dev)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    del H
    if fmt == "lin4":
        from pi05_vllm.ops.w4a8 import BASE_MAX, _e4m3_values

        vals = _e4m3_values().to(dev)
        table = vals[torch.arange(BASE_MAX + 1, device=dev)[:, None] + 4 * torch.arange(8, device=dev)]  # [99, 8]
        mids = (table[:, 1:] + table[:, :-1]) / 2.0  # [99, 7]
        top_mag = table[:, 7].contiguous()
        ws = (w.float().abs().amax(1) / E4M3_MAX).clamp(min=1e-12)
        nibbles = torch.zeros(n, k, dtype=torch.uint8, device=dev)
        bases = torch.zeros(n, k // sblk, dtype=torch.uint8, device=dev)
        for c0 in range(0, k, block):
            c1 = min(c0 + block, k)
            Wb = W[:, c0:c1].clone()
            Eb = torch.zeros_like(Wb)
            Hb = hinv[c0:c1, c0:c1]
            for j in range(c1 - c0):
                col = c0 + j
                if col % sblk == 0:
                    x_blk = (Wb[:, j : j + sblk].float() / ws[:, None]).abs()
                    first = torch.searchsorted(top_mag, x_blk.amax(-1).contiguous()).clamp(max=BASE_MAX)
                    best_e, best_b = None, None
                    for t in range(10):
                        b_try = (first - t).clamp(min=0)
                        m_try = (x_blk[:, :, None] > mids[b_try][:, None, :]).sum(-1)
                        e_try = (table[b_try].gather(1, m_try) - x_blk).pow(2).sum(-1)
                        if best_e is None:
                            best_e, best_b = e_try, b_try
                        else:
                            better = e_try < best_e
                            best_e = torch.where(better, e_try, best_e)
                            best_b = torch.where(better, b_try, best_b)
                    bases[:, col // sblk] = best_b.to(torch.uint8)
                b_idx = bases[:, col // sblk].long()
                x_col = Wb[:, j].float() / ws
                sign_neg = x_col < 0
                m = (x_col.abs()[:, None] > mids[b_idx]).sum(-1)
                nibbles[:, col] = (m + 8 * sign_neg.long()).to(torch.uint8)
                mag = table[b_idx].gather(1, m[:, None]).squeeze(1)
                q_col = torch.where(sign_neg, -mag, mag) * ws
                err = (Wb[:, j] - q_col.double()) / Hb[j, j]
                Wb[:, j:] -= err[:, None] * Hb[j, j:][None, :]
                Eb[:, j] = err
            W[:, c1:] -= Eb @ hinv[c0:c1, c1:]
        return nibbles, torch.cat([bases.float(), ws[:, None]], dim=1)

    values = torch.zeros(n, k, dtype=torch.float32, device=dev)
    g = nvfp4_global_scale(w) if fmt == "nvfp4" else None
    if sblk is None:  # fp8_channel / int8_channel: one scale per row, from the original weights
        scales = block_scales(w, fmt)
    else:
        scales = torch.zeros(n, k // sblk, dtype=torch.float32, device=dev)
    for c0 in range(0, k, block):
        c1 = min(c0 + block, k)
        Wb = W[:, c0:c1].clone()
        Eb = torch.zeros_like(Wb)
        Hb = hinv[c0:c1, c0:c1]
        for j in range(c1 - c0):
            col = c0 + j
            if sblk is None:
                s = scales[:, 0]
            else:
                if col % sblk == 0:  # a new scale block starts: scales from the compensated weights
                    scales[:, col // sblk] = block_scales(Wb[:, j : j + sblk], fmt, g)[:, 0]
                s = scales[:, col // sblk]
            v = quantize_values(Wb[:, j].float() / s, fmt)
            values[:, col] = v
            err = (Wb[:, j] - (v * s).double()) / Hb[j, j]
            Wb[:, j:] -= err[:, None] * Hb[j, j:][None, :]
            Eb[:, j] = err
        W[:, c1:] -= Eb @ hinv[c0:c1, c1:]
    return values_to_codes(values, fmt), scales


def weighted_error(w: torch.Tensor, q: torch.Tensor, hessian: torch.Tensor) -> float:
    """tr((W - Q) H (W - Q)^T): the expected squared output error for inputs with second moment H."""
    d = w.double() - q.double()
    return float(torch.einsum("nk,kl,nl->", d, hessian.double().to(d.device), d))


def act_fake_quant(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Dynamic activation fake quantisation along the last dim (fp32 math, result in x's dtype)."""
    xf = x.float()
    if fmt == "fp8_token":
        s = (xf.abs().amax(-1, keepdim=True) / E4M3_MAX).clamp(min=1e-12)
        return (round_e4m3(xf / s) * s).to(x.dtype)
    if fmt == "int8_token":
        s = (xf.abs().amax(-1, keepdim=True) / INT8_MAX).clamp(min=1e-8)
        return (torch.round(xf / s).clamp(-127, 127) * s).to(x.dtype)
    if fmt == "nvfp4":
        k = xf.shape[-1]
        xb = xf.reshape(-1, k)
        s = _repeat_last(block_scales(xb, "nvfp4"), 16)
        return (round_e2m1(xb / s) * s).reshape(x.shape).to(x.dtype)
    raise ValueError(f"unknown activation format {fmt!r} (fp8_token, int8_token, nvfp4)")
