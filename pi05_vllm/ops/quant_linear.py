"""Low-bit GEMMs for the quantised MLPs (Phase 4): kernel operands built from an artifact's codes and scales, never
re-quantised from bf16, so a kernel lane computes with the dequantised weights the R1 screen ran with
(pi05_vllm/quant_apply.py, quant_formats.py).

Weight storage:
  * E2M1 codes (int8, 2 x value) -> 4-bit nibbles (sign << 3 | magnitude index), two per byte with the first element
    in the low nibble (QuACK's _pack_uint4; vLLM's cvt.e2m1x2 operand order; torch.float4_e2m1fn_x2).
  * NVFP4 block scales: an artifact stores fp32 e4m3 * g with the tensor's g (meta "global_scale"); e4m3 = scales / g
    recovers the E4M3 codes exactly (nvfp4_block_codes checks it).
  * fp8_channel: E4M3 bit patterns with one fp32 scale per output row.

Activations are quantised per call exactly as quant_formats.act_fake_quant does it (up to the kernels' reciprocal
approximations): fp8 per token (amax / 448), nvfp4 with a dynamic per-call global scale (amax / 2688).

Ops (callables x [M, K] bf16 -> [M, N] bf16, bias optional):
  VllmFp8Op     W8A8: vLLM cutlass_scaled_mm, per-token activation scales (scaled_fp8_quant).
  CublasFp8Op   W8A8: the same operands through cuBLAS (torch._scaled_mm).
  BestFp8Op     W8A8: the faster of the two for the layer's shape and the row count at capture.
  VllmNvfp4Op   W4A4: vLLM cutlass_scaled_fp4_mm, 128x4-swizzled E4M3 scales; N and K padded to multiples of 32.
  QuackNvfp4Op  W4A4: QuACK gemm on BlockScaledOperand.from_parts (when Phase 0 picks QuACK).
KernelMethod wraps an op as a vLLM linear quant_method (apply(layer, x, bias)), installed on a module only while a
fast lane captures its graphs (quant_apply.installed_kernels).

SkinnyWeight: the expert's weight-only formats for ops/skinny_gemm.skinny_fused (15 rows: weight streaming, no
activation quantisation): E4M3 with row scales, or int4 two per byte with group-128 scales. The kernel decodes
bf16(fp32(code) * scale), exactly quant_formats.decode, so each GEMM sees the fake-quantised weights bit for bit (the
last layer's down projection may use another split-K than linear_m16 on the fake lane: ulp-level there).
"""

from __future__ import annotations

import dataclasses
import os

import torch
import torch.nn.functional as F

E2M1_CODES = (0, 1, 2, 3, 4, 6, 8, 12)  # |2 x value| for magnitude indices 0..7
NVFP4_MAX = 448.0 * 6.0


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def e2m1_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """int8 codes (2 x value, -12..12) -> uint8 nibbles sign << 3 | magnitude index."""
    lut = torch.full((13,), -1, dtype=torch.int16, device=codes.device)
    lut[list(E2M1_CODES)] = torch.arange(8, dtype=torch.int16, device=codes.device)
    mag = lut[codes.abs().long()]
    if bool((mag < 0).any()):
        raise ValueError("codes off the E2M1 grid")
    return (((codes < 0).to(torch.int16) << 3) | mag).to(torch.uint8)


def pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """[..., K] int8 codes -> [..., K / 2] uint8, element 2i in the low nibble."""
    n = e2m1_nibbles(codes)
    return n[..., 0::2] | (n[..., 1::2] << 4)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_e2m1 (tests)."""
    lo, hi = packed & 0xF, packed >> 4
    nib = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).long()
    mag = torch.tensor(E2M1_CODES, dtype=torch.int8, device=packed.device)[nib & 7]
    return torch.where(nib >= 8, -mag, mag)


def nvfp4_block_codes(scales: torch.Tensor, global_scale: float) -> torch.Tensor:
    """fp32 block scales (e4m3 * g, as block_scales computed them) -> the E4M3 codes (float8_e4m3fn), checked exact."""
    g = torch.tensor(global_scale, dtype=torch.float32, device=scales.device)
    e = (scales.float() / g).to(torch.float8_e4m3fn)
    if not torch.equal(e.float() * g, scales.float()):
        raise ValueError("block scales are not E4M3 codes times the global scale (wrong global_scale?)")
    return e


def swizzle_128x4(scale: torch.Tensor) -> torch.Tensor:
    """vLLM's swizzle_blockscale without its device move: [M, K] -> zero-padded [round_up(M, 128),
    round_up(K, 4)] in the tcgen05 128x4 scale-factor layout."""
    m, k = scale.shape
    mp, kp = _round_up(m, 128), _round_up(k, 4)
    padded = torch.zeros(mp, kp, dtype=scale.dtype, device=scale.device)
    padded[:m, :k] = scale
    return padded.reshape(mp // 128, 4, 32, kp // 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(mp, kp)


class VllmFp8Op:
    """W8A8 FP8: E4M3 weights [N, K] with per-row fp32 scales; activations per token, dynamic."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device):
        n, k = codes.shape
        if n % 16 or k % 16:
            raise ValueError(f"cutlass_scaled_mm needs N, K multiples of 16, got {n}x{k}")
        self.n, self.k = n, k
        w = codes.to(device).contiguous().view(torch.float8_e4m3fn)
        self.w_t = w.t()  # [K, N], column-major: the layout cutlass_scaled_mm takes for B
        self.ws = scales.float().reshape(n, 1).contiguous().to(device)
        self.nbytes = w.numel() + self.ws.numel() * 4

    prequant = "fp8_token"  # gemm_q takes activations a producer kernel already quantised (ops/act_quant.py)

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm import _custom_ops as ops

        shape = x.shape
        x2 = x.reshape(-1, self.k)
        xq, xs = ops.scaled_fp8_quant(x2, use_per_token_if_dynamic=True)
        out = ops.cutlass_scaled_mm(xq, self.w_t, xs, self.ws, x.dtype, bias=bias)
        return out.view(*shape[:-1], self.n)

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """xq [M, K] E4M3 codes and xs [M, 1] fp32 per-token scales (scaled_fp8_quant's outputs) -> [M, N]."""
        from vllm import _custom_ops as ops

        return ops.cutlass_scaled_mm(xq, self.w_t, xs, self.ws, out_dtype, bias=bias)


class CublasFp8Op(VllmFp8Op):
    """VllmFp8Op's operands and scales through cuBLAS. Faster than vLLM's CUTLASS kernel on the wide-K layers (prefix
    `down`, SigLIP `fc2`) beyond about 256 rows: 62 against 120 us for `down` at 384 rows (results/phase0_gemm.json)."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device):
        super().__init__(codes, scales, device)
        self.ws_t = self.ws.t().contiguous()  # [1, N]

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm import _custom_ops as ops

        xq, xs = ops.scaled_fp8_quant(x.reshape(-1, self.k), use_per_token_if_dynamic=True)
        return self.gemm_q(xq, xs, bias, x.dtype).view(*x.shape[:-1], self.n)

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        out = torch._scaled_mm(xq, self.w_t, scale_a=xs.reshape(-1, 1), scale_b=self.ws_t, out_dtype=out_dtype)
        return out if bias is None else out + bias


class BestFp8Op(CublasFp8Op):
    """cuBLAS for wide-K layers with many rows, vLLM's CUTLASS kernel otherwise. The row count is static inside a captured
    graph, so the choice is made once, at capture."""

    WIDE_K, MANY_ROWS = 4096, 256

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        cls = CublasFp8Op if self.k >= self.WIDE_K and xq.shape[0] > self.MANY_ROWS else VllmFp8Op
        return cls.gemm_q(self, xq, xs, bias, out_dtype)


class VllmNvfp4Op:
    """W4A4 NVFP4: packed E2M1 weights with swizzled E4M3 block scales and the global scale g (alpha = g_x * g_w);
    the activation global scale is computed per call (amax / 2688)."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, global_scale: float, device):
        n, k = codes.shape
        self.n, self.k = n, k
        self.np_, self.kp = _round_up(n, 32), _round_up(k, 32)
        packed = torch.zeros(self.np_, self.kp // 2, dtype=torch.uint8, device=device)
        packed[:n, : k // 2] = pack_e2m1(codes.to(device))
        e4m3 = torch.zeros(self.np_, self.kp // 16, dtype=torch.float8_e4m3fn, device=device)
        e4m3[:n, : k // 16] = nvfp4_block_codes(scales.to(device), global_scale)
        self.w = packed
        self.wsf = swizzle_128x4(e4m3)
        self.g_w = torch.tensor([global_scale], dtype=torch.float32, device=device)
        self.nbytes = self.w.numel() + self.wsf.numel()

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm import _custom_ops as ops

        shape = x.shape
        x2 = x.reshape(-1, self.k)
        g_x = (x2.abs().amax().float() / NVFP4_MAX).clamp(min=1e-12).reshape(1)
        xq, xsf = ops.scaled_fp4_quant(x2, 1.0 / g_x, padded_n=self.kp if self.kp != self.k else None)
        out = ops.cutlass_scaled_fp4_mm(xq, self.w, xsf, self.wsf, g_x * self.g_w, x.dtype)
        if self.np_ != self.n:
            out = out[:, : self.n]
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], self.n)


class QuackNvfp4Op:
    """W4A4 NVFP4 through QuACK's block-scaled GEMM, the weight operand wrapped from the artifact's codes. The packed
    operand needs K / 2 divisible by 16, so K is padded to a multiple of 32 with zero blocks (SigLIP fc2: 4304 ->
    4320). split_k: CTAs per output tile along K (SERIAL mode: partial sums in a fixed order, repeatable).
    PI05_NVFP4_SPLITK=S[:MODE] sets it for wide-K layers (prefix `down`: 26.8 us with 4:PARALLEL against 34.1 for FP8 at
    192 rows, results/gemm_split_k.json; PARALLEL adds the partial sums in arrival order)."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, global_scale: float, device, split_k: int = 1):
        from quack.blockscaled.operand import BlockScaledOperand
        from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

        n, k = codes.shape
        spec = os.environ.get("PI05_NVFP4_SPLITK", "").partition(":")
        self.split_mode = "SERIAL"
        if spec[0] and k >= 4096:
            split_k, self.split_mode = int(spec[0]), spec[2] or "SERIAL"
        self.n, self.k, self.kp, self.split_k = n, k, _round_up(k, 32), split_k
        codes, scales = codes.to(device), scales.to(device)
        if self.kp != k:
            codes = F.pad(codes, (0, self.kp - k))
            scales = F.pad(scales, (0, (self.kp - k) // 16), value=global_scale)  # E4M3 code 1.0 on zero blocks
        packed = pack_e2m1(codes).view(torch.float4_e2m1fn_x2)
        e4m3 = nvfp4_block_codes(scales, global_scale)
        sf = pack_scale_2d_to_blocked_contig(e4m3.view(1, n, self.kp // 16)).squeeze(0)
        pts = torch.tensor([global_scale], dtype=torch.float32, device=device)
        self.b = BlockScaledOperand.from_parts(packed, sf, "nvfp4", per_tensor_scale=pts).mT
        self.nbytes = packed.numel() + sf.numel()

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from quack.blockscaled.operand import BlockScaledOperand
        from quack.gemm_config import SplitKMode
        from quack.gemm_interface import gemm

        shape = x.shape
        x2 = x.reshape(-1, self.k)
        pts = (x2.abs().amax().float() / NVFP4_MAX).clamp(min=1e-12).reshape(1)
        if self.kp != self.k:
            x2 = F.pad(x2, (0, self.kp - self.k))
        a = BlockScaledOperand.quantize(x2, "nvfp4", per_tensor_scale=pts)
        out = gemm(a, self.b, tuned=False, split_k=self.split_k, split_k_mode=getattr(SplitKMode, self.split_mode))
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], self.n)


PROVIDERS = {
    ("vllm", "fp8_channel"): VllmFp8Op,
    ("cublas", "fp8_channel"): CublasFp8Op,
    ("best", "fp8_channel"): BestFp8Op,
    ("vllm", "nvfp4"): VllmNvfp4Op,
    ("quack", "nvfp4"): QuackNvfp4Op,
}
ACT_OF = {"fp8_channel": "fp8_token", "nvfp4": "nvfp4"}  # the activation quantisation each weight kernel applies


def make_op(provider: str, fmt: str, codes: torch.Tensor, scales: torch.Tensor, info: dict, device):
    cls = PROVIDERS.get((provider, fmt))
    if cls is None:
        return None
    if fmt == "nvfp4":
        if "global_scale" not in info:
            raise ValueError("nvfp4 tensor without global_scale: recalibrate (scripts/calibrate_quant.py)")
        return cls(codes, scales, info["global_scale"], device)
    return cls(codes, scales, device)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """[..., K] int8 codes in [-8, 7] -> [..., K / 2] uint8 two's-complement nibbles, element 2i in the low nibble."""
    c = codes.to(torch.int16) & 0xF
    return (c[..., 0::2] | (c[..., 1::2] << 4)).to(torch.uint8)


SKINNY_WFMT = {"fp8_channel": 1, "int4_g128": 2}


@dataclasses.dataclass
class SkinnyWeight:
    data: torch.Tensor  # float8_e4m3fn [rows, K] | uint8 [rows, K / 2]
    scales: torch.Tensor  # fp32 [rows] | [rows, K / 128]
    fmt: str
    k: int
    rope: "SkinnyWeight | None" = None  # expert qkv: a row-permuted twin for the split-K RoPE epilogue

    def permuted(self, perm: torch.Tensor) -> "SkinnyWeight":
        """The same weight with rows reordered (codes and their scales together)."""
        perm = perm.to(self.data.device)
        data = self.data.view(torch.uint8).index_select(0, perm).view(self.data.dtype)
        return SkinnyWeight(data.contiguous(), self.scales.index_select(0, perm).contiguous(), self.fmt, self.k)

    @property
    def wfmt(self) -> int:
        return SKINNY_WFMT[self.fmt]

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size() + self.scales.numel() * 4

    @classmethod
    def from_codes(cls, codes: torch.Tensor, scales: torch.Tensor, fmt: str, device) -> "SkinnyWeight":
        rows, k = codes.shape
        codes = codes.to(device)
        if fmt == "fp8_channel":
            data = codes.contiguous().view(torch.float8_e4m3fn)
            sc = scales.float().reshape(rows).contiguous().to(device)
        elif fmt == "int4_g128":
            data = pack_int4(codes).contiguous()
            sc = scales.float().reshape(rows, k // 128).contiguous().to(device)
        else:
            raise ValueError(f"no skinny kernel for {fmt}")
        return cls(data, sc, fmt, k)


class KernelMethod:
    """A vLLM linear quant_method that runs `op` (the layer's own weight is not read)."""

    def __init__(self, op):
        self.op = op

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.op(x, bias)
