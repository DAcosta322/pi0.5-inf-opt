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
    """VllmFp8Op's operands and scales through cuBLAS (`torch._scaled_mm`), using pure-Triton `vit_kernels.token_quant`
    for dynamic activation quantisation (zero vLLM dependency). Faster than vLLM's CUTLASS kernel on wide-K layers."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device):
        super().__init__(codes, scales, device)
        self.ws_t = self.ws.t().contiguous()  # [1, N]

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.vit_kernels import token_quant

        xq, xs = token_quant(x.reshape(-1, self.k).contiguous())
        return self.gemm_q(xq, xs, bias, x.dtype).view(*x.shape[:-1], self.n)

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        out = torch._scaled_mm(xq, self.w_t, scale_a=xs.reshape(-1, 1), scale_b=self.ws_t, out_dtype=out_dtype)
        return out if bias is None else out + bias


class TritonFp8Op(VllmFp8Op):
    """Pure-Triton W8A8 FP8 GEMM via ops/vit_kernels.vit_gemm (zero vLLM dependency; supports fused epilogues)."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device):
        super().__init__(codes, scales, device)
        self.w_row = self.w_t.t().contiguous()  # [N, K] row-major E4M3
        self.ws_1d = self.ws.view(-1).contiguous()

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.vit_kernels import token_quant

        xq, xs = token_quant(x.reshape(-1, self.k).contiguous())
        return self.gemm_q(xq, xs, bias, x.dtype).view(*x.shape[:-1], self.n)

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self.k >= 2048 and self.k % 128 == 0 and out_dtype == torch.bfloat16:
            from pi05_vllm.ops.w4a8 import DEFAULT_W4, TUNED_W4, TUNED_W4_SMALL, fp8_gemm

            m = xq.shape[0]
            cfg = TUNED_W4_SMALL.get((self.n, self.k)) if m <= 256 else None
            if cfg is None:
                cfg = TUNED_W4.get((self.n, self.k), DEFAULT_W4)
                if m <= 256 and cfg.split == 1:
                    if self.k >= 8192 and self.k % (cfg.block_k * 4) == 0:
                        cfg = cfg._replace(split=4)
                    elif self.k >= 2048 and self.k % (64 * 2) == 0:
                        cfg = cfg._replace(block_k=64, split=2)
            return fp8_gemm(xq, xs.reshape(-1), self.w_row, self.ws_1d, cfg, bias=bias)
        from pi05_vllm.ops.vit_kernels import vit_gemm

        return vit_gemm(xq, self.w_row, a_scale=xs.reshape(-1), w_scale=self.ws_1d, bias=bias)


class BestFp8Op(CublasFp8Op):
    """cuBLAS for wide-K layers with many rows, vLLM's CUTLASS kernel otherwise (falls back to cuBLAS when vLLM is absent)."""

    WIDE_K, MANY_ROWS = 4096, 256

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        try:
            import vllm._custom_ops  # noqa: F401
            has_vllm = True
        except ImportError:
            has_vllm = False
        cls = CublasFp8Op if (not has_vllm or (self.k >= self.WIDE_K and xq.shape[0] > self.MANY_ROWS)) else VllmFp8Op
        return cls.gemm_q(self, xq, xs, bias, out_dtype)


class Lin4W4A8Op:
    """Pure-Triton W4A8 (`lin4` 4.5-bit weights + dynamic per-token FP8 E4M3 activations) for SM89 / SM110 / SM120.
    Pads K to a multiple of 128 when needed (e.g. SigLIP fc2 4304 -> 4352) so split-K and tile loops stay unmasked."""

    prequant = "fp8_token"

    def __init__(self, words: torch.Tensor, bases: torch.Tensor, scales: torch.Tensor, n: int, k: int, device):
        self.n, self.k = n, k
        self.kp = _round_up(k, 128)
        self.words = words.to(device).contiguous()
        self.bases = bases.to(device).contiguous()
        self.ws = scales.float().reshape(n).contiguous().to(device)
        if self.kp != k:
            # Pad K with zero-magnitude blocks (base=0, nibbles=0 -> E4M3 0.0).
            self.words = F.pad(self.words, (0, (self.kp - k) // 8))
            self.bases = F.pad(self.bases, (0, (self.kp - k) // 16))
        self.nbytes = self.words.numel() * 4 + self.bases.numel() + self.ws.numel() * 4

    @classmethod
    def from_artifact(cls, codes: torch.Tensor, scales: torch.Tensor, device) -> "Lin4W4A8Op":
        """From stored lin4 artifact tensors: codes is uint8 [N, K] (nibbles), scales is fp32 [N, K/16 + 1]
        (bases | row_scale)."""
        from pi05_vllm.ops.w4a8 import lin4_pack

        n, k = codes.shape
        assert scales.shape == (n, k // 16 + 1), (codes.shape, scales.shape)
        nib = codes.to(device)
        bases = scales[:, :-1].round().to(torch.uint8).to(device)
        ws = scales[:, -1].float().to(device)
        return cls(lin4_pack(nib), bases, ws, n, k, device)

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None, *, gelu: bool = False,
                 residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.vit_kernels import token_quant

        shape = x.shape
        x2 = x.reshape(-1, self.k).contiguous()
        xq, xs = token_quant(x2)
        y = self.gemm_q(xq, xs, bias=bias, gelu=gelu, residual=residual, out=out)
        return y.view(*shape[:-1], self.n) if out is None else y

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, bias: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.bfloat16, *, gelu: bool = False,
               residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.w4a8 import lin4_gemm

        if self.kp != self.k and xq.shape[1] == self.k:
            xq = F.pad(xq, (0, self.kp - self.k))
        return lin4_gemm(xq, xs.reshape(-1), self.words, self.bases, self.ws,
                         bias=bias, gelu=gelu, residual=residual, out=out)


class Int4W4A16Op:
    """Pure-Triton W4A16 (`int4_g128` weights + bf16/fp16 activations) for SM87 Orin and universal fallback."""

    prequant = None

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device):
        n, k = codes.shape
        self.n, self.k = n, k
        self.kp = _round_up(k, 128)
        if self.kp != k:
            codes = F.pad(codes, (0, self.kp - k))
            scales = F.pad(scales, (0, (self.kp - k) // 128), value=1.0)
        self.packed = pack_int4(codes.to(device)).contiguous()
        self.scales = scales.float().reshape(n, self.kp // 128).contiguous().to(device)
        self.nbytes = self.packed.numel() + self.scales.numel() * 4

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None, *, gelu: bool = False,
                 residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.w4a8 import int4_w4a16_gemm

        shape = x.shape
        x2 = x.reshape(-1, self.k).contiguous()
        if self.kp != self.k:
            x2 = F.pad(x2, (0, self.kp - self.k))
        y = int4_w4a16_gemm(x2, self.packed, self.scales, bias=bias, gelu=gelu, residual=residual, out=out)
        return y.view(*shape[:-1], self.n) if out is None else y


class Int8W8A8Op:
    """W8A8 INT8 Tensor-Core op for Ampere (`sm_86`/`sm_87` Jetson AGX Orin) and newer GPUs.

    Weights are stored as symmetric signed `int8` `[N, K]` with fp32 per-row scales `[N]`; activations are
    quantized dynamically per token (`prequant = "int8_token"`). Supports fused bias, tanh-GELU, and residual
    epilogues via `ops/int8_gemm.py`.
    """

    prequant = "int8_token"

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device, bias: torch.Tensor | None = None):
        n, k = codes.shape
        self.n, self.k = n, k
        self.kp = _round_up(k, 64)
        w = codes.to(device=device, dtype=torch.int8).contiguous()
        if self.kp != k:
            w = F.pad(w, (0, self.kp - k))
        self.w = w
        self.ws = scales.float().reshape(n).contiguous().to(device)
        self.bias = bias.to(device=device, dtype=torch.bfloat16).contiguous() if bias is not None else None
        self.nbytes = self.w.numel() + self.ws.numel() * 4 + (0 if self.bias is None else self.bias.numel() * 2)

    def gemm_q(
        self,
        xq: torch.Tensor,
        xs: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gelu: bool = False,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from pi05_vllm.ops.int8_gemm import int8_gemm

        if self.kp != xq.shape[1]:
            xq = F.pad(xq, (0, self.kp - xq.shape[1]))
        b = self.bias if bias is None else bias
        return int8_gemm(xq, xs.reshape(-1), self.w, self.ws, bias=b, gelu=gelu, residual=residual, out=out)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gelu: bool = False,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from pi05_vllm.ops.int8_gemm import int8_token_quant

        shape = x.shape
        xq, xs = int8_token_quant(x.reshape(-1, self.k).contiguous())
        y = self.gemm_q(xq, xs, bias=bias, gelu=gelu, residual=residual, out=out)
        return y.view(*shape[:-1], self.n) if out is None else y


class Int4W4A8Int8Op:
    """Universal W4A8-INT8 Tensor-Core op (`int4_g128` 4.25-bit weights x dynamic `int8_token` activations).

    Unpacks 4-bit signed nibbles directly to `int8` in registers and runs native `s8 x s8 -> s32` Tensor-Core
    MMA across Jetson AGX Orin (`sm_87`, 85 TOPS), Ada (`sm_89`), Thor (`sm_110`), and Blackwell (`sm_120`).
    """

    prequant = "int8_token"

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, device, bias: torch.Tensor | None = None):
        n, k = codes.shape
        self.n, self.k = n, k
        self.kp = _round_up(k, 128)
        if self.kp != k:
            codes = F.pad(codes, (0, self.kp - k))
            scales = F.pad(scales, (0, (self.kp - k) // 128), value=1.0)
        self.packed = pack_int4(codes.to(device)).contiguous()
        self.scales = scales.float().reshape(n, self.kp // 128).contiguous().to(device)
        self.bias = bias.to(device=device, dtype=torch.bfloat16).contiguous() if bias is not None else None
        self.nbytes = (
            self.packed.numel() + self.scales.numel() * 4 + (0 if self.bias is None else self.bias.numel() * 2)
        )

    def gemm_q(
        self,
        xq: torch.Tensor,
        xs: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gelu: bool = False,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from pi05_vllm.ops.int8_gemm import int4_w4a8_int8_gemm

        if self.kp != xq.shape[1]:
            xq = F.pad(xq, (0, self.kp - xq.shape[1]))
        b = self.bias if bias is None else bias
        return int4_w4a8_int8_gemm(xq, xs.reshape(-1), self.packed, self.scales, bias=b, gelu=gelu, residual=residual, out=out)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gelu: bool = False,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from pi05_vllm.ops.int8_gemm import int8_token_quant

        shape = x.shape
        xq, xs = int8_token_quant(x.reshape(-1, self.k).contiguous())
        y = self.gemm_q(xq, xs, bias=bias, gelu=gelu, residual=residual, out=out)
        return y.view(*shape[:-1], self.n) if out is None else y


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
        elif split_k == 1 and k >= 8192 and torch.cuda.get_device_properties(device).multi_processor_count >= 100:
            # Wide-K Gemma down_proj (N=2048, K=16384) under-fills 188-SM RTX PRO 6000 at split_k=1; deterministic SERIAL
            # split_k=4 cuts down_proj ~45 us -> ~27 us (~0.27 ms/call saved).
            split_k = 4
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
    ("triton", "fp8_channel"): TritonFp8Op,
    ("best", "fp8_channel"): BestFp8Op,
    ("vllm", "nvfp4"): VllmNvfp4Op,
    ("quack", "nvfp4"): QuackNvfp4Op,
    ("best", "nvfp4"): VllmNvfp4Op,
    ("triton", "lin4"): Lin4W4A8Op,
    ("best", "lin4"): Lin4W4A8Op,
    ("vllm", "lin4"): Lin4W4A8Op,
    ("cublas", "lin4"): Lin4W4A8Op,
    ("triton", "int4_g128"): Int4W4A16Op,
    ("best", "int4_g128"): Int4W4A16Op,
    ("w4a16", "int4_g128"): Int4W4A16Op,
    ("triton", "int8_channel"): Int8W8A8Op,
    ("best", "int8_channel"): Int8W8A8Op,
    ("w4a16", "int8_channel"): Int8W8A8Op,
}
ACT_OF = {
    "fp8_channel": "fp8_token",
    "int8_channel": "int8_token",
    "nvfp4": "nvfp4",
    "lin4": "fp8_token",
    "int4_g128": None,
}


def make_op(provider: str, fmt: str, codes: torch.Tensor, scales: torch.Tensor, info: dict, device):
    cls = PROVIDERS.get((provider, fmt))
    if cls is None:
        return None
    if fmt == "nvfp4":
        if "global_scale" not in info:
            raise ValueError("nvfp4 tensor without global_scale: recalibrate (scripts/calibrate_quant.py)")
        return cls(codes, scales, info["global_scale"], device)
    if fmt == "lin4":
        return cls.from_artifact(codes, scales, device)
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
