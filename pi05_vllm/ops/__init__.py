"""Custom Triton & low-bit CUDA kernels for π0.5 inference (AOT verified with 0 spills across sm_87/89/110/120).

Modules are imported lazily by callers so CPU-only and AOT workflows avoid unnecessary kernel compilation:
  - `w4a8.py`           Split-K Triton GEMMs: `fp8_gemm` (W8A8), `lin4_gemm` (4.5-bit W4A8), `int4_w4a16_gemm` (W4A16).
  - `int8_gemm.py`      Native Ampere/Orin W8A8 INT8 Tensor-Core GEMM (`int8_gemm`) and fused INT8 activation quantizers.
  - `quant_linear.py`   Quantized linear op wrappers (`TritonFp8Op`, `CublasFp8Op`, `Lin4W4A8Op`, `Int4W4A16Op`, `Int8W8A8Op`, NVFP4, `SkinnyWeight`).
  - `skinny_gemm.py`    15-row weight-streaming split-K GEMM for the Action Expert (bf16/FP8/int4, fused GeGLU & RoPE stash).
  - `vit_kernels.py`    SigLIP LayerNorm (+ FP8 token quant), Triton ViT attention, and fused bias/GELU/residual GEMM.
  - `dense_attn.py`     Bidirectional Gemma prefix attention (pure Triton default; optional FA2/SDPA).
  - `expert_attn.py`    Action-expert cross/self attention over `kv_stash[0 : P + H]` with SM-safe cooperative reduction.
  - `rope_stash.py`     Fused fp32 RoPE + in-place K/V stash write (`rope_stash_direct`, `rope_stash_kv_only`).
  - `prefix_kernels.py` Fused `add_rmsnorm` and `gelu_mul` for the Gemma prefix.
  - `act_quant.py`      Fused `add_rmsnorm_fp8` and `gelu_mul_fp8` emitting per-token E4M3 activations.
  - `fused_adarms.py`   Fused gated residual + adaptive RMSNorm for the Action Expert.
  - `l2_prefetch.py`    Side-stream L2 weight prefetcher (`evict_last`) for discrete GPUs.
  - `bridge_kernels.py` Experimental K/V bridge update kernel (`prepared.py`).
  - `back_kernels.py`   Experimental backward-pass kernels (`derivative_lane.py`).
"""
