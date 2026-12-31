"""Direct safetensors + quantization-artifact loader for the standalone edge runtime (zero vLLM dependency).

Loads ONLY the tensors needed by the active preset directly into packed GPU operands without allocating full bf16
duplicates of quantized layers, cutting GPU/unified-RAM footprint from ~6.5-20 GB down to ~1.7-3.2 GB.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from typing import Any

import torch
import torch.nn.functional as F

from pi05_vllm.arch_profiles import ArchProfile, detect_profile
from pi05_vllm.codec import load_hf_config_dict
from pi05_vllm.flow import posemb_sincos
from pi05_vllm.lossy import LossyConfig
from pi05_vllm.ops.quant_linear import (
    CublasFp8Op,
    Int4W4A8Int8Op,
    Int4W4A16Op,
    Int8W8A8Op,
    Lin4W4A8Op,
    QuackNvfp4Op,
    SkinnyWeight,
    TritonFp8Op,
    VllmNvfp4Op,
    _round_up,
)
from pi05_vllm.ops.skinny_gemm import qkv_rope_permutation
from pi05_vllm.ops.vit_kernels import FC2_PAD
from pi05_vllm.quant_apply import CheckpointReader, artifact_raw
from pi05_vllm.quant_formats import decode
from pi05_vllm.sampler import Schedule, get_schedule

VT = "vision_tower.vision_model."


@dataclasses.dataclass
class Bf16LinearOp:
    """Unquantized bf16 linear (supports optional bias, gelu, residual for SigLIP/prefix)."""

    weight: torch.Tensor
    bias: torch.Tensor | None = None
    prequant: str | None = None

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None = None, *, gelu: bool = False,
                 residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.vit_kernels import vit_gemm

        b = self.bias if bias is None else bias
        if gelu or residual is not None or out is not None:
            return vit_gemm(x, self.weight, bias=b, gelu=gelu, residual=residual, out=out)
        return F.linear(x, self.weight, b)


@dataclasses.dataclass
class Fp8VitLinearOp:
    """Row-major E4M3 FP8 SigLIP linear executed via pure-Triton `vit_kernels.vit_gemm` (fused bias/GELU/residual)."""

    w_row: torch.Tensor    # [N, K] float8_e4m3fn
    ws: torch.Tensor       # [N] fp32
    bias: torch.Tensor | None
    n: int
    k: int
    prequant: str = "fp8_token"

    def gemm_q(self, xq: torch.Tensor, xs: torch.Tensor, *, gelu: bool = False,
               residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from pi05_vllm.ops.vit_kernels import vit_gemm

        return vit_gemm(xq, self.w_row, a_scale=xs.reshape(-1), w_scale=self.ws, bias=self.bias,
                        gelu=gelu, residual=residual, out=out)


@dataclasses.dataclass
class EdgeSiglipLayer:
    """Packed GPU weights for one SigLIP-So400M vision encoder layer."""

    ln1_w: torch.Tensor       # [1152] bf16 LayerNorm1 weight
    ln1_b: torch.Tensor       # [1152] bf16 LayerNorm1 bias
    qkv: Any                  # [3456, 1152] Bf16 / FP8 / Lin4 / Int8 / W4A8-INT8 / NVFP4 op
    qkv_bias: torch.Tensor    # [3456] bf16 fused Q|K|V bias
    o: Any                    # [1152, 1152] attention output projection op
    o_b: torch.Tensor         # [1152] bf16 attention output bias
    ln2_w: torch.Tensor       # [1152] bf16 LayerNorm2 weight
    ln2_b: torch.Tensor       # [1152] bf16 LayerNorm2 bias
    fc1: Any                  # [4304 or 4352, 1152] MLP up projection op
    fc1_bias: torch.Tensor    # [4304 or 4352] bf16 MLP up bias
    fc2: Any                  # [1152, 4304 or 4352] MLP down projection op
    fc2_bias: torch.Tensor    # [1152] bf16 MLP down bias
    padded_fc2: bool = False  # True when fc1 N / fc2 K were zero-padded 4304 -> 4352 at load time


@dataclasses.dataclass
class EdgePrefixLayer:
    """Packed GPU weights for one PaliGemma-2B bidirectional prefix layer."""

    kv_only: bool                     # True for SwiftKV-style tail layers (only K/V projected into kv_stash)
    pre_w32: torch.Tensor             # [2048] fp32 RMSNorm weight (pre-shifted by +1.0)
    qkv: Any                          # [2560, 2048] op if full, [512, 2048] bf16 tensor if standalone kv_only, else None
    post_w32: torch.Tensor | None = None  # [2048] fp32 post-attn RMSNorm weight (+1.0)
    o: Any = None                         # [2048, 2048] attention output op
    gate_up: Any = None                   # [32768 or 16384, 2048] fused gate|up MLP linear op
    down: Any = None                      # [2048, 16384 or 8192] MLP down linear op


@dataclasses.dataclass
class EdgeExpertLayer:
    """Packed GPU weights for one 15-row Action Expert layer (bf16 Tensor or SkinnyWeight)."""

    qkv: Any      # [2560, 1024] bf16 Tensor or SkinnyWeight (row-permuted when profile.splitk_rope=True)
    o: Any        # [1024, 2048] bf16 Tensor or SkinnyWeight
    gate_up: Any  # [8192, 1024] bf16 Tensor or SkinnyWeight (fused gate|up)
    down: Any     # [1024, 4096] bf16 Tensor or SkinnyWeight


@dataclasses.dataclass
class EdgeWeights:
    """Complete GPU weight bundle owned by a single `EdgeEngine` instance (zero vLLM)."""

    config: Any
    profile: ArchProfile
    lossy: LossyConfig
    schedule: Schedule
    head: Any | None
    head_noise: float
    head_noise_vec: torch.Tensor | None
    # SigLIP vision tower + multimodal projector
    patch_w32: torch.Tensor           # [1152, 3, P, P] fp32 patch conv weight (fallback path)
    patch_w_nhwc_bf16: torch.Tensor   # [1152, K_PAD] bf16 (dy, dx, ch) weight for single-kernel Triton patch_embed
    patch_b32: torch.Tensor           # [1152] fp32 patch conv bias
    pos_emb32: torch.Tensor           # [256, 1152] fp32 learned patch positions
    vit_layers: list[EdgeSiglipLayer]
    post_ln_w: torch.Tensor           # [1152] bf16 post-encoder LayerNorm weight
    post_ln_b: torch.Tensor           # [1152] bf16 post-encoder LayerNorm bias
    proj: Any                         # [2048, 1152] vision -> Gemma projector op
    proj_b: torch.Tensor              # [2048] bf16 vision -> Gemma projector bias
    # PaliGemma prefix
    embed_tokens: torch.Tensor        # [vocab, 2048] bf16 text token embeddings
    normalizer: torch.Tensor          # scalar bf16 sqrt(hidden_size)
    prefix_layers: list[EdgePrefixLayer]
    tail_kv_start: int | None         # first layer index of fused contiguous KV-only tail (or None)
    tail_kv_w: torch.Tensor | None    # [n_tail * 2 * head_dim, hidden] bf16 norm-folded KV-only tail projection
    tail_ones_w32: torch.Tensor | None  # [hidden] fp32 ones for fused tail RMSNorm
    # Flow-matching Action Expert
    expert_layers: list[EdgeExpertLayer]
    action_in_w32: torch.Tensor       # [1024, action_dim] fp32 action input projection
    action_in_b32: torch.Tensor       # [1024] fp32 action input bias
    action_out_w: torch.Tensor        # [action_dim, 1024] bf16 velocity output projection
    action_out_b: torch.Tensor        # [action_dim] bf16 velocity output bias
    ada_table: torch.Tensor           # [num_steps, 2*num_layers + 1, 3, 1024] precomputed adaRMS modulations
    # Footprint & quantization summary
    weight_bytes: int
    quant_summary: dict[str, Any]


def _compute_ada_table(reader: CheckpointReader, n_layers: int, width: int, times: tuple[float, ...],
                       device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute [len(times), 2*n_layers+1, 3, width] on CPU in exact fp32 (no TF32, matches JAX), then discard
    the 240 MB modulation Dense layers so they never occupy GPU or persistent host RAM."""
    t = torch.tensor(times, dtype=torch.float32)
    emb = posemb_sincos(t, width)
    w_in = reader.get("expert.time_mlp_in.weight", torch.float32)
    b_in = reader.get("expert.time_mlp_in.bias", torch.float32)
    w_out = reader.get("expert.time_mlp_out.weight", torch.float32)
    b_out = reader.get("expert.time_mlp_out.bias", torch.float32)
    cond = F.silu(F.linear(F.silu(F.linear(emb, w_in, b_in)), w_out, b_out)).to(device=device, dtype=dtype)
    names = [f"expert.layers.{i}.{ln}.dense" for i in range(n_layers)
             for ln in ("input_layernorm", "post_attention_layernorm")] + ["expert.norm.dense"]
    out = torch.empty(len(times), len(names), 3, width, dtype=dtype, device=device)
    for j, base in enumerate(names):
        w = reader.get(base + ".weight", dtype).to(device=device)
        b = reader.get(base + ".bias", dtype).to(device=device)
        out[:, j] = F.linear(cond, w, b).view(len(times), 3, width)
    return out


def _read_fused(reader: CheckpointReader, prefix: str, parts: tuple[str, ...], suffix: str,
                dtype: torch.dtype) -> torch.Tensor:
    return torch.cat([reader.get(f"{prefix}.{p}.{suffix}", dtype) for p in parts], dim=0)


def _build_prefix_op(pname: str, raw: dict, profile: ArchProfile, device: torch.device, dtype: torch.dtype,
                     fallback_w: torch.Tensor | None = None, *, fake_kernels: bool = False):
    """Build the architecture-appropriate linear op for a prefix MLP weight."""
    if pname not in raw:
        assert fallback_w is not None
        return Bf16LinearOp(fallback_w.to(device=device, dtype=dtype).contiguous())
    codes, scales, info = raw[pname]
    fmt = info["format"]
    if fake_kernels:
        return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous())
    if fmt == "fp8_channel":
        if not profile.supports_fp8:
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous())
        prov = os.environ.get("PI05_EDGE_FP8_PROVIDER") or profile.fp8_provider
        if prov == "triton":
            return TritonFp8Op(codes, scales, device)
        if prov == "cublas":
            return CublasFp8Op(codes, scales, device)
        return CublasFp8Op(codes, scales, device)
    if fmt == "lin4":
        if not profile.supports_fp8:
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous())
        return Lin4W4A8Op.from_artifact(codes, scales, device)
    if fmt == "int4_g128":
        if info.get("act_fmt") == "int8_token":
            return Int4W4A8Int8Op(codes, scales, device)
        return Int4W4A16Op(codes, scales, device)
    if fmt == "int8_channel":
        return Int8W8A8Op(codes, scales, device)
    if fmt == "nvfp4":
        if not profile.supports_nvfp4:
            # Running a Blackwell NVFP4 artifact on SM89/SM87: dequantize safely to bf16 (or raise clearly).
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous())
        # Prefer QuACK when installed (no vLLM dependency), else vLLM CUTLASS NVFP4.
        try:
            import quack  # noqa: F401
            return QuackNvfp4Op(codes, scales, info["global_scale"], device)
        except ImportError:
            return VllmNvfp4Op(codes, scales, info["global_scale"], device)
    raise ValueError(f"edge loader: unsupported prefix quant format {fmt!r} for {pname}")


def _build_vit_op(pname: str, bias: torch.Tensor, raw: dict, profile: ArchProfile, device: torch.device,
                  dtype: torch.dtype, fallback_w: torch.Tensor | None = None, *, fake_kernels: bool = False):
    """Build the SigLIP linear op (FP8, lin4 W4A8, int4_g128 W4A16, NVFP4, or BF16)."""
    if pname not in raw:
        assert fallback_w is not None
        return Bf16LinearOp(fallback_w.to(device=device, dtype=dtype).contiguous(), bias=bias), bias
    codes, scales, info = raw[pname]
    fmt = info["format"]
    if fake_kernels:
        return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous(), bias=bias), bias
    if fmt == "fp8_channel":
        if not profile.supports_fp8:
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous(), bias=bias), bias
        w_row = codes.to(device).contiguous().view(torch.float8_e4m3fn)
        ws = scales.float().reshape(-1).contiguous().to(device)
        return Fp8VitLinearOp(w_row, ws, bias, w_row.shape[0], w_row.shape[1]), bias
    if fmt == "lin4":
        if not profile.supports_fp8:
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous(), bias=bias), bias
        return Lin4W4A8Op.from_artifact(codes, scales, device), bias
    if fmt == "int4_g128":
        if info.get("act_fmt") == "int8_token":
            return Int4W4A8Int8Op(codes, scales, device, bias=bias), bias
        return Int4W4A16Op(codes, scales, device), bias
    if fmt == "int8_channel":
        return Int8W8A8Op(codes, scales, device, bias=bias), bias
    if fmt == "nvfp4":
        if not profile.supports_nvfp4:
            return Bf16LinearOp(decode(codes, scales, fmt, dtype).to(device).contiguous(), bias=bias), bias
        try:
            import quack  # noqa: F401
            return QuackNvfp4Op(codes, scales, info["global_scale"], device), bias
        except ImportError:
            return VllmNvfp4Op(codes, scales, info["global_scale"], device), bias
    raise ValueError(f"edge loader: unsupported SigLIP quant format {fmt!r} for {pname}")


def _pad_vit_fp8_mlp(fc1: Fp8VitLinearOp, fc2: Fp8VitLinearOp, b1: torch.Tensor) -> tuple[Fp8VitLinearOp, Fp8VitLinearOp, torch.Tensor]:
    """Zero-pad SigLIP fp8 fc1 N and fc2 K from 4304 -> 4352 (PI05_VIT_FC2_PAD) at load time (bit-exact)."""
    i, d = fc1.w_row.shape
    p = FC2_PAD
    if i != 4304:
        return fc1, fc2, b1
    dev = fc1.w_row.device
    w1p = torch.zeros(p, d, dtype=fc1.w_row.dtype, device=dev)
    w1p[:i].copy_(fc1.w_row)
    ws1 = torch.ones(p, dtype=torch.float32, device=dev)
    ws1[:i].copy_(fc1.ws)
    b1p = torch.zeros(p, dtype=b1.dtype, device=dev)
    b1p[:i].copy_(b1)
    w2p = torch.zeros(d, p, dtype=fc2.w_row.dtype, device=dev)
    w2p[:, :i].copy_(fc2.w_row)
    return (Fp8VitLinearOp(w1p, ws1, b1p, p, d),
            Fp8VitLinearOp(w2p, fc2.ws, fc2.bias, d, p),
            b1p)


def _pad_vit_lin4_mlp(fc1: Lin4W4A8Op, fc2: Lin4W4A8Op, b1: torch.Tensor) -> tuple[Lin4W4A8Op, Lin4W4A8Op, torch.Tensor]:
    """Zero-pad SigLIP lin4 fc1 N from 4304 -> 4352 so its output matches fc2's padded K=4352 with zero runtime pad."""
    i, p = fc1.n, FC2_PAD
    if i >= p or fc2.kp != p:
        return fc1, fc2, b1
    dev = fc1.words.device
    words1 = F.pad(fc1.words, (0, 0, 0, p - i))
    bases1 = F.pad(fc1.bases, (0, 0, 0, p - i))
    ws1 = torch.ones(p, dtype=torch.float32, device=dev)
    ws1[:i].copy_(fc1.ws)
    b1p = torch.zeros(p, dtype=b1.dtype, device=dev)
    b1p[:i].copy_(b1)
    return Lin4W4A8Op(words1, bases1, ws1, p, fc1.k, dev), fc2, b1p


def _pad_vit_int8_mlp(fc1: Int8W8A8Op, fc2: Int8W8A8Op, b1: torch.Tensor) -> tuple[Int8W8A8Op, Int8W8A8Op, torch.Tensor]:
    """Zero-pad SigLIP int8 fc1 N from 4304 -> 4352 so its output matches fc2's padded K=4352 with zero runtime pad."""
    i, p = fc1.n, FC2_PAD
    if i != 4304 or fc2.kp != p:
        return fc1, fc2, b1
    dev = fc1.w.device
    w1p = torch.zeros(p, fc1.w.shape[1], dtype=torch.int8, device=dev)
    w1p[:i].copy_(fc1.w)
    ws1 = torch.ones(p, dtype=torch.float32, device=dev)
    ws1[:i].copy_(fc1.ws)
    b1p = torch.zeros(p, dtype=b1.dtype, device=dev)
    b1p[:i].copy_(b1)
    return Int8W8A8Op(w1p[:, : fc1.k], ws1, dev, bias=b1p), fc2, b1p


def _pad_vit_w4a8_int8_mlp(
    fc1: Int4W4A8Int8Op, fc2: Int8W8A8Op, b1: torch.Tensor
) -> tuple[Int4W4A8Int8Op, Int8W8A8Op, torch.Tensor]:
    """Zero-pad SigLIP W4A8-INT8 fc1 N from 4304 -> 4352 so its output matches int8 fc2's padded K=4352."""
    i, p = fc1.n, FC2_PAD
    if i != 4304 or fc2.kp != p:
        return fc1, fc2, b1
    dev = fc1.packed.device
    fc1.packed = F.pad(fc1.packed, (0, 0, 0, p - i)).contiguous()
    fc1.scales = F.pad(fc1.scales, (0, 0, 0, p - i), value=1.0).contiguous()
    b1p = torch.zeros(p, dtype=b1.dtype, device=dev)
    b1p[:i].copy_(b1)
    fc1.bias = b1p
    fc1.n = p
    fc1.nbytes = fc1.packed.numel() + fc1.scales.numel() * 4 + b1p.numel() * 2
    return fc1, fc2, b1p


def _tensor_nbytes(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, Bf16LinearOp):
        return _tensor_nbytes(obj.weight) + _tensor_nbytes(obj.bias)
    if isinstance(obj, Fp8VitLinearOp):
        return _tensor_nbytes(obj.w_row) + _tensor_nbytes(obj.ws) + _tensor_nbytes(obj.bias)
    return 0


def _validate_edge_lossy_config(lossy_cfg: LossyConfig) -> None:
    """Enforce the production lever subset supported by `EdgeEngine`."""
    if (
        lossy_cfg.patches not in ("all", "letterbox")
        or lossy_cfg.tokens not in ("all", "pool2", "asym192", "hier128")
        or lossy_cfg.compress != "none"
        or lossy_cfg.freeze != "none"
        or (lossy_cfg.merge != "none" and lossy_cfg.merge_layer is None)
        or lossy_cfg.prop not in ("none", "prefix", "expert", "both")
        or lossy_cfg.vitdrop != "none"
        or lossy_cfg.vitpar != "none"
    ):
        raise ValueError(
            "EdgeEngine supports production levers (weights, depth, schedule, head, head_dtype, "
            f"noise, noisekeep, patches=all|letterbox, tokens=all|pool2|asym192|hier128, merge=vit:K, prop), "
            f"got {lossy_cfg.label()!r}"
        )


def _load_quant_artifact(
    reader: CheckpointReader,
    model_dir: str | pathlib.Path,
    weights_name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, dict]], dict[str, torch.Tensor], dict[str, Any]]:
    """Load quantized codes/scales and optional bias overrides, verifying checkpoint identity."""
    quant_summary: dict[str, Any] = {"weights": weights_name, "formats": {}}
    if weights_name == "bf16":
        return {}, {}, quant_summary

    meta, raw = artifact_raw(weights_name)
    if meta["recipe"].get("transforms"):
        raise ValueError(f"EdgeEngine does not support fold/rotate artifacts ({weights_name!r})")

    # Verify checkpoint identity via expert.action_out_proj.weight (never modified by quant recipes).
    guard = reader.get("expert.action_out_proj.weight", torch.float32).to(dtype)
    with CheckpointReader(meta["checkpoint"]) as art_reader:
        art_guard = art_reader.get("expert.action_out_proj.weight", torch.float32).to(dtype)
    if not torch.equal(guard, art_guard):
        raise ValueError(f"weights={weights_name} was calibrated on {meta['checkpoint']}, not {model_dir}")

    from safetensors import safe_open

    from pi05_vllm.quant_apply import artifact_paths

    bias_overrides: dict[str, torch.Tensor] = {}
    act_map = meta["recipe"].get("act", {})
    _, st_path = artifact_paths(weights_name)
    with safe_open(str(st_path), "pt") as f:
        for pname, (_, _, info) in raw.items():
            fmt = info["format"]
            info["act_fmt"] = act_map.get(info.get("class"))
            quant_summary["formats"][fmt] = quant_summary["formats"].get(fmt, 0) + 1
            if "bias_name" in info:
                bias_overrides[info["bias_name"]] = f.get_tensor(pname + ".bias").to(device=device, dtype=dtype)
    return raw, bias_overrides, quant_summary


def _load_siglip_layers(
    reader: CheckpointReader,
    cfg: Any,
    raw: dict[str, tuple[torch.Tensor, torch.Tensor, dict]],
    bias_overrides: dict[str, torch.Tensor],
    profile: ArchProfile,
    device: torch.device,
    dtype: torch.dtype,
    *,
    fake_kernels: bool,
) -> list[EdgeSiglipLayer]:
    """Load all SigLIP encoder layers directly into packed GPU ops (with optional fc2 K-padding)."""
    n_vit = cfg.vision_config.num_hidden_layers
    vit_layers: list[EdgeSiglipLayer] = []
    for i in range(n_vit):
        p = f"{VT}encoder.layers.{i}"
        ln1_w = reader.get(f"{p}.layer_norm1.weight", dtype).to(device).contiguous()
        ln1_b = reader.get(f"{p}.layer_norm1.bias", dtype).to(device).contiguous()

        qkv_name = f"{p}.self_attn.qkv_proj.weight"
        qkv_b = bias_overrides.get(
            f"{p}.self_attn.qkv_proj.bias",
            _read_fused(reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "bias", dtype).to(device),
        ).contiguous()
        qkv_fb = None if qkv_name in raw else _read_fused(
            reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype
        )
        qkv_op, qkv_b = _build_vit_op(qkv_name, qkv_b, raw, profile, device, dtype, qkv_fb, fake_kernels=fake_kernels)

        o_name = f"{p}.self_attn.out_proj.weight"
        o_b = bias_overrides.get(
            f"{p}.self_attn.out_proj.bias", reader.get(f"{p}.self_attn.out_proj.bias", dtype).to(device)
        ).contiguous()
        o_fb = None if o_name in raw else reader.get(o_name, dtype)
        o_op, o_b = _build_vit_op(o_name, o_b, raw, profile, device, dtype, o_fb, fake_kernels=fake_kernels)
        ln2_w = reader.get(f"{p}.layer_norm2.weight", dtype).to(device).contiguous()
        ln2_b = reader.get(f"{p}.layer_norm2.bias", dtype).to(device).contiguous()

        fc1_name = f"{p}.mlp.fc1.weight"
        fc2_name = f"{p}.mlp.fc2.weight"
        fc1_b = bias_overrides.get(f"{p}.mlp.fc1.bias", reader.get(f"{p}.mlp.fc1.bias", dtype).to(device)).contiguous()
        fc2_b = bias_overrides.get(f"{p}.mlp.fc2.bias", reader.get(f"{p}.mlp.fc2.bias", dtype).to(device)).contiguous()
        fc1_fb = None if fc1_name in raw else reader.get(fc1_name, dtype)
        fc2_fb = None if fc2_name in raw else reader.get(fc2_name, dtype)
        fc1_op, fc1_b = _build_vit_op(fc1_name, fc1_b, raw, profile, device, dtype, fc1_fb, fake_kernels=fake_kernels)
        fc2_op, fc2_b = _build_vit_op(fc2_name, fc2_b, raw, profile, device, dtype, fc2_fb, fake_kernels=fake_kernels)

        padded = False
        if profile.vit_fc2_pad and isinstance(fc1_op, Fp8VitLinearOp) and isinstance(fc2_op, Fp8VitLinearOp):
            fc1_op, fc2_op, fc1_b = _pad_vit_fp8_mlp(fc1_op, fc2_op, fc1_b)
            padded = True
        elif profile.vit_fc2_pad and isinstance(fc1_op, Lin4W4A8Op) and isinstance(fc2_op, Lin4W4A8Op):
            fc1_op, fc2_op, fc1_b = _pad_vit_lin4_mlp(fc1_op, fc2_op, fc1_b)
            padded = True
        elif profile.vit_fc2_pad and isinstance(fc1_op, Int8W8A8Op) and isinstance(fc2_op, Int8W8A8Op):
            fc1_op, fc2_op, fc1_b = _pad_vit_int8_mlp(fc1_op, fc2_op, fc1_b)
            padded = True
        elif profile.vit_fc2_pad and isinstance(fc1_op, Int4W4A8Int8Op) and isinstance(fc2_op, Int8W8A8Op):
            fc1_op, fc2_op, fc1_b = _pad_vit_w4a8_int8_mlp(fc1_op, fc2_op, fc1_b)
            padded = True

        vit_layers.append(
            EdgeSiglipLayer(
                ln1_w, ln1_b, qkv_op, qkv_b, o_op, o_b, ln2_w, ln2_b, fc1_op, fc1_b, fc2_op, fc2_b, padded_fc2=padded
            )
        )
    return vit_layers


def _load_prefix_layers(
    reader: CheckpointReader,
    cfg: Any,
    lossy_cfg: LossyConfig,
    raw: dict[str, tuple[torch.Tensor, torch.Tensor, dict]],
    profile: ArchProfile,
    device: torch.device,
    dtype: torch.dtype,
    *,
    fake_kernels: bool,
) -> tuple[list[EdgePrefixLayer], int | None, torch.Tensor | None, torch.Tensor | None]:
    """Load PaliGemma-2B prefix layers, fusing contiguous KV-only tail layers (`n_tail >= 2`) into one GEMM."""
    n_text = cfg.text_config.num_hidden_layers
    q_dim = int(cfg.text_config.num_attention_heads) * int(cfg.text_config.head_dim)
    kv_only_set = lossy_cfg.kv_only_layers(n_text)
    tail_kv_start: int | None = None
    if n_text >= 2:
        t = n_text
        while t > 0 and (t - 1) in kv_only_set:
            t -= 1
        if n_text - t >= 2:
            tail_kv_start = t
    tail_chunks: list[torch.Tensor] = []
    prefix_layers: list[EdgePrefixLayer] = []
    for i in range(n_text):
        p = f"prefix_lm.layers.{i}"
        pre_w32 = (reader.get(f"{p}.input_layernorm.weight", torch.float32) + 1.0).to(device).contiguous()
        qkv_name = f"{p}.self_attn.qkv_proj.weight"
        if i in kv_only_set:
            # Skip unused Q/O/MLP weights (saves ~8.4 MB weight reads per KV-only layer on Thor/L4).
            if qkv_name in raw:
                codes, scales, info = raw[qkv_name]
                kv_w32 = decode(codes, scales, info["format"], torch.float32)[q_dim:].to(device)
            else:
                kv_w32 = _read_fused(reader, f"{p}.self_attn", ("k_proj", "v_proj"), "weight", torch.float32).to(device)
            if tail_kv_start is not None and i >= tail_kv_start:
                tail_chunks.append((kv_w32 * pre_w32.unsqueeze(0)).to(dtype).contiguous())
                prefix_layers.append(EdgePrefixLayer(kv_only=True, pre_w32=pre_w32, qkv=None))
            else:
                prefix_layers.append(EdgePrefixLayer(kv_only=True, pre_w32=pre_w32, qkv=kv_w32.to(dtype).contiguous()))
            continue

        qkv_fb = None if qkv_name in raw else _read_fused(
            reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype
        )
        qkv_op = _build_prefix_op(qkv_name, raw, profile, device, dtype, qkv_fb, fake_kernels=fake_kernels)
        o_name = f"{p}.self_attn.o_proj.weight"
        o_fb = None if o_name in raw else reader.get(o_name, dtype)
        o_op = _build_prefix_op(o_name, raw, profile, device, dtype, o_fb, fake_kernels=fake_kernels)
        post_w32 = (reader.get(f"{p}.post_attention_layernorm.weight", torch.float32) + 1.0).to(device).contiguous()
        gu_name = f"{p}.mlp.gate_up_proj.weight"
        dn_name = f"{p}.mlp.down_proj.weight"
        gu_fb = None if gu_name in raw else _read_fused(reader, f"{p}.mlp", ("gate_proj", "up_proj"), "weight", dtype)
        dn_fb = None if dn_name in raw else reader.get(dn_name, dtype)
        gu_op = _build_prefix_op(gu_name, raw, profile, device, dtype, gu_fb, fake_kernels=fake_kernels)
        dn_op = _build_prefix_op(dn_name, raw, profile, device, dtype, dn_fb, fake_kernels=fake_kernels)
        prefix_layers.append(
            EdgePrefixLayer(
                kv_only=False, pre_w32=pre_w32, qkv=qkv_op, post_w32=post_w32, o=o_op, gate_up=gu_op, down=dn_op
            )
        )
    if tail_kv_start is not None:
        tail_kv_w = torch.cat(tail_chunks, dim=0).contiguous()
        tail_ones_w32 = torch.ones(int(cfg.text_config.hidden_size), dtype=torch.float32, device=device)
    else:
        tail_kv_w = None
        tail_ones_w32 = None
    return prefix_layers, tail_kv_start, tail_kv_w, tail_ones_w32


def _load_expert_layers(
    reader: CheckpointReader,
    cfg: Any,
    raw: dict[str, tuple[torch.Tensor, torch.Tensor, dict]],
    profile: ArchProfile,
    device: torch.device,
    dtype: torch.dtype,
    *,
    fake_kernels: bool,
) -> list[EdgeExpertLayer]:
    """Load 15-row Action Expert layers into bf16 tensors or packed `SkinnyWeight` buffers."""
    n_exp = cfg.action_expert_config.num_hidden_layers
    exp_heads = cfg.action_expert_config.num_attention_heads
    exp_hd = cfg.action_expert_config.head_dim
    perm = qkv_rope_permutation(exp_heads, exp_hd, 16) if profile.splitk_rope else None

    def _pack_expert_weight(pname: str, fallback: torch.Tensor | None, is_qkv: bool = False):
        if pname in raw:
            codes, scales, info = raw[pname]
            fmt = info["format"]
            if fake_kernels or (fmt == "fp8_channel" and not profile.supports_fp8):
                w = decode(codes, scales, fmt, dtype).to(device).contiguous()
                return w.index_select(0, perm.to(device)).contiguous() if (is_qkv and perm is not None) else w
            sw = SkinnyWeight.from_codes(codes, scales, fmt, device)
            return sw.permuted(perm) if (is_qkv and perm is not None) else sw
        assert fallback is not None
        w = fallback.to(device, dtype).contiguous()
        return w.index_select(0, perm.to(device)).contiguous() if (is_qkv and perm is not None) else w

    expert_layers: list[EdgeExpertLayer] = []
    for i in range(n_exp):
        p = f"expert.layers.{i}"
        qkv_n = f"{p}.self_attn.qkv_proj.weight"
        o_n = f"{p}.self_attn.o_proj.weight"
        gu_n = f"{p}.mlp.gate_up_proj.weight"
        dn_n = f"{p}.mlp.down_proj.weight"
        qkv_fb = None if qkv_n in raw else _read_fused(
            reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype
        )
        o_fb = None if o_n in raw else reader.get(o_n, dtype)
        gu_fb = None if gu_n in raw else _read_fused(reader, f"{p}.mlp", ("gate_proj", "up_proj"), "weight", dtype)
        dn_fb = None if dn_n in raw else reader.get(dn_n, dtype)
        expert_layers.append(
            EdgeExpertLayer(
                qkv=_pack_expert_weight(qkv_n, qkv_fb, is_qkv=True),
                o=_pack_expert_weight(o_n, o_fb),
                gate_up=_pack_expert_weight(gu_n, gu_fb),
                down=_pack_expert_weight(dn_n, dn_fb),
            )
        )
    return expert_layers


def _tally_weight_bytes(
    standalone_tensors: tuple[Any, ...],
    vit_layers: list[EdgeSiglipLayer],
    prefix_layers: list[EdgePrefixLayer],
    expert_layers: list[EdgeExpertLayer],
    head: Any | None,
) -> int:
    """Compute the deployed GPU weight footprint in bytes across all loaded ops and buffers."""
    total = sum(_tensor_nbytes(t) for t in standalone_tensors)
    for vl in vit_layers:
        total += sum(
            _tensor_nbytes(t)
            for t in (vl.ln1_w, vl.ln1_b, vl.qkv, vl.o, vl.ln2_w, vl.ln2_b, vl.fc1, vl.fc2)
        )
    for pl in prefix_layers:
        total += sum(_tensor_nbytes(t) for t in (pl.pre_w32, pl.qkv, pl.post_w32, pl.o, pl.gate_up, pl.down))
    for el in expert_layers:
        total += sum(_tensor_nbytes(t) for t in (el.qkv, el.o, el.gate_up, el.down))
    if head is not None:
        total += sum(p.numel() * p.element_size() for p in head.parameters())
    return total


@torch.no_grad()
def load_edge_weights(
    model_dir: str | pathlib.Path,
    *,
    lossy: LossyConfig | str | None = None,
    profile: ArchProfile | None = None,
    device: str | torch.device = "cuda",
) -> EdgeWeights:
    """Load checkpoint, optional quantization artifact, and optional SamplerHead onto `device` with zero vLLM."""
    dev = torch.device(device)
    dtype = torch.bfloat16
    cfg = load_hf_config_dict(model_dir)
    prof = detect_profile(dev) if profile is None else profile
    lcfg = lossy if isinstance(lossy, LossyConfig) else LossyConfig.parse(lossy)
    _validate_edge_lossy_config(lcfg)
    if lcfg.merge_layer is not None and lcfg.merge_layer >= cfg.vision_config.num_hidden_layers:
        raise ValueError(
            f"merge={lcfg.merge} exceeds vision layer count ({cfg.vision_config.num_hidden_layers})"
        )
    fake_kernels = lcfg.kernels == "fake"

    with CheckpointReader(model_dir) as reader:
        raw, bias_overrides, quant_summary = _load_quant_artifact(reader, model_dir, lcfg.weights, dev, dtype)

        # ---- SamplerHead & flow schedule
        schedule = get_schedule(lcfg.schedule)
        head = None
        head_noise = lcfg.noise_scale
        head_noise_vec = None
        if lcfg.head != "none":
            from pi05_vllm.addons import load_head

            head, schedule, head_noise = load_head(lcfg.head, dev)
            head_noise_vec = getattr(head, "noise_scale_vec", None)
            if lcfg.head_dtype == "bf16":
                head.cast_params_(torch.bfloat16)

        # ---- SigLIP vision tower + multimodal projector
        emb_p = VT + "embeddings."
        patch_w32 = reader.get(emb_p + "patch_embedding.weight", torch.float32).to(dev).contiguous()
        pw_flat = patch_w32.permute(0, 2, 3, 1).reshape(patch_w32.shape[0], -1)
        k_pad = _round_up(pw_flat.shape[1], 64)
        patch_w_nhwc_bf16 = F.pad(pw_flat, (0, k_pad - pw_flat.shape[1])).to(dtype).contiguous()
        patch_b32 = reader.get(emb_p + "patch_embedding.bias", torch.float32).to(dev).contiguous()
        pos_emb32 = reader.get(emb_p + "position_embedding.weight", torch.float32).to(dev).contiguous()
        vit_layers = _load_siglip_layers(
            reader, cfg, raw, bias_overrides, prof, dev, dtype, fake_kernels=fake_kernels
        )
        post_ln_w = reader.get(VT + "post_layernorm.weight", dtype).to(dev).contiguous()
        post_ln_b = reader.get(VT + "post_layernorm.bias", dtype).to(dev).contiguous()
        proj_name = "multi_modal_projector.weight"
        proj_b = bias_overrides.get(
            "multi_modal_projector.bias", reader.get("multi_modal_projector.bias", dtype).to(dev)
        ).contiguous()
        proj_fb = None if proj_name in raw else reader.get(proj_name, dtype)
        proj_op, proj_b = _build_vit_op(proj_name, proj_b, raw, prof, dev, dtype, proj_fb, fake_kernels=fake_kernels)

        # ---- PaliGemma-2B prefix
        embed_tokens = reader.get("prefix_lm.embed_tokens.weight", dtype).to(dev).contiguous()
        normalizer = torch.tensor(cfg.text_config.hidden_size ** 0.5, dtype=dtype, device=dev)
        prefix_layers, tail_kv_start, tail_kv_w, tail_ones_w32 = _load_prefix_layers(
            reader, cfg, lcfg, raw, prof, dev, dtype, fake_kernels=fake_kernels
        )

        # ---- Flow-matching Action Expert
        expert_layers = _load_expert_layers(
            reader, cfg, raw, prof, dev, dtype, fake_kernels=fake_kernels
        )
        action_in_w32 = reader.get("expert.action_in_proj.weight", torch.float32).to(dev).contiguous()
        action_in_b32 = reader.get("expert.action_in_proj.bias", torch.float32).to(dev).contiguous()
        action_out_w = reader.get("expert.action_out_proj.weight", dtype).to(dev).contiguous()
        action_out_b = reader.get("expert.action_out_proj.bias", dtype).to(dev).contiguous()
        ada_table = _compute_ada_table(
            reader,
            cfg.action_expert_config.num_hidden_layers,
            cfg.action_expert_config.hidden_size,
            schedule.times,
            dev,
            dtype,
        )

    total_bytes = _tally_weight_bytes(
        (
            patch_w32, patch_w_nhwc_bf16, patch_b32, pos_emb32, post_ln_w, post_ln_b, proj_op,
            embed_tokens, tail_kv_w, tail_ones_w32, action_in_w32, action_in_b32, action_out_w, action_out_b, ada_table,
        ),
        vit_layers,
        prefix_layers,
        expert_layers,
        head,
    )

    return EdgeWeights(
        config=cfg, profile=prof, lossy=lcfg, schedule=schedule, head=head, head_noise=head_noise,
        head_noise_vec=head_noise_vec, patch_w32=patch_w32, patch_w_nhwc_bf16=patch_w_nhwc_bf16,
        patch_b32=patch_b32, pos_emb32=pos_emb32, vit_layers=vit_layers,
        post_ln_w=post_ln_w, post_ln_b=post_ln_b, proj=proj_op, proj_b=proj_b,
        embed_tokens=embed_tokens, normalizer=normalizer, prefix_layers=prefix_layers,
        tail_kv_start=tail_kv_start, tail_kv_w=tail_kv_w, tail_ones_w32=tail_ones_w32,
        expert_layers=expert_layers, action_in_w32=action_in_w32, action_in_b32=action_in_b32,
        action_out_w=action_out_w, action_out_b=action_out_b, ada_table=ada_table,
        weight_bytes=total_bytes, quant_summary=quant_summary,
    )
