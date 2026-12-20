"""Direct safetensors + quantization-artifact loader for the standalone edge runtime (zero vLLM dependency).

Loads ONLY the tensors needed by the active preset directly into packed GPU operands without allocating full bf16
duplicates of quantized layers, cutting GPU/unified-RAM footprint from ~6.5-20 GB down to ~1.7-3.2 GB.
"""

from __future__ import annotations

import dataclasses
import json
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
    BestFp8Op,
    CublasFp8Op,
    Int4W4A16Op,
    Lin4W4A8Op,
    SkinnyWeight,
    TritonFp8Op,
    VllmNvfp4Op,
    QuackNvfp4Op,
)
from pi05_vllm.ops.skinny_gemm import qkv_rope_permutation
from pi05_vllm.ops.vit_kernels import FC2_PAD
from pi05_vllm.quant_apply import CheckpointReader, artifact_raw, check_checkpoint, read_meta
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
    ln1_w: torch.Tensor
    ln1_b: torch.Tensor
    qkv: Any
    qkv_bias: torch.Tensor
    o_w: torch.Tensor
    o_b: torch.Tensor
    ln2_w: torch.Tensor
    ln2_b: torch.Tensor
    fc1: Any
    fc1_bias: torch.Tensor
    fc2: Any
    fc2_bias: torch.Tensor
    padded_fc2: bool = False


@dataclasses.dataclass
class EdgePrefixLayer:
    kv_only: bool
    pre_w32: torch.Tensor
    qkv_w: torch.Tensor           # [2560, 2048] if full, or [512, 2048] (K|V only) if kv_only
    post_w32: torch.Tensor | None = None
    o_w: torch.Tensor | None = None
    gate_up: Any = None
    down: Any = None


@dataclasses.dataclass
class EdgeExpertLayer:
    qkv: Any                      # bf16 Tensor or SkinnyWeight (row-permuted when splitk_rope=True)
    o: Any                        # bf16 Tensor or SkinnyWeight
    gate_up: Any                  # bf16 Tensor or SkinnyWeight
    down: Any                     # bf16 Tensor or SkinnyWeight


@dataclasses.dataclass
class EdgeWeights:
    """All GPU tensors required by `EdgeEngine` (single checkpoint, zero vLLM)."""

    config: Any
    profile: ArchProfile
    lossy: LossyConfig
    schedule: Schedule
    head: Any | None
    head_noise: float
    # SigLIP embeddings & post-norm + projector
    patch_w32: torch.Tensor
    patch_b32: torch.Tensor
    pos_emb32: torch.Tensor
    vit_layers: list[EdgeSiglipLayer]
    post_ln_w: torch.Tensor
    post_ln_b: torch.Tensor
    proj_w: torch.Tensor
    proj_b: torch.Tensor
    # Prefix embeddings & layers
    embed_tokens: torch.Tensor
    normalizer: torch.Tensor
    prefix_layers: list[EdgePrefixLayer]
    # Expert
    expert_layers: list[EdgeExpertLayer]
    action_in_w32: torch.Tensor
    action_in_b32: torch.Tensor
    action_out_w: torch.Tensor
    action_out_b: torch.Tensor
    ada_table: torch.Tensor
    # Metadata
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
                     fallback_w: torch.Tensor | None = None):
    """Build the architecture-appropriate linear op for a prefix MLP weight."""
    if pname not in raw:
        assert fallback_w is not None
        return Bf16LinearOp(fallback_w.to(device=device, dtype=dtype).contiguous())
    codes, scales, info = raw[pname]
    fmt = info["format"]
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
        return Int4W4A16Op(codes, scales, device)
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
                  dtype: torch.dtype, fallback_w: torch.Tensor | None = None):
    """Build the SigLIP linear op (FP8, lin4 W4A8, int4_g128 W4A16, NVFP4, or BF16)."""
    if pname not in raw:
        assert fallback_w is not None
        return Bf16LinearOp(fallback_w.to(device=device, dtype=dtype).contiguous(), bias=bias), bias
    codes, scales, info = raw[pname]
    fmt = info["format"]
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
        return Int4W4A16Op(codes, scales, device), bias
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
    if i >= p:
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


@torch.no_grad()
def load_edge_weights(
    model_dir: str | pathlib.Path,
    *,
    lossy: LossyConfig | str | None = None,
    profile: ArchProfile | None = None,
    device: str | torch.device = "cuda",
) -> EdgeWeights:
    """Load checkpoint + quantization artifact + optional SamplerHead directly onto `device` with zero vLLM."""
    dev = torch.device(device)
    dtype = torch.bfloat16
    cfg = load_hf_config_dict(model_dir)
    prof = detect_profile(dev) if profile is None else profile
    lcfg = lossy if isinstance(lossy, LossyConfig) else LossyConfig.parse(lossy)
    # Enforce clean production-only surface in the standalone edge runtime.
    if lcfg.patches != "all" or lcfg.tokens != "all" or lcfg.compress != "none" or lcfg.freeze != "none" \
            or lcfg.merge != "none" or lcfg.prop != "none" or lcfg.vitdrop != "none" or lcfg.vitpar != "none":
        raise ValueError(f"EdgeEngine supports strict production levers (weights, depth, schedule, head, head_dtype, "
                         f"noise, noisekeep), got {lcfg.label()!r}")

    reader = CheckpointReader(model_dir)
    raw: dict[str, tuple[torch.Tensor, torch.Tensor, dict]] = {}
    bias_overrides: dict[str, torch.Tensor] = {}
    quant_summary: dict[str, Any] = {"weights": lcfg.weights, "formats": {}}
    if lcfg.weights != "bf16":
        meta, raw = artifact_raw(lcfg.weights)
        if meta["recipe"].get("transforms"):
            raise ValueError(f"EdgeEngine does not support fold/rotate artifacts ({lcfg.weights!r})")
        # Guard: verify checkpoint identity using expert.action_out_proj.weight (never modified by recipes).
        guard = reader.get("expert.action_out_proj.weight", torch.float32).to(dtype)
        art_guard = CheckpointReader(meta["checkpoint"]).get("expert.action_out_proj.weight", torch.float32).to(dtype)
        if not torch.equal(guard, art_guard):
            raise ValueError(f"weights={lcfg.weights} was calibrated on {meta['checkpoint']}, not {model_dir}")
        from safetensors import safe_open
        from pi05_vllm.quant_apply import artifact_paths

        _, st_path = artifact_paths(lcfg.weights)
        with safe_open(str(st_path), "pt") as f:
            for pname, (_, _, info) in raw.items():
                fmt = info["format"]
                quant_summary["formats"][fmt] = quant_summary["formats"].get(fmt, 0) + 1
                if "bias_name" in info:
                    bias_overrides[info["bias_name"]] = f.get_tensor(pname + ".bias").to(device=dev, dtype=dtype)

    # ---- SamplerHead & schedule
    schedule = get_schedule(lcfg.schedule)
    head = None
    head_noise = lcfg.noise_scale
    if lcfg.head != "none":
        from pi05_vllm.addons import load_head

        head, schedule, head_noise = load_head(lcfg.head, dev)
        if lcfg.head_dtype == "bf16":
            head.cast_params_(torch.bfloat16)

    # ---- SigLIP
    emb_p = VT + "embeddings."
    patch_w32 = reader.get(emb_p + "patch_embedding.weight", torch.float32).to(dev).contiguous()
    patch_b32 = reader.get(emb_p + "patch_embedding.bias", torch.float32).to(dev).contiguous()
    pos_emb32 = reader.get(emb_p + "position_embedding.weight", torch.float32).to(dev).contiguous()
    n_vit = cfg.vision_config.num_hidden_layers
    vit_layers: list[EdgeSiglipLayer] = []
    for i in range(n_vit):
        p = f"{VT}encoder.layers.{i}"
        ln1_w = reader.get(f"{p}.layer_norm1.weight", dtype).to(dev).contiguous()
        ln1_b = reader.get(f"{p}.layer_norm1.bias", dtype).to(dev).contiguous()
        qkv_name = f"{p}.self_attn.qkv_proj.weight"
        qkv_b = bias_overrides.get(
            f"{p}.self_attn.qkv_proj.bias",
            _read_fused(reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "bias", dtype).to(dev),
        ).contiguous()
        qkv_fb = None if qkv_name in raw else _read_fused(reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype)
        qkv_op, qkv_b = _build_vit_op(qkv_name, qkv_b, raw, prof, dev, dtype, qkv_fb)
        o_w = reader.get(f"{p}.self_attn.out_proj.weight", dtype).to(dev).contiguous()
        o_b = reader.get(f"{p}.self_attn.out_proj.bias", dtype).to(dev).contiguous()
        ln2_w = reader.get(f"{p}.layer_norm2.weight", dtype).to(dev).contiguous()
        ln2_b = reader.get(f"{p}.layer_norm2.bias", dtype).to(dev).contiguous()
        fc1_name = f"{p}.mlp.fc1.weight"
        fc2_name = f"{p}.mlp.fc2.weight"
        fc1_b = bias_overrides.get(f"{p}.mlp.fc1.bias", reader.get(f"{p}.mlp.fc1.bias", dtype).to(dev)).contiguous()
        fc2_b = bias_overrides.get(f"{p}.mlp.fc2.bias", reader.get(f"{p}.mlp.fc2.bias", dtype).to(dev)).contiguous()
        fc1_fb = None if fc1_name in raw else reader.get(fc1_name, dtype)
        fc2_fb = None if fc2_name in raw else reader.get(fc2_name, dtype)
        fc1_op, fc1_b = _build_vit_op(fc1_name, fc1_b, raw, prof, dev, dtype, fc1_fb)
        fc2_op, fc2_b = _build_vit_op(fc2_name, fc2_b, raw, prof, dev, dtype, fc2_fb)
        padded = False
        if prof.vit_fc2_pad and isinstance(fc1_op, Fp8VitLinearOp) and isinstance(fc2_op, Fp8VitLinearOp):
            fc1_op, fc2_op, fc1_b = _pad_vit_fp8_mlp(fc1_op, fc2_op, fc1_b)
            padded = True
        elif prof.vit_fc2_pad and isinstance(fc1_op, Lin4W4A8Op) and isinstance(fc2_op, Lin4W4A8Op):
            fc1_op, fc2_op, fc1_b = _pad_vit_lin4_mlp(fc1_op, fc2_op, fc1_b)
            padded = True
        vit_layers.append(EdgeSiglipLayer(ln1_w, ln1_b, qkv_op, qkv_b, o_w, o_b, ln2_w, ln2_b,
                                          fc1_op, fc1_b, fc2_op, fc2_b, padded_fc2=padded))
    post_ln_w = reader.get(VT + "post_layernorm.weight", dtype).to(dev).contiguous()
    post_ln_b = reader.get(VT + "post_layernorm.bias", dtype).to(dev).contiguous()
    proj_w = reader.get("multi_modal_projector.weight", dtype).to(dev).contiguous()
    proj_b = reader.get("multi_modal_projector.bias", dtype).to(dev).contiguous()

    # ---- Gemma-2B Prefix
    n_text = cfg.text_config.num_hidden_layers
    kv_only_set = lcfg.kv_only_layers(n_text)
    embed_tokens = reader.get("prefix_lm.embed_tokens.weight", dtype).to(dev).contiguous()
    normalizer = torch.tensor(cfg.text_config.hidden_size ** 0.5, dtype=dtype, device=dev)
    prefix_layers: list[EdgePrefixLayer] = []
    for i in range(n_text):
        p = f"prefix_lm.layers.{i}"
        kv_only = i in kv_only_set
        pre_w32 = (reader.get(f"{p}.input_layernorm.weight", torch.float32) + 1.0).to(dev).contiguous()
        if kv_only:
            # Skip unused Q projection (saves ~8.4 MB weight reads per KV-only layer on Thor/L4!).
            kv_w = _read_fused(reader, f"{p}.self_attn", ("k_proj", "v_proj"), "weight", dtype).to(dev).contiguous()
            prefix_layers.append(EdgePrefixLayer(kv_only=True, pre_w32=pre_w32, qkv_w=kv_w))
            continue
        qkv_w = _read_fused(reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype).to(dev).contiguous()
        o_w = reader.get(f"{p}.self_attn.o_proj.weight", dtype).to(dev).contiguous()
        post_w32 = (reader.get(f"{p}.post_attention_layernorm.weight", torch.float32) + 1.0).to(dev).contiguous()
        gu_name = f"{p}.mlp.gate_up_proj.weight"
        dn_name = f"{p}.mlp.down_proj.weight"
        gu_fb = None if gu_name in raw else _read_fused(reader, f"{p}.mlp", ("gate_proj", "up_proj"), "weight", dtype)
        dn_fb = None if dn_name in raw else reader.get(dn_name, dtype)
        gu_op = _build_prefix_op(gu_name, raw, prof, dev, dtype, gu_fb)
        dn_op = _build_prefix_op(dn_name, raw, prof, dev, dtype, dn_fb)
        prefix_layers.append(EdgePrefixLayer(kv_only=False, pre_w32=pre_w32, qkv_w=qkv_w,
                                             post_w32=post_w32, o_w=o_w, gate_up=gu_op, down=dn_op))

    # ---- Action Expert
    n_exp = cfg.action_expert_config.num_hidden_layers
    exp_heads = cfg.action_expert_config.num_attention_heads
    exp_hd = cfg.action_expert_config.head_dim
    perm = qkv_rope_permutation(exp_heads, exp_hd, 16) if prof.splitk_rope else None
    expert_layers: list[EdgeExpertLayer] = []

    def exp_weight(pname: str, fallback: torch.Tensor | None, is_qkv: bool = False):
        if pname in raw:
            codes, scales, info = raw[pname]
            fmt = info["format"]
            if fmt == "fp8_channel" and not prof.supports_fp8:
                w = decode(codes, scales, fmt, dtype).to(dev).contiguous()
                return w.index_select(0, perm.to(dev)).contiguous() if (is_qkv and perm is not None) else w
            sw = SkinnyWeight.from_codes(codes, scales, fmt, dev)
            return sw.permuted(perm) if (is_qkv and perm is not None) else sw
        assert fallback is not None
        w = fallback.to(dev, dtype).contiguous()
        return w.index_select(0, perm.to(dev)).contiguous() if (is_qkv and perm is not None) else w

    for i in range(n_exp):
        p = f"expert.layers.{i}"
        qkv_n = f"{p}.self_attn.qkv_proj.weight"
        o_n = f"{p}.self_attn.o_proj.weight"
        gu_n = f"{p}.mlp.gate_up_proj.weight"
        dn_n = f"{p}.mlp.down_proj.weight"
        qkv_fb = None if qkv_n in raw else _read_fused(reader, f"{p}.self_attn", ("q_proj", "k_proj", "v_proj"), "weight", dtype)
        o_fb = None if o_n in raw else reader.get(o_n, dtype)
        gu_fb = None if gu_n in raw else _read_fused(reader, f"{p}.mlp", ("gate_proj", "up_proj"), "weight", dtype)
        dn_fb = None if dn_n in raw else reader.get(dn_n, dtype)
        expert_layers.append(EdgeExpertLayer(
            qkv=exp_weight(qkv_n, qkv_fb, is_qkv=True),
            o=exp_weight(o_n, o_fb),
            gate_up=exp_weight(gu_n, gu_fb),
            down=exp_weight(dn_n, dn_fb),
        ))

    action_in_w32 = reader.get("expert.action_in_proj.weight", torch.float32).to(dev).contiguous()
    action_in_b32 = reader.get("expert.action_in_proj.bias", torch.float32).to(dev).contiguous()
    action_out_w = reader.get("expert.action_out_proj.weight", dtype).to(dev).contiguous()
    action_out_b = reader.get("expert.action_out_proj.bias", dtype).to(dev).contiguous()
    ada_table = _compute_ada_table(reader, n_exp, cfg.action_expert_config.hidden_size, schedule.times, dev, dtype)

    # Tally GPU weight footprint
    total_bytes = sum(_tensor_nbytes(t) for t in (
        patch_w32, patch_b32, pos_emb32, post_ln_w, post_ln_b, proj_w, proj_b,
        embed_tokens, action_in_w32, action_in_b32, action_out_w, action_out_b, ada_table
    ))
    for vl in vit_layers:
        total_bytes += sum(_tensor_nbytes(t) for t in (vl.ln1_w, vl.ln1_b, vl.qkv, vl.o_w, vl.o_b,
                                                       vl.ln2_w, vl.ln2_b, vl.fc1, vl.fc2))
    for pl in prefix_layers:
        total_bytes += sum(_tensor_nbytes(t) for t in (pl.pre_w32, pl.qkv_w, pl.post_w32, pl.o_w, pl.gate_up, pl.down))
    for el in expert_layers:
        total_bytes += sum(_tensor_nbytes(t) for t in (el.qkv, el.o, el.gate_up, el.down))
    if head is not None:
        total_bytes += sum(p.numel() * p.element_size() for p in head.parameters())

    return EdgeWeights(
        config=cfg, profile=prof, lossy=lcfg, schedule=schedule, head=head, head_noise=head_noise,
        patch_w32=patch_w32, patch_b32=patch_b32, pos_emb32=pos_emb32, vit_layers=vit_layers,
        post_ln_w=post_ln_w, post_ln_b=post_ln_b, proj_w=proj_w, proj_b=proj_b,
        embed_tokens=embed_tokens, normalizer=normalizer, prefix_layers=prefix_layers,
        expert_layers=expert_layers, action_in_w32=action_in_w32, action_in_b32=action_in_b32,
        action_out_w=action_out_w, action_out_b=action_out_b, ada_table=ada_table,
        weight_bytes=total_bytes, quant_summary=quant_summary,
    )
