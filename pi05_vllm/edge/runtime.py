"""Standalone zero-vLLM π0.5 inference engine (`EdgeEngine` and `EdgePolicy`).

Designed for Jetson-class edge GPUs (AGX Thor SM110 primary, Orin SM87 best-effort) and RTX PRO 6000 Blackwell (SM120):
  - Zero `vllm` imports (ARM64/JetPack friendly, low RAM/VRAM footprint ~1.7-3.2 GB).
  - Instance-owned K/V stash (no global `_STASH` registry, no monkey-patched weights).
  - Single CUDA graph per 16-token text bucket with GIL-releasing `cudaEventSynchronize` wait (0% CPU spin).
  - Architecture-aware kernel profiles (`ArchProfile`) supporting BF16, FP8, W4A8 (`lin4`), W4A16 (`int4_g128`), and NVFP4.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm.arch_profiles import ArchProfile, detect_profile, load_profile_tiles
from pi05_vllm.codec import Pi05DroidCodec
from pi05_vllm.edge.loader import EdgeWeights, Fp8VitLinearOp, load_edge_weights
from pi05_vllm.edge.preprocess import GpuImageResizer, prepare_raw_images_for_engine
from pi05_vllm.lossy import LossyConfig, hier128_stage2_layer
from pi05_vllm.openpi_compat import image_to_uint8
from pi05_vllm.ops import vit_kernels as vk
from pi05_vllm.ops.act_quant import add_rmsnorm_fp8, gelu_mul_fp8
from pi05_vllm.ops.dense_attn import DEFAULT_PREFIX_ATTN_CONFIG, PrefixAttention
from pi05_vllm.ops.expert_attn import AttnConfig, TritonExpertAttention
from pi05_vllm.ops.fused_adarms import gated_res_adarms
from pi05_vllm.ops.int8_gemm import add_rmsnorm_int8, gelu_mul_int8, int8_token_quant, layer_norm_int8
from pi05_vllm.ops.l2_prefetch import l2_prefetch
from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul
from pi05_vllm.ops.quant_linear import Int4W4A8Int8Op, Int4W4A16Op, Int8W8A8Op, Lin4W4A8Op
from pi05_vllm.ops.rope_stash import STASH_BLOCK, rope_cos_sin, rope_stash_direct, rope_stash_kv_batch, rope_stash_kv_only
from pi05_vllm.ops.skinny_gemm import reset_splitk_locks, skinny_splitk, splitk_config
from pi05_vllm.token_select import (
    asym192_pool,
    hier128_wrist_pool,
    merged_image_positions,
    merged_key_bias_tiers,
    pool2,
)

TEXT_BUCKET_STEP = 16


# ============================================================================== Helper Utilities


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _wshape(w) -> tuple[int, int, int]:
    if isinstance(w, torch.Tensor):
        return w.shape[0], w.shape[1], 0
    return w.data.shape[0], w.k, w.wfmt


def _extract_rope_theta(text_cfg: Any) -> float:
    """Extract rope_theta from either dict/namespace rope_parameters or direct text_cfg.rope_theta."""
    rp = getattr(text_cfg, "rope_parameters", None)
    if isinstance(rp, Mapping) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    if rp is not None and hasattr(rp, "rope_theta"):
        return float(rp.rope_theta)
    return float(getattr(text_cfg, "rope_theta", 10000.0))


# ============================================================================== EdgeEngine: CUDA-Graph Runtime


class EdgeEngine:
    """Self-contained CUDA-graph inference engine for π0.5 (single robot, strict newest-frame inference).

    Thread safety & lifecycle:
      - Public inference/capture/profiling methods acquire an internal `threading.RLock()` to protect the
        static CUDA-graph staging buffers.
      - Use as a context manager (`with EdgeEngine(...) as eng:`) or call `close()` to release captured graphs.
    """

    def __init__(
        self,
        model_dir: str,
        *,
        lossy: LossyConfig | str | None = None,
        profile: ArchProfile | None = None,
        device: str | torch.device = "cuda",
        max_text_tokens: int = 200,
        wait_mode: str = "event",    # "event" (0% CPU) | "hybrid" (250 us poll + event) | "spin" (busy-wait)
        gpu_resize: bool = True,
    ):
        if wait_mode not in ("event", "hybrid", "spin"):
            raise ValueError(f"wait_mode must be 'event', 'hybrid', or 'spin', got {wait_mode!r}")
        self.model_dir = str(model_dir)
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                f"EdgeEngine requires a CUDA GPU device, got device={self.device!r} "
                f"(cuda_available={torch.cuda.is_available()})"
            )
        self._lock = threading.RLock()
        self._closed = False
        self.profile = detect_profile(self.device) if profile is None else profile
        self.tile_info = load_profile_tiles(self.profile)
        self.wait_mode = wait_mode
        self.gpu_resize = gpu_resize

        self.w: EdgeWeights = load_edge_weights(model_dir, lossy=lossy, profile=self.profile, device=self.device)
        cfg = self.w.config
        self.lossy = self.w.lossy
        self.num_images = int(cfg.num_images)
        self.image_size = int(cfg.vision_config.image_size)
        self.patch_size = int(cfg.vision_config.patch_size)
        self.grid = self.image_size // self.patch_size
        self.full_img_tokens = self.num_images * self.grid * self.grid
        self.patch_row_start, self.patch_row_end = self.lossy.patch_rows(self.grid)
        self.patches_per_cam = (self.patch_row_end - self.patch_row_start) * self.grid
        self.n_img = self.lossy.num_image_tokens(self.patches_per_cam, self.num_images, self.grid)
        self.pos_offset = self.full_img_tokens - self.n_img
        self.merge_at = self.lossy.merge_layer
        self.merge_at2 = (
            hier128_stage2_layer(self.merge_at, len(self.w.vit_layers))
            if (self.lossy.tokens == "hier128" and self.merge_at is not None)
            else None
        )
        self.horizon = int(cfg.action_horizon)
        self.action_dim = int(cfg.action_dim)
        self.max_text = _round_up(max_text_tokens, TEXT_BUCKET_STEP)
        self.max_tokens = self.n_img + self.max_text
        self.num_slots = _round_up(max(int(cfg.max_prefix_len), self.max_tokens) + self.horizon, STASH_BLOCK)
        rope_len = max(self.num_slots, self.full_img_tokens + self.max_text + self.horizon)

        text = cfg.text_config
        self.num_layers = int(text.num_hidden_layers)
        self.num_heads = int(text.num_attention_heads)
        self.head_dim = int(text.head_dim)
        self.eps = float(text.rms_norm_eps)
        self.exp_eps = float(cfg.action_expert_config.rms_norm_eps)
        self.exp_width = int(cfg.action_expert_config.hidden_size)
        self.pdl = self.profile.supports_pdl

        # Instance-owned K/V stash and RoPE tables (zero global state).
        self.kv_stash = torch.zeros(self.num_layers, self.num_slots, 2 * self.head_dim,
                                    dtype=torch.bfloat16, device=self.device)
        rope_theta = _extract_rope_theta(text)
        cos, sin = rope_cos_sin(rope_len, self.head_dim, rope_theta)
        self.rope_cos = cos.to(self.device)
        self.rope_sin = sin.to(self.device)
        if self.lossy.tokens in ("pool2", "asym192", "hier128"):
            if self.lossy.patches == "letterbox" and self.lossy.tokens == "pool2":
                r0, r1 = self.patch_row_start, self.patch_row_end
                per = self.grid * self.grid
                img_pos = [
                    c * per + y * self.grid + x
                    for c in range(self.num_images)
                    for y in range(r0, r1 - 1, 2)
                    for x in range(0, self.grid - 1, 2)
                ]
            else:
                img_pos = merged_image_positions(self.lossy.tokens, self.num_images, self.grid)
            txt_pos = list(range(self.full_img_tokens, self.full_img_tokens + self.max_text))
            self.positions = torch.tensor(img_pos + txt_pos, dtype=torch.int64, device=self.device)
        elif self.lossy.patches == "letterbox":
            r0, r1 = self.patch_row_start, self.patch_row_end
            per = self.grid * self.grid
            img_pos = [
                c * per + p
                for c in range(self.num_images)
                for p in range(r0 * self.grid, r1 * self.grid)
            ]
            txt_pos = list(range(self.full_img_tokens, self.full_img_tokens + self.max_text))
            self.positions = torch.tensor(img_pos + txt_pos, dtype=torch.int64, device=self.device)
        else:
            self.positions = torch.arange(self.max_tokens, dtype=torch.int64, device=self.device)
        self.arange_h = torch.arange(self.horizon, dtype=torch.int64, device=self.device)
        self.positions_suf = torch.zeros(self.horizon, dtype=torch.int64, device=self.device)

        # Prefix & expert attention (pure Triton by default; zero vLLM dependency).
        small_prefix = self.max_tokens <= 400
        p_cfg, p_bal = DEFAULT_PREFIX_ATTN_CONFIG, False
        pa = (self.tile_info.get("prefix_attn_small") if small_prefix else None) or self.tile_info.get("prefix_attn")
        if pa:
            p_cfg, p_bal = AttnConfig(*pa["config"]), bool(pa.get("balanced", False))
        kb1, kb2 = (
            merged_key_bias_tiers(self.lossy.tokens, self.num_images, self.grid)
            if self.lossy.prop != "none"
            else ((0, 0.0), (0, 0.0))
        )
        prefix_backend = "triton" if self.lossy.prop_prefix else self.profile.prefix_attn
        self.prefix_attn = PrefixAttention(
            max_tokens=self.max_tokens, num_heads=self.num_heads, head_dim=self.head_dim,
            device=self.device, backend=prefix_backend, config=p_cfg, pdl=self.pdl, balanced=p_bal,
            key_bias=kb1 if self.lossy.prop_prefix else None,
            key_bias2=kb2 if self.lossy.prop_prefix else None,
        )
        self.expert_attn = TritonExpertAttention(
            num_slots=self.num_slots, horizon=self.horizon, num_heads=self.num_heads, head_dim=self.head_dim,
            device=self.device, pdl=self.pdl,
        )
        if self.lossy.prop_expert:
            self.expert_attn.set_key_bias(kb1[0], kb1[1], kb2[0], kb2[1])
        ea = (self.tile_info.get("attn_small") if small_prefix else None) or self.tile_info.get("attn")
        if ea:
            self.expert_attn.set_config(AttnConfig(*ea["config"]))
            self.expert_attn.set_options(
                preload=bool(ea.get("preload", False)) and self.pdl,
                pre_blocks=int(ea.get("pre_blocks", 1)),
                balanced=bool(ea.get("balanced", False)),
                coop=bool(ea.get("coop", False)),
            )

        self._init_staging_buffers()
        self._side: torch.cuda.Stream | None = None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._resizers: dict[tuple[int, int], GpuImageResizer] = {}
        self._denoise_graph: torch.cuda.CUDAGraph | None = None
        self.pool = None
        self.done = torch.cuda.Event(blocking=True)
        self.done_spin = torch.cuda.Event(blocking=False)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)
        self.time_gpu = False
        self.last_gpu_ms = float("nan")
        self.rng = np.random.default_rng()

    def _init_staging_buffers(self) -> None:
        """Allocate one contiguous pinned host/device staging buffer so each call performs a single H2D copy.

        Byte layout of `h_in` / `d_in`:
            [0 : n_pix)                  pixels   uint8   [num_images, H, W, 3]
            [off_ids : off_len)          text_ids int64   [max_text]
            [off_len : off_len + 4)      slot_len int32   [1]  (n_img + actual prompt tokens)
            [off_noise : n_in)           noise    float32 [horizon, action_dim]
        """
        n_pix = self.num_images * self.image_size * self.image_size * 3
        self.off_ids = _round_up(n_pix, 16)
        self.off_len = self.off_ids + 8 * self.max_text
        self.off_noise = self.off_len + 16
        n_in = self.off_noise + 4 * self.horizon * self.action_dim

        self.h_in = torch.zeros(n_in, dtype=torch.uint8, pin_memory=True)
        self.d_in = torch.zeros(n_in, dtype=torch.uint8, device=self.device)
        d = self.d_in
        self.pixels = d[:n_pix].view(self.num_images, self.image_size, self.image_size, 3)
        self.text_ids = d[self.off_ids : self.off_len].view(torch.int64)
        self.slot_len = d[self.off_len : self.off_len + 4].view(torch.int32)
        self.noise = d[self.off_noise :].view(torch.float32).view(self.horizon, self.action_dim)

        hn = self.h_in.numpy()
        self.np_pixels = hn[:n_pix].reshape(self.num_images, self.image_size, self.image_size, 3)
        self.np_ids = hn[self.off_ids : self.off_len].view(np.int64)
        self.np_len = hn[self.off_len : self.off_len + 4].view(np.int32)
        self.np_noise = hn[self.off_noise :].view(np.float32).reshape(self.horizon, self.action_dim)

        self.noise_gvec = None
        if self.w.head_noise_vec is not None:
            self.noise_gvec = self.w.head_noise_vec.to(device=self.device, dtype=torch.float32)
        elif self.lossy.noisekeep != "none":
            self.noise_gvec = torch.full(
                (self.action_dim,), self.lossy.noise_scale, dtype=torch.float32, device=self.device
            )
            self.noise_gvec[int(self.lossy.noisekeep)] = 1.0

        self.actions_dev = torch.zeros(self.horizon, self.action_dim, dtype=torch.float32, device=self.device)
        self.hidden_buf = (
            torch.zeros(self.horizon, self.exp_width, dtype=torch.bfloat16, device=self.device)
            if self.w.head is not None
            else None
        )
        self.h_out = torch.zeros(self.horizon, self.action_dim, dtype=torch.float32, pin_memory=True)
        self.np_out = self.h_out.numpy()

    def bucket(self, num_text_tokens: int) -> int:
        tb = _round_up(max(num_text_tokens, 1), TEXT_BUCKET_STEP)
        if tb > self.max_text:
            raise ValueError(f"prompt of {num_text_tokens} tokens exceeds max_text_tokens={self.max_text}")
        return tb

    # ------------------------------------------------------------------ forward (captured into CUDA graphs)
    def _vit_linear(self, op, x, *, bias=None, gelu: bool = False, residual=None, out=None):
        if isinstance(op, Fp8VitLinearOp):
            xq, xs = x
            return op.gemm_q(xq, xs, gelu=gelu, residual=residual, out=out)
        if isinstance(op, (Lin4W4A8Op, Int8W8A8Op, Int4W4A8Int8Op)):
            xq, xs = x
            return op.gemm_q(xq, xs, bias=bias, gelu=gelu, residual=residual, out=out)
        if isinstance(op, Int4W4A16Op):
            return op(x, bias=bias, gelu=gelu, residual=residual, out=out)
        if hasattr(op, "weight"):  # Bf16LinearOp
            return op(x, bias=bias, gelu=gelu, residual=residual, out=out)
        # NVFP4 op (QuackNvfp4Op / VllmNvfp4Op): takes bf16, returns bf16
        y = op(x, bias=bias)
        if gelu:
            y = F.gelu(y.float(), approximate="tanh").to(y.dtype)
        if residual is not None:
            y = (y.float() + residual.float()).to(y.dtype)
            if out is not None:
                out.copy_(y)
                return out
        return y

    def _vit_layer_norm(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float, prequant: str | None):
        if prequant == "fp8_token":
            return vk.layer_norm(x, w, b, eps, quant=True)
        if prequant == "int8_token":
            return layer_norm_int8(x, w, b, eps)
        return vk.layer_norm(x, w, b, eps, quant=False)

    def _vit_prequant(self, x: torch.Tensor, prequant: str | None):
        if prequant == "fp8_token":
            return vk.token_quant(x)
        if prequant == "int8_token":
            return int8_token_quant(x)
        return x

    def _vit_attn(self, qkv: torch.Tensor, cam_seqs: tuple[int, ...], heads: int, hd: int, scale: float,
                  attn_out: torch.Tensor) -> None:
        if self.profile.vit_attn == "triton" and len(cam_seqs) == 2 and all(s % 32 == 0 for s in cam_seqs):
            if cam_seqs[0] != cam_seqs[1] or sum(cam_seqs) <= 320:
                vk.vit_attention_varlen(qkv, cam_seqs, heads, hd, scale, out=attn_out)
                return
        attn_bm = (vk.TUNED_VIT_ATTN or vk.DEFAULT_VIT_ATTN_CONFIG).block_m
        if len(set(cam_seqs)) == 1:
            s = cam_seqs[0]
            if self.profile.vit_attn == "triton" and (s & (s - 1) == 0) and s % attn_bm == 0:
                vk.vit_attention(qkv, len(cam_seqs), s, heads, hd, scale, out=attn_out)
            else:
                vk.vit_attention_sdpa(qkv, len(cam_seqs), s, heads, hd, scale, out=attn_out)
            return
        off = 0
        for s in cam_seqs:
            qkv_c = qkv[off : off + s]
            out_c = attn_out[off : off + s]
            if self.profile.vit_attn == "triton" and (s & (s - 1) == 0) and s % attn_bm == 0:
                vk.vit_attention(qkv_c, 1, s, heads, hd, scale, out=out_c)
            else:
                vk.vit_attention_sdpa(qkv_c, 1, s, heads, hd, scale, out=out_c)
            off += s

    # ---- Stage 1: SigLIP vision encoder + Gemma text embeddings
    def _encode_images_and_text(self, tb: int) -> torch.Tensor:
        w = self.w
        n_img = self.num_images
        r0, r1 = self.patch_row_start, self.patch_row_end
        seq = self.patches_per_cam
        d = int(w.config.vision_config.hidden_size)
        rows = n_img * seq
        if self.profile.vit_triton and self.image_size % self.patch_size == 0:
            h = vk.patch_embed(
                self.pixels, w.patch_w_nhwc_bf16, w.patch_b32, w.pos_emb32,
                patch_size=self.patch_size, row_start=r0, row_end=r1,
            )
        else:
            x = self.pixels.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
            emb = F.conv2d(x, w.patch_w32, w.patch_b32, stride=self.patch_size)
            h_full = (emb.flatten(2).transpose(1, 2) + w.pos_emb32).to(torch.bfloat16)
            if (r0, r1) != (0, self.grid):
                h_full = h_full[:, r0 * self.grid : r1 * self.grid]
            h = h_full.reshape(rows, d).contiguous()
        heads = int(w.config.vision_config.num_attention_heads)
        hd = d // heads
        scale = hd ** -0.5
        eps = float(w.config.vision_config.layer_norm_eps)
        cam_seqs: tuple[int, ...] = (seq,) * n_img
        attn_out = torch.empty(rows, d, dtype=torch.bfloat16, device=self.device)
        q_half = (self.grid // 2) * (self.grid // 2)

        for li, layer in enumerate(w.vit_layers):
            if li == self.merge_at:
                if self.lossy.tokens == "pool2":
                    h = pool2(h, n_img, r1 - r0, self.grid).contiguous()
                    cam_seqs = (((r1 - r0) // 2) * (self.grid // 2),) * n_img
                elif self.lossy.tokens in ("asym192", "hier128"):
                    h = asym192_pool(h, self.grid).contiguous()
                    cam_seqs = (q_half, self.grid * (self.grid // 2))
                attn_out = torch.empty_like(h)
            if self.merge_at2 is not None and li == self.merge_at2:
                h = hier128_wrist_pool(h, self.grid).contiguous()
                cam_seqs = (q_half, q_half)
                attn_out = torch.empty_like(h)

            qkv_pq = getattr(layer.qkv, "prequant", None)
            x1 = self._vit_layer_norm(h, layer.ln1_w, layer.ln1_b, eps, qkv_pq)
            qkv = self._vit_linear(layer.qkv, x1, bias=layer.qkv_bias)
            self._vit_attn(qkv, cam_seqs, heads, hd, scale, attn_out)
            o_pq = getattr(layer.o, "prequant", None)
            self._vit_linear(layer.o, self._vit_prequant(attn_out, o_pq), bias=layer.o_b, residual=h, out=h)

            fc1_pq = getattr(layer.fc1, "prequant", None)
            fc2_pq = getattr(layer.fc2, "prequant", None)
            x2 = self._vit_layer_norm(h, layer.ln2_w, layer.ln2_b, eps, fc1_pq)
            mid = self._vit_linear(layer.fc1, x2, bias=layer.fc1_bias, gelu=True)
            self._vit_linear(layer.fc2, self._vit_prequant(mid, fc2_pq), bias=layer.fc2_bias, residual=h, out=h)

        if self.merge_at2 is not None and self.merge_at2 >= len(w.vit_layers):
            h = hier128_wrist_pool(h, self.grid).contiguous()

        proj_pq = getattr(w.proj, "prequant", None)
        feats = self._vit_layer_norm(h, w.post_ln_w, w.post_ln_b, eps, proj_pq)
        img = self._vit_linear(w.proj, feats, bias=w.proj_b)
        if self.merge_at is None and self.lossy.tokens == "pool2":
            img = pool2(img, n_img, r1 - r0, self.grid).contiguous()
        elif self.merge_at is None and self.lossy.tokens == "asym192":
            img = asym192_pool(img, self.grid).contiguous()
        txt = F.embedding(self.text_ids[:tb], w.embed_tokens) * w.normalizer
        return torch.cat([img, txt], dim=0)

    # ---- Stage 2: Bidirectional PaliGemma prefix (writes per-layer K/V into self.kv_stash)
    def _prefix_layers(self, h: torch.Tensor, tb: int) -> None:
        positions = self.positions[: self.n_img + tb]
        self.prefix_attn.set_prefix_len(self.slot_len)
        residual = None
        pending = True
        pdl = self.pdl
        tail_start = self.w.tail_kv_start

        for i, layer in enumerate(self.w.prefix_layers):
            if tail_start is not None and i == tail_start:
                x = add_rmsnorm(h if pending else residual, residual if pending else None,
                                self.w.tail_ones_w32, self.eps, pdl=pdl)
                kv_all = F.linear(x, self.w.tail_kv_w)
                rope_stash_kv_batch(kv_all, positions, self.rope_cos, self.rope_sin,
                                    self.kv_stash[tail_start:], self.head_dim, pdl=pdl)
                break

            if layer.kv_only:
                if residual is None:
                    residual = h
                    x = add_rmsnorm(h, None, layer.pre_w32, self.eps, pdl=pdl)
                elif pending:
                    x = add_rmsnorm(h, residual, layer.pre_w32, self.eps, pdl=pdl)
                else:
                    x = add_rmsnorm(residual, None, layer.pre_w32, self.eps, pdl=pdl)
                kv_in = F.linear(x, layer.qkv)
                rope_stash_kv_only(kv_in, positions, self.rope_cos, self.rope_sin, self.kv_stash[i],
                                   self.head_dim, pdl=pdl)
                pending = False
                continue

            qkv_pq = getattr(layer.qkv, "prequant", None)
            if residual is None:
                residual = h
                norm_in, norm_res = h, None
            elif pending:
                norm_in, norm_res = h, residual
            else:
                norm_in, norm_res = residual, None

            if qkv_pq == "fp8_token":
                xq, xs = add_rmsnorm_fp8(norm_in, norm_res, layer.pre_w32, self.eps, pdl=pdl)
                qkv = layer.qkv.gemm_q(xq, xs)
            elif qkv_pq == "int8_token":
                xq, xs = add_rmsnorm_int8(norm_in, norm_res, layer.pre_w32, self.eps, pdl=pdl)
                qkv = layer.qkv.gemm_q(xq, xs)
            else:
                x = add_rmsnorm(norm_in, norm_res, layer.pre_w32, self.eps, pdl=pdl)
                qkv = layer.qkv(x)

            q, _ = rope_stash_direct(qkv, positions, self.rope_cos, self.rope_sin, self.kv_stash[i],
                                     self.num_heads, self.head_dim, pdl=pdl)
            attn_y = self.prefix_attn(q, self.kv_stash[i], self.slot_len)
            h = layer.o(attn_y)
            pending = True

            gu_pq = getattr(layer.gate_up, "prequant", None)
            if gu_pq == "fp8_token":
                xq, xs = add_rmsnorm_fp8(h, residual, layer.post_w32, self.eps, pdl=pdl)
                gu = layer.gate_up.gemm_q(xq, xs)
            elif gu_pq == "int8_token":
                xq, xs = add_rmsnorm_int8(h, residual, layer.post_w32, self.eps, pdl=pdl)
                gu = layer.gate_up.gemm_q(xq, xs)
            else:
                gu = layer.gate_up(add_rmsnorm(h, residual, layer.post_w32, self.eps, pdl=pdl))

            dn_pq = getattr(layer.down, "prequant", None)
            if dn_pq == "fp8_token":
                mq, ms = gelu_mul_fp8(gu, pdl=pdl)
                h = layer.down.gemm_q(mq, ms)
            elif dn_pq == "int8_token":
                mq, ms = gelu_mul_int8(gu, pdl=pdl)
                h = layer.down.gemm_q(mq, ms)
            else:
                h = layer.down(gelu_mul(gu, pdl=pdl))

    def _prefetch_expert(self, i: int) -> None:
        main = torch.cuda.current_stream()
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        self._side.wait_stream(main)
        el = self.w.expert_layers[i]
        ws = [x if isinstance(x, torch.Tensor) else x.data for x in (el.qkv, el.o, el.gate_up, el.down)]
        with torch.cuda.stream(self._side):
            l2_prefetch(ws, self.profile.l2_prefetch_ctas)

    def _expert_linear(self, w, x: torch.Tensor, *, gelu_mul: bool = False) -> torch.Tensor:
        n, k, wfmt = _wshape(w)
        n_eff = n // 2 if gelu_mul else n
        return skinny_splitk(x, w, splitk_config(n_eff, k, wfmt, gelu_mul), gelu_mul=gelu_mul, pdl=self.pdl)

    # ---- Stage 3: Flow-matching Action Expert denoising + optional SamplerHead
    def _denoise(self) -> None:
        w = self.w
        sched = w.schedule
        self.positions_suf.copy_(self.arange_h + self.slot_len + self.pos_offset)
        self.expert_attn.set_prefix_len(self.slot_len)
        g = w.head_noise
        if self.noise_gvec is not None:
            x_t = self.noise * self.noise_gvec
        elif g == 1.0:
            x_t = self.noise
        else:
            x_t = self.noise * g

        prefetching = self.profile.l2_prefetch_ctas > 0
        if prefetching:
            self._prefetch_expert(0)
        last_layer = self.num_layers - 1
        v_prev = None
        try:
            for s in range(sched.num_steps):
                table = w.ada_table[s]
                h, x = gated_res_adarms(
                    F.linear(x_t, w.action_in_w32, w.action_in_b32),
                    None, None, table[0, 0], table[0, 1], self.exp_eps, pdl=self.pdl,
                )
                for i, layer in enumerate(w.expert_layers):
                    if prefetching and not (i == last_layer and s == sched.num_steps - 1):
                        self._prefetch_expert((i + 1) % self.num_layers)
                    if self.profile.splitk_rope:
                        n, k, wfmt = _wshape(layer.qkv)
                        rope = dict(positions=self.positions_suf, cos=self.rope_cos, sin=self.rope_sin,
                                    slot_offset=self.slot_len, kv=self.kv_stash[i],
                                    num_q_heads=self.num_heads, head_dim=self.head_dim)
                        q = skinny_splitk(x, layer.qkv, splitk_config(n, k, wfmt, False), pdl=self.pdl, rope=rope)
                    else:
                        qkv = self._expert_linear(layer.qkv, x)
                        q, _ = rope_stash_direct(qkv, self.positions_suf, self.rope_cos, self.rope_sin,
                                                 self.kv_stash[i], self.num_heads, self.head_dim,
                                                 slot_offset=self.slot_len, pdl=self.pdl)
                    o = self._expert_linear(layer.o, self.expert_attn(q, self.kv_stash[i]))
                    h, x = gated_res_adarms(h, o, table[2 * i, 2], table[2 * i + 1, 0], table[2 * i + 1, 1],
                                            self.exp_eps, pdl=self.pdl)
                    mid = self._expert_linear(layer.gate_up, x, gelu_mul=True)
                    y = self._expert_linear(layer.down, mid)
                    nxt = 2 * i + 2
                    h, x = gated_res_adarms(h, y, table[2 * i + 1, 2], table[nxt, 0], table[nxt, 1],
                                            self.exp_eps, store_h=i < last_layer, pdl=self.pdl)
                if self.hidden_buf is not None and s == sched.num_steps - 1:
                    self.hidden_buf.copy_(x)
                v_t = F.linear(x, w.action_out_w, w.action_out_b)
                dt, beta = sched.steps[s], sched.betas[s]
                if beta == 0.0:
                    x_t = x_t + dt * v_t
                else:
                    x_t = torch.add(x_t, v_t, alpha=dt * (1.0 + beta))
                    x_t.add_(v_prev, alpha=-dt * beta)
                v_prev = v_t
        finally:
            if prefetching:
                torch.cuda.current_stream().wait_stream(self._side)

        if w.head is not None:
            x_t = w.head(self.hidden_buf[None], x_t[None], self.noise[None])[0]
        self.actions_dev.copy_(x_t)

    def _forward(self, tb: int) -> None:
        self._prefix_layers(self._encode_images_and_text(tb), tb)
        self._denoise()

    # ------------------------------------------------------------------ graph capture & inference
    def _prime_staging(self, tb: int) -> None:
        self.np_ids[:] = 2
        self.np_len[0] = self.n_img + tb
        self.np_noise[:] = 0.0

    def _capture_body(self, body, warmup: int = 2) -> torch.cuda.CUDAGraph:
        self.d_in.copy_(self.h_in)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(self.device)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            body()
        torch.cuda.synchronize(self.device)
        return g

    def close(self) -> None:
        """Release captured CUDA graphs and mark the engine closed (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self.graphs.clear()
            self._resizers.clear()
            self._denoise_graph = None
            self.pool = None
            self._side = None
            self._closed = True

    def __enter__(self) -> "EdgeEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("EdgeEngine is closed")

    @torch.inference_mode()
    def capture(self, num_text_tokens: int | Sequence[int] | None = None) -> None:
        """Pre-capture CUDA graphs for the specified text-length bucket(s), or all buckets if None."""
        with self._lock:
            self._check_open()
            lengths = (list(range(TEXT_BUCKET_STEP, self.max_text + 1, TEXT_BUCKET_STEP))
                       if num_text_tokens is None
                       else ([num_text_tokens] if isinstance(num_text_tokens, int) else list(num_text_tokens)))
            for tb in sorted({self.bucket(n) for n in lengths}):
                if tb not in self.graphs:
                    self._prime_staging(tb)
                    self.graphs[tb] = self._capture_body(lambda tb=tb: self._forward(tb))

    def _get_resizer(self, in_h: int, in_w: int) -> GpuImageResizer:
        key = (in_h, in_w)
        resizer = self._resizers.get(key)
        if resizer is None:
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            resizer = GpuImageResizer(
                self.num_images, in_h, in_w, self.image_size, self.pixels, pool=self.pool
            )
            self._resizers[key] = resizer
        return resizer

    def _wait_done(self) -> None:
        if self.wait_mode == "event":
            self.done.synchronize()  # cudaEventBlockingSync: sleeps in OS futex (~0-5% CPU) and releases GIL
            return
        if self.wait_mode == "spin":
            while not self.done_spin.query():
                pass
            return
        # "hybrid": bounded 250 us spin-poll for sub-millisecond jobs, then zero-CPU blocking event fallback.
        deadline = time.perf_counter() + 0.00025
        while not self.done_spin.query():
            if time.perf_counter() >= deadline:
                self.done.record()
                self.done.synchronize()
                break

    @torch.inference_mode()
    def infer(self, images_u8, token_ids: Sequence[int], noise: np.ndarray | None = None,
              seed: int | None = None) -> np.ndarray:
        """Run one captured CUDA-graph inference pass.

        Args:
            images_u8: Sequence of uniform-shape `[H, W, 3]` uint8 CPU arrays (resized in-graph via
                `GpuImageResizer` when `(H, W) != (image_size, image_size)` and `gpu_resize=True`),
                or a `[num_images, image_size, image_size, 3]` uint8 CUDA tensor.
            token_ids: Prompt + state token IDs (`len(token_ids) <= max_text_tokens`).
            noise: Optional explicit initial flow noise `[horizon, action_dim]` float32 (must be finite).
            seed: Optional RNG seed when `noise` is omitted.

        Returns:
            Normalized model actions with shape `[horizon, action_dim]` (`float32`).
        """
        with self._lock:
            self._check_open()
            t = len(token_ids)
            tb = self.bucket(t)
            if tb not in self.graphs:
                self.capture(t)
            gpu_imgs = isinstance(images_u8, torch.Tensor) and images_u8.is_cuda
            resizer: GpuImageResizer | None = None
            if not gpu_imgs:
                if len(images_u8) != self.num_images:
                    raise ValueError(f"expected {self.num_images} images, got {len(images_u8)}")
                shapes = {im.shape for im in images_u8}
                target_shape = (self.image_size, self.image_size, 3)
                if len(shapes) == 1 and next(iter(shapes)) == target_shape:
                    for k in range(self.num_images):
                        np.copyto(self.np_pixels[k], images_u8[k], casting="no")
                elif self.gpu_resize and len(shapes) == 1:
                    h_in, w_in, ch = next(iter(shapes))
                    if ch != 3:
                        raise ValueError(f"expected 3-channel uint8 images, got shape {(h_in, w_in, ch)}")
                    resizer = self._get_resizer(h_in, w_in)
                    for k in range(self.num_images):
                        np.copyto(resizer.np_raw[k], images_u8[k], casting="no")
                else:
                    for k in range(self.num_images):
                        np.copyto(self.np_pixels[k], image_to_uint8(images_u8[k], self.image_size), casting="no")
            self.np_ids[:t] = token_ids
            self.np_ids[t:tb] = 0
            self.np_len[0] = self.n_img + t
            if noise is not None:
                noise_arr = np.asarray(noise, dtype=np.float32)
                expected_shape = (self.horizon, self.action_dim)
                if noise_arr.shape != expected_shape:
                    raise ValueError(f"noise must have shape {expected_shape}, got {noise_arr.shape}")
                if not np.isfinite(noise_arr).all():
                    raise ValueError("noise contains non-finite values")
                self.np_noise[:] = noise_arr
            else:
                rng = self.rng if seed is None else np.random.default_rng(seed)
                self.np_noise[:] = rng.standard_normal((self.horizon, self.action_dim), dtype=np.float32)

            try:
                if self.time_gpu:
                    self.ev_start.record()
                if gpu_imgs:
                    self.d_in[self.off_ids :].copy_(self.h_in[self.off_ids :], non_blocking=True)
                    self.pixels.copy_(images_u8, non_blocking=True)
                elif resizer is not None:
                    resizer.d_raw.copy_(resizer.h_raw, non_blocking=True)
                    self.d_in[self.off_ids :].copy_(self.h_in[self.off_ids :], non_blocking=True)
                    resizer.graph.replay()
                else:
                    self.d_in.copy_(self.h_in, non_blocking=True)
                self.graphs[tb].replay()
                self.h_out.copy_(self.actions_dev, non_blocking=True)
                if self.time_gpu:
                    self.ev_end.record()
                if self.wait_mode == "event":
                    self.done.record()
                else:
                    self.done_spin.record()
                self._wait_done()
                if self.time_gpu:
                    self.last_gpu_ms = self.ev_start.elapsed_time(self.ev_end)
                return self.np_out.copy()
            except Exception:
                reset_splitk_locks()
                raise

    @torch.inference_mode()
    def infer_many(self, images_u8, token_ids: Sequence[int], noises: np.ndarray) -> np.ndarray:
        """Sample `S` action chunks for one observation (prefix runs once; denoise replays `S - 1` times on kv_stash).

        Args:
            images_u8: Same image input accepted by `infer()`.
            token_ids: Prompt + state token IDs.
            noises: Finite `float32` array of shape `(S >= 1, horizon, action_dim)`.

        Returns:
            Normalized model actions of shape `(S, horizon, action_dim)` (`float32`).
        """
        with self._lock:
            self._check_open()
            noises = np.ascontiguousarray(noises, dtype=np.float32)
            if noises.ndim != 3 or noises.shape[0] < 1 or noises.shape[1:] != (self.horizon, self.action_dim):
                raise ValueError(
                    f"noises must have shape (S>=1, {self.horizon}, {self.action_dim}), got {noises.shape}"
                )
            if not np.isfinite(noises).all():
                raise ValueError("noises contains non-finite values")
            n = len(noises)
            out = np.empty((n, self.horizon, self.action_dim), dtype=np.float32)
            out[0] = self.infer(images_u8, token_ids, noise=noises[0])
            if n == 1:
                return out
            if self._denoise_graph is None:
                self._denoise_graph = self._capture_body(self._denoise)
            src = torch.from_numpy(noises[1:]).pin_memory().to(self.device, non_blocking=True)
            acts = torch.empty_like(src)
            for s in range(n - 1):
                self.noise.copy_(src[s])
                self._denoise_graph.replay()
                acts[s].copy_(self.actions_dev)
            out[1:] = acts.cpu().numpy()
            return out

    @torch.inference_mode()
    def profile_stages(self, num_text_tokens: int = 60, iters: int = 200) -> dict[str, float]:
        """Measure average GPU milliseconds per stage (`vision_embed`, `prefix`, `denoise`, `total`) in CUDA graphs."""
        with self._lock:
            self._check_open()
            tb = self.bucket(num_text_tokens)
            self._prime_staging(tb)
            pb = self.n_img + tb
            hs = torch.zeros(pb, self.w.config.text_config.hidden_size, dtype=torch.bfloat16, device=self.device)
            g_vis = self._capture_body(lambda: hs.copy_(self._encode_images_and_text(tb)))
            g_pre = self._capture_body(lambda: self._prefix_layers(hs.clone(), tb))
            g_den = self._capture_body(self._denoise)
            if tb not in self.graphs:
                self.graphs[tb] = self._capture_body(lambda: self._forward(tb))
            out = {}
            for name, g in (("vision_embed", g_vis), ("prefix", g_pre), ("denoise", g_den), ("total", self.graphs[tb])):
                g.replay()
                torch.cuda.synchronize(self.device)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(iters):
                    g.replay()
                b.record()
                torch.cuda.synchronize(self.device)
                out[name] = a.elapsed_time(b) / iters
            return out


# ============================================================================== EdgePolicy: OpenPI Wrapper


class EdgePolicy:
    """OpenPI-compatible policy wrapper around `EdgeEngine` + `Pi05DroidCodec` (zero vLLM).

    Accepts raw DROID or LIBERO observation dicts (uint8/float RGB images at arbitrary resolution, joint/gripper
    state, and task prompt) and returns unnormalized `float64` robot actions plus per-stage wall timings.
    """

    def __init__(
        self,
        model_dir: str,
        *,
        lossy: LossyConfig | str | None = None,
        profile: ArchProfile | None = None,
        device: str | torch.device = "cuda",
        capture_all: bool = True,
        wait_mode: str = "event",
        gpu_resize: bool = True,
    ):
        self.engine = EdgeEngine(model_dir, lossy=lossy, profile=profile, device=device,
                                 wait_mode=wait_mode, gpu_resize=gpu_resize)
        self.codec = Pi05DroidCodec(model_dir, self.engine.w.config)
        if capture_all:
            self.engine.capture()
        cfg = self.engine.w.config
        self.metadata = {
            "server": "pi05_edge",
            "engine": "edge",
            "model": str(model_dir),
            "action_horizon": int(cfg.action_horizon),
            "action_dim": int(cfg.robot_action_dim),
            "lossy": self.engine.lossy.label(),
            "lossy_digest": self.engine.lossy.digest(),
            "arch_profile": self.engine.profile.to_dict(),
            "weight_mb": round(self.engine.w.weight_bytes / (1024 * 1024), 1),
            "quant_summary": self.engine.w.quant_summary,
            "wait_mode": wait_mode,
        }

    def infer(self, obs: dict) -> dict[str, Any]:
        """Run preprocessing, CUDA-graph inference, and action unnormalization on one OpenPI observation dict.

        Returns:
            `{"actions": ndarray[H, robot_action_dim] float64, "policy_timing": {prep_ms, gpu_ms, post_ms, infer_ms}}`.
        """
        t0 = time.perf_counter()
        parsed = self.codec.observation(obs)
        ids = self.codec.prompt_ids_only(parsed)
        raw_imgs = ([parsed.exterior_image, parsed.wrist_image]
                    if hasattr(parsed, "exterior_image") else [parsed.image, parsed.wrist_image])
        imgs = prepare_raw_images_for_engine(
            raw_imgs, self.engine.image_size,
            gpu_resize=self.engine.gpu_resize, device=self.engine.device,
        )
        t_prep = time.perf_counter()
        noise = obs.get("noise")
        seed = obs.get("seed")
        norm_actions = self.engine.infer(
            imgs, ids,
            noise=None if noise is None else np.asarray(noise, np.float32),
            seed=None if seed is None else int(seed),
        )
        t_gpu = time.perf_counter()
        ref = parsed if self.codec.delta_action_dims else None
        actions = np.asarray(self.codec.actions(norm_actions, ref), dtype=np.float64)
        t1 = time.perf_counter()
        return {
            "actions": actions,
            "policy_timing": {
                "prep_ms": (t_prep - t0) * 1e3,
                "gpu_ms": (t_gpu - t_prep) * 1e3,
                "post_ms": (t1 - t_gpu) * 1e3,
                "infer_ms": (t1 - t0) * 1e3,
            },
        }

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> "EdgePolicy":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
