"""Standalone zero-vLLM π0.5 inference engine (`EdgeEngine` and `EdgePolicy`).

Designed for Jetson-class edge GPUs (AGX Thor SM110 primary, Orin SM87 best-effort) and RTX PRO 6000 Blackwell (SM120):
  - Zero `vllm` imports (ARM64/JetPack friendly, low RAM/VRAM footprint ~1.7-3.2 GB).
  - Instance-owned K/V stash (no global `_STASH` registry, no monkey-patched weights).
  - Single CUDA graph per 16-token text bucket with GIL-releasing `cudaEventSynchronize` wait (0% CPU spin).
  - Architecture-aware kernel profiles (`ArchProfile`) supporting BF16, FP8, W4A8 (`lin4`), W4A16 (`int4_g128`), and NVFP4.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm.arch_profiles import ArchProfile, detect_profile, load_profile_tiles
from pi05_vllm.codec import Pi05DroidCodec
from pi05_vllm.edge.loader import EdgeWeights, Fp8VitLinearOp, load_edge_weights
from pi05_vllm.edge.preprocess import prepare_images_u8
from pi05_vllm.lossy import LossyConfig
from pi05_vllm.ops import vit_kernels as vk
from pi05_vllm.ops.act_quant import add_rmsnorm_fp8, gelu_mul_fp8
from pi05_vllm.ops.dense_attn import DEFAULT_PREFIX_ATTN_CONFIG, PrefixAttention
from pi05_vllm.ops.expert_attn import AttnConfig, TritonExpertAttention
from pi05_vllm.ops.fused_adarms import gated_res_adarms
from pi05_vllm.ops.l2_prefetch import l2_prefetch
from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul
from pi05_vllm.ops.quant_linear import Int4W4A16Op, Lin4W4A8Op
from pi05_vllm.ops.rope_stash import STASH_BLOCK, rope_cos_sin, rope_stash_direct, rope_stash_kv_only
from pi05_vllm.ops.skinny_gemm import reset_splitk_locks, skinny_splitk, splitk_config

TEXT_BUCKET_STEP = 16


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _wshape(w) -> tuple[int, int, int]:
    if isinstance(w, torch.Tensor):
        return w.shape[0], w.shape[1], 0
    return w.data.shape[0], w.k, w.wfmt


class EdgeEngine:
    """Self-contained CUDA-graph inference engine for π0.5 (single robot, strict newest-frame inference)."""

    def __init__(
        self,
        model_dir: str,
        *,
        lossy: LossyConfig | str | None = None,
        profile: ArchProfile | None = None,
        device: str | torch.device = "cuda",
        max_text_tokens: int = 200,
        wait_mode: str = "event",   # "event" (0% CPU, releases GIL) | "spin" (legacy busy-wait)
        gpu_resize: bool = True,
    ):
        if wait_mode not in ("event", "spin"):
            raise ValueError(f"wait_mode must be 'event' or 'spin', got {wait_mode!r}")
        self.model_dir = str(model_dir)
        self.device = torch.device(device)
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
        self.n_img = self.num_images * self.grid * self.grid
        self.horizon = int(cfg.action_horizon)
        self.action_dim = int(cfg.action_dim)
        self.max_text = _round_up(max_text_tokens, TEXT_BUCKET_STEP)
        self.max_tokens = self.n_img + self.max_text
        self.num_slots = _round_up(max(int(cfg.max_prefix_len), self.max_tokens) + self.horizon, STASH_BLOCK)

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
        rope_theta = float(getattr(text.rope_parameters, "rope_theta", 10000.0))
        cos, sin = rope_cos_sin(self.num_slots, self.head_dim, rope_theta)
        self.rope_cos = cos.to(self.device)
        self.rope_sin = sin.to(self.device)
        self.positions = torch.arange(self.max_tokens, dtype=torch.int64, device=self.device)
        self.arange_h = torch.arange(self.horizon, dtype=torch.int64, device=self.device)
        self.positions_suf = torch.zeros(self.horizon, dtype=torch.int64, device=self.device)

        # Prefix & expert attention (pure Triton by default; zero vLLM dependency).
        p_cfg, p_bal = DEFAULT_PREFIX_ATTN_CONFIG, False
        if self.tile_info.get("prefix_attn"):
            pa = self.tile_info["prefix_attn"]
            p_cfg, p_bal = AttnConfig(*pa["config"]), bool(pa.get("balanced", False))
        self.prefix_attn = PrefixAttention(
            max_tokens=self.max_tokens, num_heads=self.num_heads, head_dim=self.head_dim,
            device=self.device, backend=self.profile.prefix_attn, config=p_cfg, pdl=self.pdl, balanced=p_bal,
        )
        self.expert_attn = TritonExpertAttention(
            num_slots=self.num_slots, horizon=self.horizon, num_heads=self.num_heads, head_dim=self.head_dim,
            device=self.device, pdl=self.pdl,
        )
        if self.tile_info.get("attn"):
            ea = self.tile_info["attn"]
            self.expert_attn.set_config(AttnConfig(*ea["config"]))
            self.expert_attn.set_options(
                preload=bool(ea.get("preload", False)) and self.pdl,
                pre_blocks=int(ea.get("pre_blocks", 1)),
                balanced=bool(ea.get("balanced", False)),
                coop=bool(ea.get("coop", False)),
            )

        # Single pinned staging buffer -> one H2D copy per call.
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
        if self.lossy.noisekeep != "none":
            self.noise_gvec = torch.full((self.action_dim,), self.lossy.noise_scale, dtype=torch.float32, device=self.device)
            self.noise_gvec[int(self.lossy.noisekeep)] = 1.0

        self.actions_dev = torch.zeros(self.horizon, self.action_dim, dtype=torch.float32, device=self.device)
        self.hidden_buf = (torch.zeros(self.horizon, self.exp_width, dtype=torch.bfloat16, device=self.device)
                           if self.w.head is not None else None)
        self.h_out = torch.zeros(self.horizon, self.action_dim, dtype=torch.float32, pin_memory=True)
        self.np_out = self.h_out.numpy()
        self._side: torch.cuda.Stream | None = None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._denoise_graph: torch.cuda.CUDAGraph | None = None
        self.pool = None
        self.done = torch.cuda.Event(blocking=True)
        self.done_spin = torch.cuda.Event(blocking=False)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)
        self.time_gpu = False
        self.last_gpu_ms = float("nan")
        self.rng = np.random.default_rng()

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
        if isinstance(op, Lin4W4A8Op):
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

    def _encode_images_and_text(self, tb: int) -> torch.Tensor:
        w = self.w
        x = self.pixels.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
        emb = F.conv2d(x, w.patch_w32, w.patch_b32, stride=self.patch_size)
        emb = (emb.flatten(2).transpose(1, 2) + w.pos_emb32).to(torch.bfloat16)
        n_img, seq, d = emb.shape
        rows = n_img * seq
        h = emb.reshape(rows, d).contiguous()
        heads = int(w.config.vision_config.num_attention_heads)
        hd = d // heads
        scale = hd ** -0.5
        eps = float(w.config.vision_config.layer_norm_eps)
        attn_out = torch.empty(rows, d, dtype=torch.bfloat16, device=self.device)
        use_triton_attn = self.profile.vit_attn == "triton" and (seq & (seq - 1) == 0)

        for layer in w.vit_layers:
            qkv_fp8 = getattr(layer.qkv, "prequant", None) == "fp8_token"
            x1 = vk.layer_norm(h, layer.ln1_w, layer.ln1_b, eps, quant=qkv_fp8)
            qkv = self._vit_linear(layer.qkv, x1, bias=layer.qkv_bias)
            if use_triton_attn:
                vk.vit_attention(qkv, n_img, seq, heads, hd, scale, out=attn_out)
            else:
                vk.vit_attention_sdpa(qkv, n_img, seq, heads, hd, scale, out=attn_out)
            vk.vit_gemm(attn_out, layer.o_w, bias=layer.o_b, residual=h, out=h)

            fc1_fp8 = getattr(layer.fc1, "prequant", None) == "fp8_token"
            fc2_fp8 = getattr(layer.fc2, "prequant", None) == "fp8_token"
            x2 = vk.layer_norm(h, layer.ln2_w, layer.ln2_b, eps, quant=fc1_fp8)
            mid = self._vit_linear(layer.fc1, x2, bias=layer.fc1_bias, gelu=True)
            if fc2_fp8:
                mid_in = vk.token_quant(mid)
            else:
                mid_in = mid
            self._vit_linear(layer.fc2, mid_in, bias=layer.fc2_bias, residual=h, out=h)

        feats = vk.layer_norm(h, w.post_ln_w, w.post_ln_b, eps)
        img = vk.vit_gemm(feats, w.proj_w, bias=w.proj_b)
        txt = F.embedding(self.text_ids[:tb], w.embed_tokens) * w.normalizer
        return torch.cat([img, txt], dim=0)

    def _prefix_layers(self, h: torch.Tensor, tb: int) -> None:
        positions = self.positions[: self.n_img + tb]
        self.prefix_attn.set_prefix_len(self.slot_len)
        residual = None
        pending = True
        pdl = self.pdl

        for i, layer in enumerate(self.w.prefix_layers):
            if residual is None:
                residual = h
                x = add_rmsnorm(h, None, layer.pre_w32, self.eps, pdl=pdl)
            elif pending:
                x = add_rmsnorm(h, residual, layer.pre_w32, self.eps, pdl=pdl)
            else:
                x = add_rmsnorm(residual, None, layer.pre_w32, self.eps, pdl=pdl)

            if layer.kv_only:
                kv_in = F.linear(x, layer.qkv_w)
                rope_stash_kv_only(kv_in, positions, self.rope_cos, self.rope_sin, self.kv_stash[i],
                                   self.head_dim, pdl=pdl)
                pending = False
                continue

            qkv = F.linear(x, layer.qkv_w)
            q, _ = rope_stash_direct(qkv, positions, self.rope_cos, self.rope_sin, self.kv_stash[i],
                                     self.num_heads, self.head_dim, pdl=pdl)
            h = F.linear(self.prefix_attn(q, self.kv_stash[i], self.slot_len), layer.o_w)
            pending = True

            if getattr(layer.gate_up, "prequant", None) == "fp8_token":
                xq, xs = add_rmsnorm_fp8(h, residual, layer.post_w32, self.eps, pdl=pdl)
                gu = layer.gate_up.gemm_q(xq, xs)
            else:
                gu = layer.gate_up(add_rmsnorm(h, residual, layer.post_w32, self.eps, pdl=pdl))

            if getattr(layer.down, "prequant", None) == "fp8_token":
                mq, ms = gelu_mul_fp8(gu, pdl=pdl)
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

    def _denoise(self) -> None:
        w = self.w
        sched = w.schedule
        self.positions_suf.copy_(self.arange_h + self.slot_len)
        self.expert_attn.set_prefix_len(self.slot_len)
        g = w.head_noise
        if g == 1.0:
            x_t = self.noise
        elif self.noise_gvec is not None:
            x_t = self.noise * self.noise_gvec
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

    @torch.inference_mode()
    def capture(self, num_text_tokens: int | Sequence[int] | None = None) -> None:
        lengths = (list(range(TEXT_BUCKET_STEP, self.max_text + 1, TEXT_BUCKET_STEP))
                   if num_text_tokens is None
                   else ([num_text_tokens] if isinstance(num_text_tokens, int) else list(num_text_tokens)))
        for tb in sorted({self.bucket(n) for n in lengths}):
            if tb not in self.graphs:
                self._prime_staging(tb)
                self.graphs[tb] = self._capture_body(lambda tb=tb: self._forward(tb))

    def _wait_done(self) -> None:
        if self.wait_mode == "event":
            self.done.synchronize()  # cudaEventBlockingSync: sleeps in OS futex (~0-5% CPU) and releases GIL
        else:
            while not self.done_spin.query():
                pass

    @torch.inference_mode()
    def infer(self, images_u8, token_ids: Sequence[int], noise: np.ndarray | None = None,
              seed: int | None = None) -> np.ndarray:
        """images_u8: list/array of [224, 224, 3] uint8 (CPU) or [num_images, 224, 224, 3] uint8 CUDA tensor.
        Returns normalized actions [H, action_dim] fp32."""
        t = len(token_ids)
        tb = self.bucket(t)
        if tb not in self.graphs:
            self.capture(t)
        gpu_imgs = isinstance(images_u8, torch.Tensor) and images_u8.is_cuda
        if not gpu_imgs:
            if len(images_u8) != self.num_images:
                raise ValueError(f"expected {self.num_images} images, got {len(images_u8)}")
            for k in range(self.num_images):
                np.copyto(self.np_pixels[k], images_u8[k], casting="no")
        self.np_ids[:t] = token_ids
        self.np_ids[t:tb] = 0
        self.np_len[0] = self.n_img + t
        if noise is not None:
            self.np_noise[:] = noise
        else:
            rng = self.rng if seed is None else np.random.default_rng(seed)
            self.np_noise[:] = rng.standard_normal((self.horizon, self.action_dim), dtype=np.float32)

        try:
            if self.time_gpu:
                self.ev_start.record()
            if gpu_imgs:
                self.d_in[self.off_ids :].copy_(self.h_in[self.off_ids :], non_blocking=True)
                self.pixels.copy_(images_u8, non_blocking=True)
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
        """S action chunks for one observation (prefix runs once; denoise replays S-1 times on the stash)."""
        noises = np.ascontiguousarray(noises, dtype=np.float32)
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
        """GPU ms per stage (vision_embed, prefix, denoise, total) in captured CUDA graphs."""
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


class EdgePolicy:
    """OpenPI-compatible policy wrapper around `EdgeEngine` + `Pi05DroidCodec` (zero vLLM)."""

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
        t0 = time.perf_counter()
        parsed = self.codec.observation(obs)
        ids = self.codec.prompt_ids_only(parsed)
        raw_imgs = ([parsed.exterior_image, parsed.wrist_image]
                    if hasattr(parsed, "exterior_image") else [parsed.image, parsed.wrist_image])
        imgs = prepare_images_u8(raw_imgs, self.engine.image_size,
                                 gpu_resize=self.engine.gpu_resize, device=self.engine.device)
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
